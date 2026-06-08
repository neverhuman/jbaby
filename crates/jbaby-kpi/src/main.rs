//! `jbaby-kpi` — model-free TTS KPI scorer + composite "best overall" selector in Rust.
//!
//! `score`: score a directory of synthesized wavs (`<id>.wav`) against a manifest, emitting the
//! same reliability + prosody schema as the Python scorer (WER/speaker/MOS stay in bounded-Python).
//!
//! `select`: read a `runs/*/val.jsonl` (per-checkpoint KPI scorecards) and rank checkpoints by the
//! composite "best overall" objective (intelligible + natural first, speaker-sim as a floor), so we
//! select + ship the genuinely-best checkpoint instead of the over-trained tail.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand};
use serde::Serialize;

use jbaby_kpi::{
    composite_score, load_wav, metrics_from_scorecard, prosody, prosody_distance, reliability,
    CompositeWeights,
};

#[derive(Parser)]
#[command(name = "jbaby-kpi", about = "Model-free TTS KPIs + composite best-overall selection")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Score a directory of synthesized wavs (reliability + prosody) against a manifest.
    Score {
        /// Directory of synthesized wavs named <id>.wav
        #[arg(long)]
        synth_dir: PathBuf,
        /// val_manifest.jsonl with id / text / ref_wav_16k
        #[arg(long)]
        manifest: PathBuf,
        /// Optional output JSON path
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Rank checkpoints in a val.jsonl by the composite best-overall objective.
    Select {
        /// runs/*/val.jsonl with per-checkpoint KPI scorecards
        #[arg(long)]
        val: PathBuf,
        /// How many top candidates to list
        #[arg(long, default_value_t = 3)]
        top: usize,
        /// Optional output JSON path (ranking + winner)
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Serialize, Default)]
struct ProsodyAgg {
    f0_mean_hz: f64,
    f0_std_hz: f64,
    voiced_frac: f64,
    pause_frac: f64,
    f0_mean_delta_vs_ref: f64,
    voiced_frac_delta_vs_ref: f64,
}

#[derive(Serialize, Default)]
struct RelAgg {
    failures: usize,
    per_1000: f64,
    breakdown: BTreeMap<String, usize>,
}

#[derive(Serialize)]
struct Card {
    n: usize,
    reliability: RelAgg,
    prosody: ProsodyAgg,
}

fn str_field<'a>(v: &'a serde_json::Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(|x| x.as_str())
}

fn run_score(synth_dir: PathBuf, manifest: PathBuf, out: Option<PathBuf>) -> Result<()> {
    let manifest_txt =
        std::fs::read_to_string(&manifest).with_context(|| format!("read {manifest:?}"))?;

    let mut n = 0usize;
    let mut rel = RelAgg::default();
    for k in ["nan_inf", "empty_or_short", "clipping", "duration_outlier"] {
        rel.breakdown.entry(k.to_string()).or_insert(0);
    }
    let mut sum = ProsodyAgg::default();
    let mut delta_n = 0usize;

    for line in manifest_txt.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line)?;
        let id = match str_field(&v, "id") {
            Some(s) => s,
            None => continue,
        };
        let text = str_field(&v, "text").unwrap_or("");
        let synth_path = synth_dir.join(format!("{id}.wav"));
        if !synth_path.exists() {
            continue;
        }
        let (swav, ssr) = load_wav(&synth_path)?;
        n += 1;

        let r = reliability(&swav, ssr, text.chars().count());
        if r.failed() {
            rel.failures += 1;
        }
        *rel.breakdown.entry("nan_inf".into()).or_insert(0) += r.nan_inf as usize;
        *rel.breakdown.entry("empty_or_short".into()).or_insert(0) += r.empty_or_short as usize;
        *rel.breakdown.entry("clipping".into()).or_insert(0) += r.clipping as usize;
        *rel.breakdown.entry("duration_outlier".into()).or_insert(0) += r.duration_outlier as usize;

        let sp = prosody(&swav, ssr);
        sum.f0_mean_hz += sp.f0_mean_hz;
        sum.f0_std_hz += sp.f0_std_hz;
        sum.voiced_frac += sp.voiced_frac;
        sum.pause_frac += sp.pause_frac;

        if let Some(ref_path) = str_field(&v, "ref_wav_16k") {
            if Path::new(ref_path).exists() {
                if let Ok((rwav, rsr)) = load_wav(Path::new(ref_path)) {
                    let rp = prosody(&rwav, rsr);
                    sum.f0_mean_delta_vs_ref += sp.f0_mean_hz - rp.f0_mean_hz;
                    sum.voiced_frac_delta_vs_ref += sp.voiced_frac - rp.voiced_frac;
                    delta_n += 1;
                }
            }
        }
    }

    let nn = n.max(1) as f64;
    let dn = delta_n.max(1) as f64;
    rel.per_1000 = rel.failures as f64 / nn * 1000.0;
    let prosody_agg = ProsodyAgg {
        f0_mean_hz: sum.f0_mean_hz / nn,
        f0_std_hz: sum.f0_std_hz / nn,
        voiced_frac: sum.voiced_frac / nn,
        pause_frac: sum.pause_frac / nn,
        f0_mean_delta_vs_ref: if delta_n > 0 { sum.f0_mean_delta_vs_ref / dn } else { 0.0 },
        voiced_frac_delta_vs_ref: if delta_n > 0 { sum.voiced_frac_delta_vs_ref / dn } else { 0.0 },
    };

    let card = Card { n, reliability: rel, prosody: prosody_agg };
    let json = serde_json::to_string_pretty(&card)?;
    println!("{json}");
    if let Some(out) = out {
        std::fs::write(&out, &json).with_context(|| format!("write {out:?}"))?;
    }
    Ok(())
}

#[derive(Serialize)]
struct Ranked {
    tag: String,
    global_step: i64,
    wer: f64,
    mos: f64,
    speaker_sim: f64,
    prosody_distance: f64,
    score: f64,
    disqualified: bool,
}

fn run_select(val: PathBuf, top: usize, out: Option<PathBuf>) -> Result<()> {
    let txt = std::fs::read_to_string(&val).with_context(|| format!("read {val:?}"))?;
    let w = CompositeWeights::default();

    let mut ranked: Vec<Ranked> = Vec::new();
    for line in txt.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let row: serde_json::Value = serde_json::from_str(line)?;
        let sc = match row.get("scorecard") {
            Some(s) => s,
            None => continue,
        };
        let m = metrics_from_scorecard(sc);
        let (score, disqualified) = composite_score(&m, &w);
        ranked.push(Ranked {
            tag: row.get("tag").and_then(|t| t.as_str()).unwrap_or("").to_string(),
            global_step: row.get("global_step").and_then(|s| s.as_i64()).unwrap_or(0),
            wer: m.wer,
            mos: m.mos,
            speaker_sim: m.speaker_sim,
            prosody_distance: prosody_distance(
                m.f0_mean_delta_vs_ref,
                m.voiced_frac_delta_vs_ref,
                &w,
            ),
            score,
            disqualified,
        });
    }
    if ranked.is_empty() {
        return Err(anyhow!("no scorecards found in {val:?}"));
    }
    // Highest score first; disqualified candidates sink below all eligible ones.
    ranked.sort_by(|a, b| {
        a.disqualified
            .cmp(&b.disqualified)
            .then_with(|| b.score.total_cmp(&a.score))
    });

    println!(
        "{:>14} {:>8} {:>6} {:>5} {:>5} {:>6} {:>7} {:>4}",
        "tag", "step", "WER%", "MOS", "sim", "pdist", "score", "DQ"
    );
    for r in &ranked {
        println!(
            "{:>14} {:>8} {:>6.1} {:>5.2} {:>5.3} {:>6.3} {:>7.4} {:>4}",
            r.tag,
            r.global_step,
            r.wer * 100.0,
            r.mos,
            r.speaker_sim,
            r.prosody_distance,
            r.score,
            if r.disqualified { "DQ" } else { "" }
        );
    }

    let winner = ranked.iter().find(|r| !r.disqualified);
    match winner {
        Some(win) => {
            println!(
                "\nBEST OVERALL: {} (global_step={}, score={:.4}, WER={:.1}%, MOS={:.2}, sim={:.3})",
                win.tag,
                win.global_step,
                win.score,
                win.wer * 100.0,
                win.mos,
                win.speaker_sim
            );
            println!("Checkpoint file: jbaby-low-step={}.ckpt", win.global_step);
        }
        None => println!("\nNo eligible (non-disqualified) checkpoint found."),
    }

    if let Some(out) = out {
        let top_n: Vec<&Ranked> = ranked.iter().take(top.max(1)).collect();
        let payload = serde_json::json!({
            "weights": {
                "w_wer": w.w_wer, "w_mos": w.w_mos, "w_prosody": w.w_prosody, "w_sim": w.w_sim,
                "wer_ref": w.wer_ref, "sim_floor": w.sim_floor, "sim_span": w.sim_span,
            },
            "winner": winner,
            "winner_ckpt": winner.map(|w| format!("jbaby-low-step={}.ckpt", w.global_step)),
            "top": top_n,
            "ranking": ranked,
        });
        std::fs::write(&out, serde_json::to_string_pretty(&payload)?)
            .with_context(|| format!("write {out:?}"))?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Score { synth_dir, manifest, out } => run_score(synth_dir, manifest, out),
        Cmd::Select { val, top, out } => run_select(val, top, out),
    }
}
