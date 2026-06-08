//! `jbaby-kpi` — model-free TTS KPI scorer in Rust (reliability + prosody).
//!
//! Scores a directory of synthesized wavs (`<id>.wav`) against a manifest (id/text/ref_wav_16k),
//! emitting the same reliability + prosody schema as the Python scorer. WER/speaker/MOS (model-based)
//! stay in the bounded-Python scorer.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Parser;
use serde::Serialize;

use jbaby_kpi::{load_wav, prosody, reliability};

#[derive(Parser)]
#[command(name = "jbaby-kpi", about = "Model-free TTS KPIs (reliability + prosody) in Rust")]
struct Args {
    /// Directory of synthesized wavs named <id>.wav
    #[arg(long)]
    synth_dir: PathBuf,
    /// val_manifest.jsonl with id / text / ref_wav_16k
    #[arg(long)]
    manifest: PathBuf,
    /// Optional output JSON path
    #[arg(long)]
    out: Option<PathBuf>,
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

fn main() -> Result<()> {
    let args = Args::parse();
    let manifest = std::fs::read_to_string(&args.manifest)
        .with_context(|| format!("read {:?}", args.manifest))?;

    let mut n = 0usize;
    let mut rel = RelAgg::default();
    for k in ["nan_inf", "empty_or_short", "clipping", "duration_outlier"] {
        rel.breakdown.entry(k.to_string()).or_insert(0);
    }
    let mut sum = ProsodyAgg::default();
    let mut delta_n = 0usize;

    for line in manifest.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line)?;
        let id = match str_field(&v, "id") {
            Some(s) => s,
            None => continue,
        };
        let text = match str_field(&v, "text") {
            Some(s) => s,
            None => "",
        };
        let synth_path = args.synth_dir.join(format!("{id}.wav"));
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
    if let Some(out) = args.out {
        std::fs::write(&out, &json).with_context(|| format!("write {out:?}"))?;
    }
    Ok(())
}
