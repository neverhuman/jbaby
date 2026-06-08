//! `jbaby` — Rust CLI orchestrator/telemetry for the Piper fine-tune.
//!
//! Maximal-Rust front end around the (irreducible) Python VITS training kernel:
//!   * `jbaby gpu`   — NVML GPU telemetry, co-tenant aware (replaces the Python telemetry).
//!   * `jbaby watch` — tail a run's `train.jsonl`/`val.jsonl` and render the brilliant colored
//!                     live output (loss "fitness", speed, GPU, KPI scorecards) — in Rust.
//! (`bench`/`kpi` land with the jbaby-infer/jbaby-kpi crates.)

use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::Result;
use clap::{Parser, Subcommand};
use crossterm::style::Stylize;

use jbaby_cli::{fmt_power, fmt_temp, fmt_util, loss, p3, parse_train, parse_val, pct, Tail};

#[derive(Parser)]
#[command(name = "jbaby", about = "Rust orchestrator/telemetry for Piper low/16kHz fine-tuning")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// GPU telemetry via NVML (per-process, co-tenant aware)
    Gpu {
        #[arg(long)]
        json: bool,
        #[arg(long)]
        watch: bool,
        #[arg(long, default_value_t = 2)]
        interval: u64,
    },
    /// Tail a run's metrics and render colored live output
    Watch {
        #[arg(long, default_value = "runs/smart")]
        runs_dir: PathBuf,
        #[arg(long)]
        from_start: bool,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Gpu { json, watch, interval } => gpu(json, watch, interval),
        Cmd::Watch { runs_dir, from_start } => watch_run(runs_dir, from_start),
    }
}

fn gpu(json: bool, watch: bool, interval: u64) -> Result<()> {
    loop {
        let snaps = jbaby_gpu::snapshot(std::process::id())?;
        if json {
            println!("{}", serde_json::to_string(&snaps)?);
        } else {
            for s in &snaps {
                let head = format!(
                    "GPU{} {}  {:.0}/{:.0} MB  free {:.0}  util {}  {}  {}  ours {:.0} MB",
                    s.gpu_index, s.name, s.mem_used_mb, s.total_mem_mb, s.mem_free_mb,
                    fmt_util(s.util_pct), fmt_temp(s.temp_c), fmt_power(s.power_w), s.ours_mem_mb
                );
                println!("{}", head.bold());
                let mut procs = s.procs.clone();
                procs.sort_by(|a, b| b.mem_mb.total_cmp(&a.mem_mb));
                for p in procs {
                    let line = format!("   pid {:>7}  {:<24} {:>8.0} MB", p.pid, p.name, p.mem_mb);
                    println!("{}", if p.is_ours { line.green() } else { line.dark_grey() });
                }
            }
        }
        if !watch {
            break;
        }
        std::io::stdout().flush().ok();
        std::thread::sleep(Duration::from_secs(interval));
        println!("{}", "\u{2014}".repeat(48).dark_grey());
    }
    Ok(())
}

fn watch_run(runs_dir: PathBuf, from_start: bool) -> Result<()> {
    let mut t_train = Tail::new(runs_dir.join("train.jsonl"), from_start);
    let mut t_val = Tail::new(runs_dir.join("val.jsonl"), from_start);
    println!("{}", format!("jbaby watch {}  (Ctrl-C to stop)", runs_dir.display()).bold().cyan());
    loop {
        for line in t_train.new_lines() {
            if let Some(r) = parse_train(&line) {
                let gmem = match r.gpu_mem_used_mb {
                    Some(m) => m / 1024.0,
                    None => 0.0,
                };
                let gutil = match r.gpu_util_pct {
                    Some(u) => u,
                    None => 0.0,
                };
                println!(
                    "{} {} {} {} {} {}",
                    format!("{:>2}e", r.epoch as i64).dark_grey(),
                    format!("b{:>6}", r.batch as i64).bold(),
                    format!("gen {}", loss(r.loss_gen)).cyan(),
                    format!("disc {}", loss(r.loss_disc)).magenta(),
                    format!("{:6.1} smp/s", r.samples_per_s).green(),
                    format!("{gmem:.1}GB {gutil:.0}%").yellow(),
                );
            }
        }
        for line in t_val.new_lines() {
            if let Some(v) = parse_val(&line) {
                let sc = &v.scorecard;
                println!(
                    "{}",
                    format!(
                        "  \u{250c} KPI {} (step {}): WER {} CER {} | spk-sim {} | RTF {} | MOS {}",
                        v.tag, v.global_step as i64,
                        pct(sc.fidelity.wer), pct(sc.fidelity.cer),
                        p3(sc.speaker_sim.cosine_mean), p3(sc.throughput.rtf_p50),
                        p3(sc.naturalness.mos_pred_mean),
                    )
                    .bold()
                    .cyan()
                );
            }
        }
        std::io::stdout().flush().ok();
        std::thread::sleep(Duration::from_millis(700));
    }
}
