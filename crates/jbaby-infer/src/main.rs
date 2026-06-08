//! `jbaby-infer` — Rust Piper ONNX inference benchmark (ort + optional CUDA EP).
//!
//! The real-Rust-GPU-inference piece of the port, modeled exactly on `jmcp-piperd`'s proven
//! `ort` + `piper-rs` path. Loads an exported Piper voice (`model.onnx` + its config JSON),
//! synthesizes held-out val texts, and reports RTF / TTFA (p50/p95) — the start-speed,
//! throughput, and runtime-cost KPIs, computed natively in Rust.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use clap::Parser;
use ort::session::Session;
use piper_rs::{ModelConfig, Piper};

use jbaby_infer::{mean, percentile, read_texts};

#[derive(Parser)]
#[command(name = "jbaby-infer", about = "Rust ort Piper-ONNX RTF/TTFA benchmark")]
struct Args {
    /// Exported Piper model.onnx
    #[arg(long)]
    model: PathBuf,
    /// Piper voice config JSON (phoneme map + sample rate + inference scales)
    #[arg(long)]
    config: PathBuf,
    /// val_manifest.jsonl (objects with a "text" field)
    #[arg(long)]
    manifest: PathBuf,
    #[arg(long, default_value_t = 60)]
    n: usize,
    #[arg(long, default_value_t = 5)]
    warmup: usize,
    /// "cpu" or "cuda"
    #[arg(long, default_value = "cpu")]
    device: String,
    /// Directory containing `espeak-ng-data` (piper-rs phonemizer). Defaults to the env's
    /// bundled piper_phonemize data; override for other hosts.
    #[arg(
        long,
        default_value = "/home/ubuntu/.micromamba/envs/jbaby/lib/python3.10/site-packages/piper_phonemize"
    )]
    espeak_data: String,
}

fn main() -> Result<()> {
    let args = Args::parse();

    // piper-rs phonemizes via espeak-ng and needs the data directory; set it if the caller hasn't.
    if std::env::var_os("PIPER_ESPEAKNG_DATA_DIRECTORY").is_none() {
        std::env::set_var("PIPER_ESPEAKNG_DATA_DIRECTORY", &args.espeak_data);
    }

    let model_config: ModelConfig = serde_json::from_reader(
        std::fs::File::open(&args.config).with_context(|| format!("open config {:?}", args.config))?,
    )
    .context("parse piper ModelConfig")?;

    // ort 2.0's Error<R> is not Send+Sync, so map it to an anyhow string error rather than `?`.
    let mut builder = Session::builder().map_err(|e| anyhow!("ort: session builder: {e}"))?;
    if args.device == "cuda" {
        use ort::ep::CUDAExecutionProvider;
        builder = builder
            .with_execution_providers([CUDAExecutionProvider::default().build()])
            .map_err(|e| anyhow!("ort: cuda execution provider: {e}"))?;
    }
    let session = builder
        .commit_from_file(&args.model)
        .map_err(|e| anyhow!("ort: load onnx {:?}: {e}", args.model))?;
    let mut engine = Piper::from_session(session, model_config);

    let texts = read_texts(&args.manifest, args.n + args.warmup)?;
    if texts.is_empty() {
        return Err(anyhow!("no texts found in manifest"));
    }

    let mut rtfs: Vec<f64> = Vec::new();
    let mut ttfas: Vec<f64> = Vec::new();
    let mut sample_rate: u32 = 0;
    for (i, text) in texts.iter().enumerate() {
        let t0 = Instant::now();
        let (samples, sr) = engine
            .create(text, false, None::<i64>, None::<f32>, None::<f32>, None::<f32>)
            .map_err(|e| anyhow!("synth failed: {e}"))?;
        let dt = t0.elapsed().as_secs_f64();
        sample_rate = sr as u32;
        if i < args.warmup {
            continue;
        }
        let dur = samples.len() as f64 / (sr as f64);
        if dur > 0.0 {
            rtfs.push(dt / dur);
            ttfas.push(dt * 1000.0);
        }
    }

    let ftr = if rtfs.is_empty() {
        0.0
    } else {
        rtfs.iter().filter(|r| **r < 1.0).count() as f64 / rtfs.len() as f64
    };
    let out = serde_json::json!({
        "engine": "piper-rs (ort)",
        "device": args.device,
        "n": rtfs.len(),
        "sample_rate": sample_rate,
        "rtf": {"p50": percentile(&rtfs, 50.0), "p95": percentile(&rtfs, 95.0), "mean": mean(&rtfs)},
        "ttfa_ms": {"p50": percentile(&ttfas, 50.0), "p95": percentile(&ttfas, 95.0), "mean": mean(&ttfas)},
        "faster_than_realtime_frac": ftr,
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}
