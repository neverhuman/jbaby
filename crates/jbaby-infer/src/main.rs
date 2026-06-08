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

use jbaby_infer::{mean, percentile, read_items};

#[derive(Parser)]
#[command(name = "jbaby-infer", about = "Rust ort Piper-ONNX RTF/TTFA benchmark")]
struct Args {
    /// Exported Piper model.onnx
    #[arg(long)]
    model: PathBuf,
    /// Piper voice config JSON (phoneme map + sample rate + inference scales)
    #[arg(long)]
    config: PathBuf,
    /// val_manifest.jsonl (objects with a "text" field). Required unless `--text` is given.
    #[arg(long)]
    manifest: Option<PathBuf>,
    /// Single-shot: synthesize this one sentence to `<out_wavs>/utt_0.wav` and exit (no benchmark).
    #[arg(long)]
    text: Option<String>,
    /// Override length scale (pacing; >1 slower). Defaults to the value in the config.
    #[arg(long)]
    length_scale: Option<f32>,
    /// Override noise scale (sampling variability). Defaults to the value in the config.
    #[arg(long)]
    noise_scale: Option<f32>,
    /// Override duration-predictor noise (noise_w). Defaults to the value in the config.
    #[arg(long)]
    noise_scale_w: Option<f32>,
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
    /// Optional: write each synthesized utterance to <out_wavs>/<id>.wav (feeds jbaby-kpi)
    #[arg(long)]
    out_wavs: Option<PathBuf>,
}

fn write_wav(path: &std::path::Path, samples: &[f32], sr: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sr,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer =
        hound::WavWriter::create(path, spec).with_context(|| format!("create {path:?}"))?;
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        writer.write_sample(v).map_err(|e| anyhow!("write sample: {e}"))?;
    }
    writer.finalize().map_err(|e| anyhow!("finalize wav: {e}"))?;
    Ok(())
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

    // Single-shot mode: synthesize one sentence (any text) and write a WAV to listen to.
    if let Some(text) = &args.text {
        let dir = args.out_wavs.clone().unwrap_or_else(|| PathBuf::from("."));
        std::fs::create_dir_all(&dir).with_context(|| format!("mkdir {dir:?}"))?;
        let (samples, sr) = engine
            .create(
                text.as_str(),
                false,
                None::<i64>,
                args.length_scale,
                args.noise_scale,
                args.noise_scale_w,
            )
            .map_err(|e| anyhow!("synth failed: {e}"))?;
        let path = dir.join("utt_0.wav");
        write_wav(&path, &samples, sr as u32)?;
        let dur = samples.len() as f64 / (sr as f64);
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "wrote": path.to_string_lossy(),
                "sample_rate": sr,
                "samples": samples.len(),
                "duration_s": dur,
            }))?
        );
        return Ok(());
    }

    let manifest = args
        .manifest
        .as_ref()
        .ok_or_else(|| anyhow!("--manifest is required unless --text is given"))?;
    let items = read_items(manifest, args.n + args.warmup)?;
    if items.is_empty() {
        return Err(anyhow!("no items found in manifest"));
    }
    if let Some(dir) = &args.out_wavs {
        std::fs::create_dir_all(dir).with_context(|| format!("mkdir {dir:?}"))?;
    }

    let mut rtfs: Vec<f64> = Vec::new();
    let mut ttfas: Vec<f64> = Vec::new();
    let mut sample_rate: u32 = 0;
    for (i, (id, text)) in items.iter().enumerate() {
        let t0 = Instant::now();
        let (samples, sr) = engine
            .create(
                text.as_str(),
                false,
                None::<i64>,
                args.length_scale,
                args.noise_scale,
                args.noise_scale_w,
            )
            .map_err(|e| anyhow!("synth failed: {e}"))?;
        let dt = t0.elapsed().as_secs_f64();
        sample_rate = sr as u32;
        if let Some(dir) = &args.out_wavs {
            write_wav(&dir.join(format!("{id}.wav")), &samples, sample_rate)?;
        }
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
