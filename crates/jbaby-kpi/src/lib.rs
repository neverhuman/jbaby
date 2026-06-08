//! Model-free TTS KPIs in Rust: **reliability** + **prosody** (F0 / voiced / pause).
//!
//! These are the scorecard dimensions computable from the waveform alone. The model-dependent
//! dimensions — WER (ASR), speaker similarity (embedding), predicted-MOS (UTMOS) — need ML models
//! and remain in the bounded-Python scorer (`python/kpi/`); this crate mirrors the schema for the
//! pure-DSP dimensions so results line up.

use std::path::Path;

use anyhow::{Context, Result};
use serde::Serialize;

/// Load a WAV as mono f32 in [-1, 1] plus its sample rate.
pub fn load_wav(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path).with_context(|| format!("open {path:?}"))?;
    let spec = reader.spec();
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("read float samples")?,
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .collect::<std::result::Result<Vec<_>, _>>()
                .context("read int samples")?
                .into_iter()
                .map(|v| v as f32 / scale)
                .collect()
        }
    };
    let mono = if spec.channels > 1 {
        let ch = spec.channels as usize;
        interleaved
            .chunks(ch)
            .map(|c| c.iter().sum::<f32>() / ch as f32)
            .collect()
    } else {
        interleaved
    };
    Ok((mono, spec.sample_rate))
}

#[derive(Serialize, Debug, Clone, Default)]
pub struct Reliability {
    pub nan_inf: bool,
    pub empty_or_short: bool,
    pub clipping: bool,
    pub duration_outlier: bool,
}

impl Reliability {
    pub fn failed(&self) -> bool {
        self.nan_inf || self.empty_or_short || self.clipping || self.duration_outlier
    }
}

/// Per-utterance failure flags (mirrors python/kpi/reliability.py thresholds).
pub fn reliability(wav: &[f32], sr: u32, text_len: usize) -> Reliability {
    let dur = wav.len() as f32 / sr.max(1) as f32;
    let nan_inf = wav.iter().any(|x| !x.is_finite());
    let empty_or_short = dur < 0.1;
    let clip_frac = if wav.is_empty() {
        0.0
    } else {
        wav.iter().filter(|x| x.abs() > 0.99).count() as f32 / wav.len() as f32
    };
    let clipping = clip_frac > 0.01;
    let duration_outlier = if text_len > 0 {
        let per_char = dur / text_len as f32;
        per_char < 0.02 || per_char > 0.5
    } else {
        false
    };
    Reliability { nan_inf, empty_or_short, clipping, duration_outlier }
}

#[derive(Serialize, Debug, Clone, Default)]
pub struct Prosody {
    pub f0_mean_hz: f64,
    pub f0_std_hz: f64,
    pub voiced_frac: f64,
    pub pause_frac: f64,
}

/// F0 / voiced / pause via short-time autocorrelation (fmin 65 Hz, fmax 400 Hz).
pub fn prosody(wav: &[f32], sr: u32) -> Prosody {
    if wav.is_empty() || sr == 0 {
        return Prosody::default();
    }
    let frame = ((0.04 * sr as f32) as usize).max(1);
    let hop = ((0.01 * sr as f32) as usize).max(1);
    let lag_min = (sr as f32 / 400.0) as usize;
    let lag_max = ((sr as f32 / 65.0) as usize).min(frame.saturating_sub(1));

    let mut f0s: Vec<f64> = Vec::new();
    let mut energies: Vec<f32> = Vec::new();
    let mut i = 0;
    while i + frame <= wav.len() {
        let w = &wav[i..i + frame];
        let r0: f32 = w.iter().map(|x| x * x).sum();
        energies.push((r0 / frame as f32).sqrt());
        if r0 > 1e-4 && lag_max > lag_min {
            let mut best_lag = 0usize;
            let mut best_norm = 0.0f32;
            for lag in lag_min..=lag_max {
                let mut s = 0.0f32;
                for j in 0..(frame - lag) {
                    s += w[j] * w[j + lag];
                }
                let norm = s / (r0 + 1e-9);
                if norm > best_norm {
                    best_norm = norm;
                    best_lag = lag;
                }
            }
            if best_norm > 0.3 && best_lag > 0 {
                f0s.push(sr as f64 / best_lag as f64);
            }
        }
        i += hop;
    }

    let total = energies.len().max(1);
    let max_e = energies.iter().cloned().fold(0.0f32, f32::max).max(1e-6);
    let pause_frac = energies.iter().filter(|e| **e < 0.1 * max_e).count() as f64 / total as f64;
    let voiced_frac = f0s.len() as f64 / total as f64;
    let (f0_mean, f0_std) = mean_std(&f0s);
    Prosody { f0_mean_hz: f0_mean, f0_std_hz: f0_std, voiced_frac, pause_frac }
}

fn mean_std(xs: &[f64]) -> (f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0);
    }
    let mean = xs.iter().sum::<f64>() / xs.len() as f64;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / xs.len() as f64;
    (mean, var.sqrt())
}

// ---------------------------------------------------------------------------
// Composite "best overall" objective.
//
// Selecting which checkpoint / inference-scale cell is the best *overall* model needs a single
// scalar that trades off the KPIs the way the user asked for: intelligible + natural first, with
// speaker-similarity as a floor (not something to maximize) and any reliability failure fatal.
// The Python selection path (scale sweep, v3 auto-checkpoint) uses the identical formula so all
// three agree on "best".
// ---------------------------------------------------------------------------

/// Tunable weights + normalizers for the composite objective. `Default` matches the plan:
/// 0.40 WER + 0.35 MOS + 0.15 prosody + 0.10 speaker-sim-above-floor.
#[derive(Debug, Clone, Copy)]
pub struct CompositeWeights {
    pub w_wer: f64,
    pub w_mos: f64,
    pub w_prosody: f64,
    pub w_sim: f64,
    /// WER at which the intelligibility term hits 0 (WER 0 -> 1.0).
    pub wer_ref: f64,
    /// Speaker-sim floor: below this a candidate is disqualified.
    pub sim_floor: f64,
    /// Span above the floor over which the sim term ramps 0 -> 1.
    pub sim_span: f64,
    /// Hz of |f0_mean_delta_vs_ref| that saturates the F0 prosody penalty.
    pub f0_delta_ref: f64,
    /// |voiced_frac_delta_vs_ref| that saturates the voiced prosody penalty.
    pub voiced_delta_ref: f64,
}

impl Default for CompositeWeights {
    fn default() -> Self {
        CompositeWeights {
            w_wer: 0.40,
            w_mos: 0.35,
            w_prosody: 0.15,
            w_sim: 0.10,
            wer_ref: 0.20,
            sim_floor: 0.72,
            sim_span: 0.28,
            f0_delta_ref: 50.0,
            voiced_delta_ref: 0.30,
        }
    }
}

/// The KPI inputs the composite needs, pulled from a scorecard.
#[derive(Debug, Clone, Copy)]
pub struct CandidateMetrics {
    pub wer: f64,
    pub mos: f64,
    pub speaker_sim: f64,
    pub reliability_per_1000: f64,
    pub f0_mean_delta_vs_ref: f64,
    pub voiced_frac_delta_vs_ref: f64,
}

/// Prosody distance in [0, 1] from the reference (0 = matches reference pacing/pitch).
pub fn prosody_distance(f0_mean_delta: f64, voiced_frac_delta: f64, w: &CompositeWeights) -> f64 {
    let f0 = (f0_mean_delta.abs() / w.f0_delta_ref).min(1.0);
    let voiced = (voiced_frac_delta.abs() / w.voiced_delta_ref).min(1.0);
    (0.5 * f0 + 0.5 * voiced).clamp(0.0, 1.0)
}

/// Composite "best overall" score; returns `(score, disqualified)`. A disqualified candidate
/// (reliability failure, or speaker-sim below the floor) still gets a score for transparency but
/// must not be selected.
pub fn composite_score(m: &CandidateMetrics, w: &CompositeWeights) -> (f64, bool) {
    let disqualified = m.reliability_per_1000 > 0.0 || m.speaker_sim < w.sim_floor;
    let intelligibility = 1.0 - (m.wer / w.wer_ref).min(1.0);
    let naturalness = m.mos / 5.0;
    let prosody =
        1.0 - prosody_distance(m.f0_mean_delta_vs_ref, m.voiced_frac_delta_vs_ref, w);
    let voice = ((m.speaker_sim - w.sim_floor) / w.sim_span).clamp(0.0, 1.0);
    let score = w.w_wer * intelligibility
        + w.w_mos * naturalness
        + w.w_prosody * prosody
        + w.w_sim * voice;
    (score, disqualified)
}

/// Pull the composite inputs out of a scorecard JSON object (the `scorecard` field of a
/// `runs/*/val.jsonl` row, or a standalone scorecard). Missing optional fields default to 0.
pub fn metrics_from_scorecard(sc: &serde_json::Value) -> CandidateMetrics {
    let f = |path: &[&str]| -> f64 {
        let mut cur = sc;
        for k in path {
            match cur.get(k) {
                Some(v) => cur = v,
                None => return 0.0,
            }
        }
        cur.as_f64().unwrap_or(0.0)
    };
    CandidateMetrics {
        wer: f(&["fidelity", "wer"]),
        mos: f(&["naturalness", "mos_pred_mean"]),
        speaker_sim: f(&["speaker_sim", "cosine_mean"]),
        reliability_per_1000: f(&["reliability", "per_1000"]),
        f0_mean_delta_vs_ref: f(&["prosody", "f0_mean_delta_vs_ref"]),
        voiced_frac_delta_vs_ref: f(&["prosody", "voiced_frac_delta_vs_ref"]),
    }
}
