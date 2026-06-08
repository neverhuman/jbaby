//! Pure helpers for the inference benchmark, factored out of the binary so they are testable.
//! (The bin wires `ort` + `piper-rs` around these.)

use std::path::Path;

use anyhow::{Context, Result};

/// Linear-interpolation percentile (p in [0,100]); NaN for an empty slice.
pub fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let k = (v.len() - 1) as f64 * p / 100.0;
    let lo = k.floor() as usize;
    let hi = k.ceil() as usize;
    let frac = k - lo as f64;
    v[lo] * (1.0 - frac) + v[hi] * frac
}

/// Arithmetic mean; NaN for an empty slice.
pub fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

/// Read up to `limit` `"text"` fields from a JSONL manifest (e.g. val_manifest.jsonl).
pub fn read_texts(path: &Path, limit: usize) -> Result<Vec<String>> {
    let content = std::fs::read_to_string(path).with_context(|| format!("read {path:?}"))?;
    let mut out = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line)?;
        if let Some(t) = v.get("text").and_then(|x| x.as_str()) {
            out.push(t.to_string());
            if out.len() >= limit {
                break;
            }
        }
    }
    Ok(out)
}
