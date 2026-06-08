//! Parsing + formatting for the jbaby CLI, factored out of the binary so it is unit/integration
//! testable. The training metrics JSONL is parsed into typed structs (with `#[serde(default)]` +
//! `Option` for absent fields) instead of ad-hoc `unwrap_or` chains.

use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::PathBuf;

use serde::Deserialize;

// ---- typed rows of runs/train.jsonl and runs/val.jsonl -----------------------

#[derive(Deserialize, Default, Debug, Clone)]
pub struct TrainRow {
    #[serde(default)]
    pub epoch: f64,
    #[serde(default)]
    pub batch: f64,
    #[serde(default)]
    pub loss_gen: Option<f64>,
    #[serde(default)]
    pub loss_disc: Option<f64>,
    #[serde(default)]
    pub samples_per_s: f64,
    #[serde(default)]
    pub gpu_mem_used_mb: Option<f64>,
    #[serde(default)]
    pub gpu_util_pct: Option<f64>,
}

#[derive(Deserialize, Default, Debug, Clone)]
pub struct Fidelity {
    #[serde(default)]
    pub wer: Option<f64>,
    #[serde(default)]
    pub cer: Option<f64>,
}

#[derive(Deserialize, Default, Debug, Clone)]
pub struct Throughput {
    #[serde(default)]
    pub rtf_p50: Option<f64>,
}

#[derive(Deserialize, Default, Debug, Clone)]
pub struct SpeakerSim {
    #[serde(default)]
    pub cosine_mean: Option<f64>,
}

#[derive(Deserialize, Default, Debug, Clone)]
pub struct Naturalness {
    #[serde(default)]
    pub mos_pred_mean: Option<f64>,
}

#[derive(Deserialize, Default, Debug, Clone)]
pub struct Scorecard {
    #[serde(default)]
    pub fidelity: Fidelity,
    #[serde(default)]
    pub throughput: Throughput,
    #[serde(default)]
    pub speaker_sim: SpeakerSim,
    #[serde(default)]
    pub naturalness: Naturalness,
}

#[derive(Deserialize, Default, Debug, Clone)]
pub struct ValRow {
    #[serde(default)]
    pub tag: String,
    #[serde(default)]
    pub global_step: f64,
    #[serde(default)]
    pub scorecard: Scorecard,
}

pub fn parse_train(line: &str) -> Option<TrainRow> {
    serde_json::from_str(line).ok()
}

pub fn parse_val(line: &str) -> Option<ValRow> {
    serde_json::from_str(line).ok()
}

// ---- formatting (explicit Some/None, no fallback chains) ---------------------

pub fn pct(o: Option<f64>) -> String {
    match o {
        Some(x) => format!("{:.1}%", x * 100.0),
        None => "n/a".to_string(),
    }
}

pub fn p3(o: Option<f64>) -> String {
    match o {
        Some(x) => format!("{x:.3}"),
        None => "n/a".to_string(),
    }
}

pub fn loss(o: Option<f64>) -> String {
    match o {
        Some(x) => format!("{x:7.3}"),
        None => "   n/a ".to_string(),
    }
}

pub fn fmt_util(o: Option<u32>) -> String {
    match o {
        Some(u) => format!("{u}%"),
        None => "n/a".to_string(),
    }
}

pub fn fmt_temp(o: Option<u32>) -> String {
    match o {
        Some(t) => format!("{t}\u{00b0}C"),
        None => "n/a".to_string(),
    }
}

pub fn fmt_power(o: Option<f64>) -> String {
    match o {
        Some(p) => format!("{p:.0}W"),
        None => "n/a".to_string(),
    }
}

// ---- minimal JSONL tailer ----------------------------------------------------

/// Tracks a byte offset and returns complete new lines; resets on truncation/rotation.
pub struct Tail {
    path: PathBuf,
    pos: u64,
}

impl Tail {
    pub fn new(path: PathBuf, from_start: bool) -> Self {
        let pos = if from_start {
            0
        } else {
            match std::fs::metadata(&path) {
                Ok(m) => m.len(),
                Err(_) => 0,
            }
        };
        Tail { path, pos }
    }

    pub fn new_lines(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        let file = match std::fs::File::open(&self.path) {
            Ok(f) => f,
            Err(_) => return out,
        };
        if let Ok(meta) = file.metadata() {
            if meta.len() < self.pos {
                self.pos = 0; // file rotated/truncated
            }
        }
        let mut reader = BufReader::new(file);
        if reader.seek(SeekFrom::Start(self.pos)).is_err() {
            return out;
        }
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) if line.ends_with('\n') => {
                    self.pos += line.len() as u64;
                    out.push(line.trim_end().to_string());
                }
                Ok(_) => break, // partial line; wait for the writer
                Err(_) => break,
            }
        }
        out
    }
}
