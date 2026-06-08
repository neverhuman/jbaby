//! Property + unit tests for the model-free KPI DSP + composite selection objective.

use jbaby_kpi::{
    composite_score, metrics_from_scorecard, prosody, prosody_distance, reliability,
    CandidateMetrics, CompositeWeights,
};
use proptest::prelude::*;

fn sine(freq: f64, sr: u32, secs: f64) -> Vec<f32> {
    let n = (sr as f64 * secs) as usize;
    (0..n)
        .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / sr as f64).sin() as f32 * 0.5)
        .collect()
}

#[test]
fn prosody_tracks_a_pure_tone() {
    let sr = 16000;
    let wav = sine(200.0, sr, 1.0);
    let p = prosody(&wav, sr);
    // autocorrelation should recover ~200 Hz and call it voiced
    assert!((p.f0_mean_hz - 200.0).abs() < 12.0, "f0 ~200, got {}", p.f0_mean_hz);
    assert!(p.voiced_frac > 0.8, "tone should be mostly voiced, got {}", p.voiced_frac);
}

#[test]
fn reliability_flags_problems() {
    let sr = 16000;
    let good = sine(150.0, sr, 1.0);
    assert!(!reliability(&good, sr, 20).failed());

    let mut nanwav = good.clone();
    nanwav[10] = f32::NAN;
    assert!(reliability(&nanwav, sr, 20).nan_inf);

    let clipped: Vec<f32> = (0..sr).map(|_| 1.0f32).collect();
    assert!(reliability(&clipped, sr, 20).clipping);

    let short = sine(150.0, sr, 0.05);
    assert!(reliability(&short, sr, 20).empty_or_short);
}

proptest! {
    /// F0 stays within the physical search band (or 0 when unvoiced); fractions in [0,1].
    #[test]
    fn prosody_outputs_are_bounded(freq in 80.0f64..360.0, secs in 0.2f64..0.6) {
        let sr = 16000;
        let p = prosody(&sine(freq, sr, secs), sr);
        prop_assert!(p.f0_mean_hz >= 0.0 && p.f0_mean_hz <= 400.0);
        prop_assert!(p.voiced_frac >= 0.0 && p.voiced_frac <= 1.0);
        prop_assert!(p.pause_frac >= 0.0 && p.pause_frac <= 1.0);
    }
}

// ---- composite "best overall" objective ----

fn metrics(wer: f64, mos: f64, sim: f64, rel: f64) -> CandidateMetrics {
    CandidateMetrics {
        wer,
        mos,
        speaker_sim: sim,
        reliability_per_1000: rel,
        f0_mean_delta_vs_ref: 0.0,
        voiced_frac_delta_vs_ref: 0.0,
    }
}

#[test]
fn speaker_sim_below_floor_is_disqualified() {
    let w = CompositeWeights::default();
    let (_, dq) = composite_score(&metrics(0.05, 4.5, 0.71, 0.0), &w);
    assert!(dq, "sim 0.71 < floor 0.72 must disqualify");
    let (_, ok) = composite_score(&metrics(0.05, 4.5, 0.73, 0.0), &w);
    assert!(!ok, "sim 0.73 above floor, no reliability failure → eligible");
}

#[test]
fn any_reliability_failure_disqualifies() {
    let w = CompositeWeights::default();
    let (_, dq) = composite_score(&metrics(0.05, 4.5, 0.90, 1.0), &w);
    assert!(dq, "a reliability failure must disqualify even a great-sounding model");
}

#[test]
fn lower_wer_scores_higher_all_else_equal() {
    let w = CompositeWeights::default();
    let (good, _) = composite_score(&metrics(0.05, 4.4, 0.80, 0.0), &w);
    let (bad, _) = composite_score(&metrics(0.15, 4.4, 0.80, 0.0), &w);
    assert!(good > bad, "lower WER should score higher: {good} vs {bad}");
}

#[test]
fn higher_mos_scores_higher_all_else_equal() {
    let w = CompositeWeights::default();
    let (good, _) = composite_score(&metrics(0.08, 4.6, 0.80, 0.0), &w);
    let (worse, _) = composite_score(&metrics(0.08, 4.0, 0.80, 0.0), &w);
    assert!(good > worse, "higher MOS should score higher: {good} vs {worse}");
}

#[test]
fn the_v2_peak_beats_the_shipped_tail() {
    // Reproduces the real v2 selection: step@6000 (WER 7.3, MOS 4.41, sim 0.744) must beat the
    // shipped last_ema "final" (WER 9.9, MOS 4.31, sim 0.828) under the intelligible-first weights.
    let w = CompositeWeights::default();
    let (peak, peak_dq) = composite_score(&metrics(0.073, 4.41, 0.744, 0.0), &w);
    let (tail, tail_dq) = composite_score(&metrics(0.099, 4.31, 0.828, 0.0), &w);
    assert!(!peak_dq && !tail_dq);
    assert!(peak > tail, "v2 peak ({peak:.4}) should beat shipped tail ({tail:.4})");
}

#[test]
fn prosody_distance_is_zero_at_reference_and_saturates() {
    let w = CompositeWeights::default();
    assert_eq!(prosody_distance(0.0, 0.0, &w), 0.0);
    assert_eq!(prosody_distance(1000.0, 1.0, &w), 1.0, "far-from-ref saturates at 1");
}

#[test]
fn metrics_parse_from_scorecard_json() {
    let sc = serde_json::json!({
        "fidelity": {"wer": 0.073, "cer": 0.047},
        "naturalness": {"mos_pred_mean": 4.41},
        "speaker_sim": {"cosine_mean": 0.744},
        "reliability": {"per_1000": 0.0},
        "prosody": {"f0_mean_delta_vs_ref": -20.0, "voiced_frac_delta_vs_ref": 0.075},
    });
    let m = metrics_from_scorecard(&sc);
    assert!((m.wer - 0.073).abs() < 1e-9);
    assert!((m.mos - 4.41).abs() < 1e-9);
    assert!((m.speaker_sim - 0.744).abs() < 1e-9);
    assert!((m.f0_mean_delta_vs_ref + 20.0).abs() < 1e-9);
}
