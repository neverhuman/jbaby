//! Property + unit tests for the model-free KPI DSP.

use jbaby_kpi::{prosody, reliability};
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
