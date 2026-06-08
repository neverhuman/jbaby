//! Property + unit tests for the benchmark statistics helpers.

use jbaby_infer::{mean, percentile};
use proptest::prelude::*;

proptest! {
    /// Any percentile lies within [min, max] of the data.
    #[test]
    fn percentile_within_range(xs in proptest::collection::vec(-1000.0f64..1000.0, 1..64)) {
        let mut sorted = xs.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let (lo, hi) = (sorted[0], sorted[sorted.len() - 1]);
        for p in [0.0, 25.0, 50.0, 95.0, 100.0] {
            let v = percentile(&xs, p);
            prop_assert!(v >= lo - 1e-9 && v <= hi + 1e-9);
        }
    }

    /// The mean lies within [min, max] of the data.
    #[test]
    fn mean_within_range(xs in proptest::collection::vec(-1000.0f64..1000.0, 1..64)) {
        let m = mean(&xs);
        let lo = xs.iter().cloned().fold(f64::INFINITY, f64::min);
        let hi = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        prop_assert!(m >= lo - 1e-9 && m <= hi + 1e-9);
    }
}

#[test]
fn percentile_is_monotonic_and_empty_safe() {
    let xs: Vec<f64> = (1..=10).map(|i| i as f64).collect();
    assert!(percentile(&xs, 95.0) >= percentile(&xs, 50.0));
    assert!(percentile(&[], 50.0).is_nan());
    assert!(mean(&[]).is_nan());
}
