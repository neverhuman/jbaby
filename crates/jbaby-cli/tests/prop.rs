//! Property tests for the metrics parsing/formatting contract.

use jbaby_cli::{p3, parse_train, pct};
use proptest::prelude::*;

proptest! {
    /// Any finite loss/throughput written as JSON round-trips back through the typed parser.
    #[test]
    fn train_row_roundtrips(gen in -1.0e6f64..1.0e6, disc in -1.0e6f64..1.0e6, sps in 0.0f64..1.0e6) {
        let line = format!(
            r#"{{"epoch":1,"batch":7,"loss_gen":{gen},"loss_disc":{disc},"samples_per_s":{sps}}}"#
        );
        let r = parse_train(&line).expect("valid row");
        let lg = r.loss_gen.expect("loss_gen present");
        let ld = r.loss_disc.expect("loss_disc present");
        prop_assert!((lg - gen).abs() <= 1e-6 * gen.abs().max(1.0));
        prop_assert!((ld - disc).abs() <= 1e-6 * disc.abs().max(1.0));
        prop_assert!((r.samples_per_s - sps).abs() <= 1e-6 * sps.abs().max(1.0));
    }

    /// pct() of a probability is always a well-formed percentage close to x*100.
    #[test]
    fn pct_well_formed(x in 0.0f64..1.0) {
        let s = pct(Some(x));
        prop_assert!(s.ends_with('%'));
        let val: f64 = s.trim_end_matches('%').parse().expect("numeric");
        prop_assert!((val - x * 100.0).abs() < 0.1);
    }

    /// p3() always renders exactly three fractional digits.
    #[test]
    fn p3_three_decimals(x in -1000.0f64..1000.0) {
        let s = p3(Some(x));
        let frac = s.split('.').nth(1).expect("has a decimal point");
        prop_assert_eq!(frac.len(), 3);
    }
}
