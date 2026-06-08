//! Integration tests for the jbaby-cli parsing/formatting (the metrics JSONL contract).

use jbaby_cli::{fmt_temp, fmt_util, loss, p3, parse_train, parse_val, pct};

#[test]
fn parses_train_row() {
    let r = parse_train(r#"{"epoch":3,"batch":42,"loss_gen":1.5,"samples_per_s":20.0,"gpu_util_pct":80}"#)
        .expect("valid train row");
    assert_eq!(r.epoch as i64, 3);
    assert_eq!(r.batch as i64, 42);
    assert_eq!(r.loss_gen, Some(1.5));
    assert_eq!(r.loss_disc, None);
    assert_eq!(r.gpu_util_pct, Some(80.0));
}

#[test]
fn parses_val_and_formats() {
    let v = parse_val(
        r#"{"tag":"final","global_step":6000,"scorecard":{"fidelity":{"wer":0.12,"cer":0.05},"speaker_sim":{"cosine_mean":0.9},"throughput":{"rtf_p50":0.012}}}"#,
    )
    .expect("valid val row");
    assert_eq!(v.tag, "final");
    assert_eq!(v.global_step as i64, 6000);
    assert_eq!(pct(v.scorecard.fidelity.wer), "12.0%");
    assert_eq!(pct(v.scorecard.fidelity.cer), "5.0%");
    assert_eq!(p3(v.scorecard.speaker_sim.cosine_mean), "0.900");
    assert_eq!(p3(v.scorecard.throughput.rtf_p50), "0.012");
}

#[test]
fn handles_missing_and_garbage() {
    let r = parse_train("{}").expect("empty object is a valid (all-default) row");
    assert_eq!(r.loss_gen, None);
    assert_eq!(loss(None), "   n/a ");
    assert_eq!(pct(None), "n/a");
    assert_eq!(fmt_util(None), "n/a");
    assert_eq!(fmt_temp(Some(58)), "58\u{00b0}C");
    assert!(parse_train("not json").is_none());
    assert!(parse_val("{").is_none());
}
