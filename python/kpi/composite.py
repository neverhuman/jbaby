"""The composite "best overall" objective — HIPS-TTS, the single Python source of truth.

HIPS = **H**uman-calibrated, **I**ntelligibility-gated, **P**rosody, **S**peaker. It mirrors the Rust
`composite_score` in `crates/jbaby-kpi/src/lib.rs` so checkpoint selection, the scale sweep, and the
v3+ auto-checkpoint callback all agree on "best". The objective is *intelligible + natural first*: WER
and MOS carry the most score weight, prosody-match next, speaker-similarity a floor gate.

Two HIPS upgrades over the original composite (from the FLY-TTS analysis), both **strict supersets** —
with none of the new fields present, this reduces *exactly* to the prior 0.40/0.35/0.15/0.10 objective:

1. **Intelligibility is a HARD GATE keyed by ASR model.** WER measured with whisper-base and
   whisper-medium are NOT comparable (base mis-transcribes even real audio at ~4-5%). So the WER gate
   threshold depends on `content.asr_model`, and a **floor-normalized ratio gate**
   (`fidelity.wer / fidelity.wer_gt_floor`) is the fair, FLY-TTS-comparable disqualifier. These fire
   only when those fields are emitted (the AUDIT tier); absent → no-op (DAILY tier behaves as before).
2. **A cheap phoneme-CTC PER may drive intelligibility** — but only if its correlation to
   whisper-WER has been empirically validated (`content.ctc_wer_spearman >= ctc_trust_rho`).

Tiers (see docs/RESULTS.md): DAILY (cheap CTC-PER / UTMOS, every val) → AUDIT (whisper base+medium +
GT floor + ratio) → RELEASE (human CMOS/AB). Size & RTF are *constraint gates* enforced upstream, not
score terms — so "best WER **at our size**" is the literal definition of success.

Keep constants in sync with `CompositeWeights::default()` on the Rust side.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CompositeWeights:
    # --- scored terms (sum 1.0) ---
    w_wer: float = 0.40
    w_mos: float = 0.35
    w_prosody: float = 0.15
    w_sim: float = 0.10
    # --- intelligibility normalizers (WER at which the term hits 0), per ASR model ---
    wer_ref: float = 0.20          # default / whisper-base (back-compat: unchanged)
    wer_ref_medium: float = 0.06   # whisper-medium has a lower floor -> tighter ref
    per_ref: float = 0.10          # phoneme-CTC PER at which the cheap INT term hits 0
    ctc_trust_rho: float = 0.60    # min Spearman(CTC-PER, whisper-WER) to TRUST the cheap term
    # --- speaker-sim floor (unchanged) ---
    sim_floor: float = 0.72
    sim_span: float = 0.28
    # --- prosody saturation (unchanged) ---
    f0_delta_ref: float = 50.0
    voiced_delta_ref: float = 0.30
    # --- HIPS hard gates (dormant unless the keying field is present) ---
    wer_gate_base: float = 0.14    # base WER above this disqualifies (only if asr_model declared)
    wer_gate_medium: float = 0.06  # medium WER above this disqualifies
    ratio_gate: float = 1.30       # WER_synth/WER_gt_floor above this disqualifies (the FAIR gate)
    per_gate: float = 0.18         # phoneme-CTC PER gate (DAILY, cheap; only if ctc_per present)


DEFAULT = CompositeWeights()


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def prosody_distance(f0_mean_delta: float, voiced_frac_delta: float,
                     w: CompositeWeights = DEFAULT) -> float:
    """Prosody distance in [0, 1] from the reference (0 = matches reference pacing/pitch)."""
    f0 = min(abs(f0_mean_delta) / w.f0_delta_ref, 1.0)
    voiced = min(abs(voiced_frac_delta) / w.voiced_delta_ref, 1.0)
    return _clamp(0.5 * f0 + 0.5 * voiced, 0.0, 1.0)


def _f(d: Any, *path: str) -> float:
    """Safely pull a nested numeric field, defaulting missing/None to 0.0."""
    cur = d
    for k in path:
        if not isinstance(cur, dict) or cur.get(k) is None:
            return 0.0
        cur = cur[k]
    try:
        return float(cur)
    except (TypeError, ValueError):
        return 0.0


def _asr_model(sc: dict) -> str:
    c = sc.get("content")
    if isinstance(c, dict) and c.get("asr_model"):
        return str(c["asr_model"])
    return ""  # not declared -> WER gate dormant (DAILY tier)


def content_gate(sc: dict, w: CompositeWeights = DEFAULT) -> tuple[bool, list]:
    """HIPS hard gate. Returns (disqualified, reasons). Strict superset of the old
    `rel>0 or sim<floor` rule: the WER/ratio/PER gates fire only when their keying field is present."""
    fails: list = []
    if _f(sc, "reliability", "per_1000") > 0.0:
        fails.append("reliability")
    if _f(sc, "speaker_sim", "cosine_mean") < w.sim_floor:
        fails.append("speaker_sim")
    asr = _asr_model(sc)
    wer = _f(sc, "fidelity", "wer")
    if asr:  # AUDIT tier: WER is a hard gate keyed by ASR model
        thr = w.wer_gate_medium if asr == "medium" else w.wer_gate_base
        if wer > thr:
            fails.append(f"wer_{asr}")
    floor = _f(sc, "fidelity", "wer_gt_floor")
    if floor > 0.0 and (wer / floor) > w.ratio_gate:  # the FAIR floor-normalized gate
        fails.append("wer_ratio")
    per = _f(sc, "content", "ctc_per")
    if per > 0.0 and per > w.per_gate:  # DAILY cheap gate
        fails.append("ctc_per")
    return (len(fails) > 0, fails)


def _int_term(sc: dict, w: CompositeWeights = DEFAULT) -> float:
    """Intelligibility term in [0,1], per ASR model; falls back to the cheap CTC-PER proxy only if
    validated (Spearman >= ctc_trust_rho)."""
    wer = _f(sc, "fidelity", "wer")
    if wer > 0.0:
        ref = w.wer_ref_medium if _asr_model(sc) == "medium" else w.wer_ref
        return 1.0 - min(wer / ref, 1.0)
    per = _f(sc, "content", "ctc_per")
    rho = _f(sc, "content", "ctc_wer_spearman")
    if per > 0.0 and rho >= w.ctc_trust_rho:
        return 1.0 - min(per / w.per_ref, 1.0)
    return 0.0


def composite_from_scorecard(sc: dict, w: CompositeWeights = DEFAULT) -> dict:
    """Compute the HIPS composite from a scorecard dict.

    Returns ``{"score", "disqualified", "gate_fails", "wer", "mos", "speaker_sim",
    "prosody_distance", "reliability_per_1000"}``. A disqualified candidate still gets a score for
    transparency but must not be selected.
    """
    wer = _f(sc, "fidelity", "wer")
    mos = _f(sc, "naturalness", "mos_pred_mean")
    sim = _f(sc, "speaker_sim", "cosine_mean")
    rel = _f(sc, "reliability", "per_1000")
    f0d = _f(sc, "prosody", "f0_mean_delta_vs_ref")
    vfd = _f(sc, "prosody", "voiced_frac_delta_vs_ref")

    disqualified, gate_fails = content_gate(sc, w)
    pdist = prosody_distance(f0d, vfd, w)
    intelligibility = _int_term(sc, w)
    naturalness = mos / 5.0
    prosody_term = 1.0 - pdist
    voice = _clamp((sim - w.sim_floor) / w.sim_span, 0.0, 1.0)
    score = (w.w_wer * intelligibility + w.w_mos * naturalness
             + w.w_prosody * prosody_term + w.w_sim * voice)
    return {
        "score": score,
        "disqualified": disqualified,
        "gate_fails": gate_fails,
        "wer": wer,
        "mos": mos,
        "speaker_sim": sim,
        "prosody_distance": pdist,
        "reliability_per_1000": rel,
    }


def composite_score(sc: dict, w: CompositeWeights = DEFAULT) -> float:
    """Just the scalar score (convenience)."""
    return composite_from_scorecard(sc, w)["score"]
