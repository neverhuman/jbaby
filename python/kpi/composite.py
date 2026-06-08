"""The composite "best overall" objective — the single Python source of truth.

This mirrors the Rust `composite_score` in `crates/jbaby-kpi/src/lib.rs` exactly so checkpoint
selection (Rust `jbaby-kpi select`), the inference-scale sweep, and the v3 auto-checkpoint callback
all agree on what "best" means. The objective is *intelligible + natural first*: WER and MOS carry
the most weight, prosody-match next, and speaker-similarity is a **floor gate** (below it a candidate
is disqualified) rather than something to maximize. Any reliability failure disqualifies a candidate.

Keep the constants here in sync with `CompositeWeights::default()` on the Rust side.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class CompositeWeights:
    w_wer: float = 0.40
    w_mos: float = 0.35
    w_prosody: float = 0.15
    w_sim: float = 0.10
    wer_ref: float = 0.20      # WER at which the intelligibility term hits 0 (WER 0 -> 1.0)
    sim_floor: float = 0.72    # below this speaker-sim, a candidate is disqualified
    sim_span: float = 0.28     # span above the floor over which the sim term ramps 0 -> 1
    f0_delta_ref: float = 50.0       # Hz of |f0_mean_delta_vs_ref| that saturates the F0 penalty
    voiced_delta_ref: float = 0.30   # |voiced_frac_delta_vs_ref| that saturates the voiced penalty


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


def composite_from_scorecard(sc: dict, w: CompositeWeights = DEFAULT) -> dict:
    """Compute the composite from a scorecard dict.

    Returns ``{"score", "disqualified", "wer", "mos", "speaker_sim", "prosody_distance",
    "reliability_per_1000"}``. A disqualified candidate still gets a score for transparency but
    must not be selected.
    """
    wer = _f(sc, "fidelity", "wer")
    mos = _f(sc, "naturalness", "mos_pred_mean")
    sim = _f(sc, "speaker_sim", "cosine_mean")
    rel = _f(sc, "reliability", "per_1000")
    f0d = _f(sc, "prosody", "f0_mean_delta_vs_ref")
    vfd = _f(sc, "prosody", "voiced_frac_delta_vs_ref")

    disqualified = rel > 0.0 or sim < w.sim_floor
    pdist = prosody_distance(f0d, vfd, w)
    intelligibility = 1.0 - min(wer / w.wer_ref, 1.0)
    naturalness = mos / 5.0
    prosody_term = 1.0 - pdist
    voice = _clamp((sim - w.sim_floor) / w.sim_span, 0.0, 1.0)
    score = (w.w_wer * intelligibility + w.w_mos * naturalness
             + w.w_prosody * prosody_term + w.w_sim * voice)
    return {
        "score": score,
        "disqualified": disqualified,
        "wer": wer,
        "mos": mos,
        "speaker_sim": sim,
        "prosody_distance": pdist,
        "reliability_per_1000": rel,
    }


def composite_score(sc: dict, w: CompositeWeights = DEFAULT) -> float:
    """Just the scalar score (convenience)."""
    return composite_from_scorecard(sc, w)["score"]
