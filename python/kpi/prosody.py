"""Prosody KPIs: fundamental frequency (F0) statistics and pause fraction.

F0 is extracted with ``librosa.pyin`` (or the faster ``pyworld`` DIO+StoneMask
when importable). From the voiced F0 track we report mean, std, range and the
voiced fraction. ``pause_frac`` is an RMS-silence ratio (fraction of frames
below a relative energy threshold).

When a reference waveform is supplied, deltas ``(synth - ref)`` for ``f0_mean``
and ``voiced_frac`` are also returned.

All functions degrade gracefully: if no F0 backend is importable, F0 stats come
back as ``None`` (the pause fraction still works on pure numpy).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Pitch search range suitable for a single English (female) speaker like LJ.
F0_FMIN = 65.0
F0_FMAX = 400.0


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _to_mono(wav: np.ndarray) -> np.ndarray:
    """Collapse any multi-channel array to float32 mono."""
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=tuple(range(1, x.ndim)))
    return np.ascontiguousarray(x, dtype=np.float32)


def _f0_track(wav: np.ndarray, sr: int) -> Optional[np.ndarray]:
    """Return an F0 contour in Hz (NaN where unvoiced) or ``None`` on failure.

    Prefers ``pyworld`` (DIO + StoneMask) for speed; falls back to
    ``librosa.pyin``. Returns ``None`` only when *neither* backend is importable
    or both error out, so callers can emit ``null`` F0 stats.
    """
    x = _to_mono(wav)
    if x.size == 0:
        return None

    # --- Fast path: pyworld -------------------------------------------------
    try:
        import pyworld as pw

        xd = x.astype(np.float64)
        _f0, t = pw.dio(
            xd, int(sr), f0_floor=F0_FMIN, f0_ceil=F0_FMAX, frame_period=10.0
        )
        f0 = pw.stonemask(xd, _f0, t, int(sr))
        f0 = np.asarray(f0, dtype=np.float64)
        # pyworld uses 0 for unvoiced; convert to NaN for uniform handling.
        f0[f0 <= 0] = np.nan
        return f0
    except Exception as exc:  # pragma: no cover - pyworld missing/errored
        logger.debug("pyworld F0 unavailable (%s); trying librosa.pyin", exc)

    # --- Fallback: librosa.pyin --------------------------------------------
    try:
        import librosa

        f0, _voiced_flag, _voiced_prob = librosa.pyin(
            x,
            fmin=F0_FMIN,
            fmax=F0_FMAX,
            sr=int(sr),
        )
        return np.asarray(f0, dtype=np.float64)
    except Exception as exc:
        logger.warning("F0 extraction failed (no backend): %s", exc)
        return None


def _f0_summary(f0: Optional[np.ndarray]) -> dict[str, Optional[float]]:
    """Summarize an F0 contour into mean/std/range/voiced-fraction.

    The range uses the 5th-95th voiced percentiles to be robust to octave
    errors. If the contour is ``None`` or has no voiced frames, the Hz stats are
    ``None`` and ``voiced_frac`` is ``0.0``.
    """
    if f0 is None or f0.size == 0:
        return {
            "f0_mean_hz": None,
            "f0_std_hz": None,
            "f0_range_hz": None,
            "voiced_frac": 0.0,
        }
    voiced = f0[np.isfinite(f0)]
    voiced_frac = float(voiced.size) / float(f0.size) if f0.size else 0.0
    if voiced.size == 0:
        return {
            "f0_mean_hz": None,
            "f0_std_hz": None,
            "f0_range_hz": None,
            "voiced_frac": 0.0,
        }
    lo, hi = np.percentile(voiced, [5.0, 95.0])
    return {
        "f0_mean_hz": float(np.mean(voiced)),
        "f0_std_hz": float(np.std(voiced)),
        "f0_range_hz": float(hi - lo),
        "voiced_frac": voiced_frac,
    }


def pause_frac(
    wav: np.ndarray,
    sr: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    rel_threshold: float = 0.10,
) -> float:
    """Fraction of frames whose RMS energy is below a relative threshold.

    The threshold is ``rel_threshold`` times the peak frame RMS, so it adapts to
    overall loudness. Returns a value in ``[0, 1]`` (``1.0`` for empty/silent
    audio).
    """
    x = _to_mono(wav)
    if x.size == 0:
        return 1.0
    frame = max(1, int(round(sr * frame_ms / 1000.0)))
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    if x.size < frame:
        # Single short frame.
        rms = np.sqrt(np.mean(x.astype(np.float64) ** 2))
        peak = rms
        if peak <= 0:
            return 1.0
        return float(rms < rel_threshold * peak)

    n_frames = 1 + (x.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx].astype(np.float64)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    peak = float(rms.max())
    if peak <= 0:
        return 1.0
    thr = rel_threshold * peak
    return float(np.mean(rms < thr))


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def prosody_metrics(
    wav: np.ndarray,
    sr: int,
    ref_wav: Optional[np.ndarray] = None,
    ref_sr: Optional[int] = None,
) -> dict[str, Optional[float]]:
    """Compute per-utterance prosody metrics, with optional reference deltas.

    Parameters
    ----------
    wav, sr:
        Synthesized waveform (float32 mono in ``[-1, 1]``) and its sample rate.
    ref_wav, ref_sr:
        Optional reference waveform and sample rate. When both are provided the
        ``*_delta_vs_ref`` fields are populated as ``synth - ref``.

    Returns
    -------
    dict with keys ``f0_mean_hz``, ``f0_std_hz``, ``f0_range_hz``,
    ``voiced_frac``, ``pause_frac``, ``f0_mean_delta_vs_ref`` and
    ``voiced_frac_delta_vs_ref`` (the last two ``None`` when no reference).
    """
    summary = _f0_summary(_f0_track(wav, sr))
    out: dict[str, Optional[float]] = {
        "f0_mean_hz": summary["f0_mean_hz"],
        "f0_std_hz": summary["f0_std_hz"],
        "f0_range_hz": summary["f0_range_hz"],
        "voiced_frac": summary["voiced_frac"],
        "pause_frac": pause_frac(wav, sr),
        "f0_mean_delta_vs_ref": None,
        "voiced_frac_delta_vs_ref": None,
    }

    if ref_wav is not None and ref_sr is not None:
        ref_summary = _f0_summary(_f0_track(ref_wav, ref_sr))
        if (
            summary["f0_mean_hz"] is not None
            and ref_summary["f0_mean_hz"] is not None
        ):
            out["f0_mean_delta_vs_ref"] = float(
                summary["f0_mean_hz"] - ref_summary["f0_mean_hz"]
            )
        if (
            summary["voiced_frac"] is not None
            and ref_summary["voiced_frac"] is not None
        ):
            out["voiced_frac_delta_vs_ref"] = float(
                summary["voiced_frac"] - ref_summary["voiced_frac"]
            )

    return out
