"""Speed / latency KPIs computed from per-utterance timings.

All functions here are pure ``numpy``/``statistics`` so they work even before the
heavy ML dependencies finish installing.

Definitions
-----------
* **TTFA** (time to first audio): ``first_audio_s`` reported by the synthesizer,
  expressed in milliseconds. Percentiles are reported over utterances that have
  a non-null value.
* **RTF** (real-time factor): ``synth_time_s / audio_duration_s`` where
  ``audio_duration_s = len(wav) / sr``. RTF < 1 means faster than real time.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np


def _percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Return the ``q``-th percentile (0-100) of finite ``values`` or ``None``.

    Empty input or input with no finite values yields ``None`` so callers can
    surface a JSON ``null``.
    """
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(np.percentile(arr, q))


def _mean(values: Sequence[float]) -> Optional[float]:
    """Mean of finite ``values`` or ``None`` when there is nothing finite."""
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(arr.mean())


def ttfa_percentiles(
    first_audio_s: Iterable[Optional[float]],
) -> dict[str, Optional[float]]:
    """Compute TTFA p50/p95 in milliseconds from per-utterance ``first_audio_s``.

    Parameters
    ----------
    first_audio_s:
        Iterable of seconds-to-first-audio per utterance. ``None`` / non-finite
        entries are ignored. Streaming synthesizers populate this; non-streaming
        ones typically pass ``None`` for every item, in which case both
        percentiles come back as ``None``.

    Returns
    -------
    dict with keys ``ttfa_ms_p50`` and ``ttfa_ms_p95`` (float milliseconds or
    ``None``).
    """
    ms: list[float] = []
    for v in first_audio_s:
        if v is None:
            continue
        fv = float(v)
        if np.isfinite(fv):
            ms.append(fv * 1000.0)
    return {
        "ttfa_ms_p50": _percentile(ms, 50.0),
        "ttfa_ms_p95": _percentile(ms, 95.0),
    }


def rtf_values(
    synth_time_s: Iterable[float],
    audio_duration_s: Iterable[float],
) -> list[float]:
    """Return the list of finite per-utterance RTF values.

    RTF = ``synth_time_s / audio_duration_s``. Pairs with a non-positive or
    non-finite duration (silence / failed synthesis) are skipped because the
    ratio is undefined.
    """
    out: list[float] = []
    for t, d in zip(synth_time_s, audio_duration_s):
        try:
            tf = float(t)
            df = float(d)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(tf) or not np.isfinite(df) or df <= 0:
            continue
        out.append(tf / df)
    return out


def rtf_stats(rtfs: Sequence[float]) -> dict[str, Optional[float]]:
    """Aggregate RTF values into p50/p95/mean and faster-than-realtime fraction.

    Returns keys ``rtf_p50``, ``rtf_p95``, ``rtf_mean`` and
    ``faster_than_realtime_frac`` (fraction of utterances with RTF < 1). When no
    valid RTF values are present, percentiles/mean are ``None`` and the fraction
    is ``0.0``.
    """
    arr = np.asarray(list(rtfs), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "rtf_p50": None,
            "rtf_p95": None,
            "rtf_mean": None,
            "faster_than_realtime_frac": 0.0,
        }
    return {
        "rtf_p50": float(np.percentile(arr, 50.0)),
        "rtf_p95": float(np.percentile(arr, 95.0)),
        "rtf_mean": float(arr.mean()),
        "faster_than_realtime_frac": float(np.mean(arr < 1.0)),
    }
