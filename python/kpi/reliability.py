"""Reliability KPIs: per-utterance failure detection.

Each synthesized utterance is checked for a set of failure modes. An utterance
counts as *one* failure if it trips any flag, but the breakdown reports how many
times each individual flag fired (so a single utterance can contribute to
several breakdown counts).

Failure flags
-------------
* ``nan_inf``        - audio contains NaN/Inf samples.
* ``empty_or_short`` - empty audio or shorter than ``0.1 s``.
* ``clipping``       - more than 1% of samples have ``|x| > 0.99``.
* ``duration_outlier`` - seconds-per-character outside ``[0.02, 0.5]`` (too fast
  / too slow for the text length).
* ``asr_gibberish``  - ASR transcript empty or WER >= 1.0 (unintelligible).

All checks are pure numpy; ``asr_gibberish`` is only evaluated when a WER value
is supplied by the caller (it comes from the ASR stage of the scorecard).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

# Thresholds (documented in the module docstring).
MIN_DURATION_S = 0.1
CLIP_LEVEL = 0.99
CLIP_FRACTION = 0.01
MIN_SEC_PER_CHAR = 0.02
MAX_SEC_PER_CHAR = 0.5
GIBBERISH_WER = 1.0

FLAG_NAMES = (
    "nan_inf",
    "empty_or_short",
    "clipping",
    "duration_outlier",
    "asr_gibberish",
)


def check_utterance(
    wav: np.ndarray,
    sr: int,
    text: str,
    wer: Optional[float] = None,
    hyp_text: Optional[str] = None,
) -> dict[str, bool]:
    """Return a dict of failure flags for a single utterance.

    Parameters
    ----------
    wav, sr:
        Synthesized waveform and its sample rate.
    text:
        The reference text that was synthesized (drives the duration-outlier
        check via its character count).
    wer:
        Optional WER from the ASR stage. When provided, ``asr_gibberish`` fires
        if ``wer >= 1.0``.
    hyp_text:
        Optional ASR hypothesis. An empty hypothesis also trips
        ``asr_gibberish``.
    """
    flags = {name: False for name in FLAG_NAMES}

    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=tuple(range(1, x.ndim)))

    # NaN / Inf.
    has_nan_inf = bool(x.size > 0 and not np.all(np.isfinite(x)))
    flags["nan_inf"] = has_nan_inf

    # Empty / too short.
    duration_s = (x.size / sr) if sr and sr > 0 else 0.0
    flags["empty_or_short"] = bool(x.size == 0 or duration_s < MIN_DURATION_S)

    # Clipping (ignore non-finite samples so it is independent of nan_inf).
    if x.size > 0:
        finite = x[np.isfinite(x)]
        if finite.size > 0:
            clip_frac = float(np.mean(np.abs(finite) > CLIP_LEVEL))
            flags["clipping"] = bool(clip_frac > CLIP_FRACTION)

    # Duration outlier vs text length.
    n_chars = len(text.strip()) if text else 0
    if n_chars > 0 and duration_s > 0:
        spc = duration_s / n_chars
        flags["duration_outlier"] = bool(
            spc < MIN_SEC_PER_CHAR or spc > MAX_SEC_PER_CHAR
        )

    # ASR gibberish.
    gibberish = False
    if wer is not None and np.isfinite(wer) and wer >= GIBBERISH_WER:
        gibberish = True
    if hyp_text is not None and hyp_text.strip() == "":
        gibberish = True
    flags["asr_gibberish"] = bool(gibberish)

    return flags


def summarize(
    per_utt_flags: list[dict[str, bool]], n_total: Optional[int] = None
) -> dict:
    """Aggregate per-utterance flags into the reliability sub-scorecard.

    Parameters
    ----------
    per_utt_flags:
        List of per-utterance flag dicts from :func:`check_utterance`.
    n_total:
        Total utterance count to use for the ``per_1000`` rate. Defaults to
        ``len(per_utt_flags)``.

    Returns
    -------
    dict with keys ``failures`` (utterances tripping >=1 flag), ``per_1000``
    (failures per 1000 utterances) and ``breakdown`` (per-flag counts).
    """
    n = n_total if n_total is not None else len(per_utt_flags)
    breakdown = {name: 0 for name in FLAG_NAMES}
    failures = 0
    for flags in per_utt_flags:
        any_flag = False
        for name in FLAG_NAMES:
            if flags.get(name, False):
                breakdown[name] += 1
                any_flag = True
        if any_flag:
            failures += 1
    per_1000 = (1000.0 * failures / n) if n > 0 else 0.0
    return {
        "failures": int(failures),
        "per_1000": float(per_1000),
        "breakdown": breakdown,
    }
