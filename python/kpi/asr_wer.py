"""Automatic-speech-recognition based intelligibility metrics.

Transcription uses ``faster-whisper`` (configurable model size, default
``"base"``) running on CPU with ``compute_type="int8"`` so it does not contend
with GPU training. Word/character error rates use ``jiwer`` with a standard
normalization pipeline (lowercase, strip punctuation, collapse whitespace).

Everything degrades gracefully: if ``faster-whisper`` cannot be imported or the
model cannot be loaded, :class:`ASR` reports ``available == False`` and
:func:`ASR.transcribe` returns an empty string. WER/CER fall back to a small
pure-Python Levenshtein implementation when ``jiwer`` is unavailable.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Whisper models are trained on 16 kHz audio.
ASR_SAMPLE_RATE = 16000


# --------------------------------------------------------------------------- #
# Text normalization
# --------------------------------------------------------------------------- #
_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS_RE = re.compile(r"\s+")

# Spoken-form expansion of common abbreviations so e.g. a reference "Mr." (-> "mr") matches an ASR
# that transcribes the *audio* as "mister". Applied SYMMETRICALLY to ref + hyp, so it only ever
# removes a false substitution and never inflates the WER (or the floor-normalized ratio). Kept
# conservative — only unambiguous, high-frequency titles (LJSpeech: mr 212, mrs 225, dr 57, etc 16).
# Ambiguous ones (st=saint/street, no=number/no) are deliberately excluded.
_ABBREV = {"mr": "mister", "mrs": "missus", "dr": "doctor", "etc": "etcetera"}


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, expand common spoken abbreviations, collapse whitespace.

    Used for both reference and hypothesis prior to error-rate computation so that ASR
    punctuation/casing/abbreviation-spelling choices do not inflate the error rates. (Numbers are
    already word-expanded upstream in data_prep via LJSpeech's normalized_text.)
    """
    if not text:
        return ""
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    return " ".join(_ABBREV.get(t, t) for t in text.split()).strip()


# --------------------------------------------------------------------------- #
# Audio helpers
# --------------------------------------------------------------------------- #
def _to_mono_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    """Return ``wav`` as float32 mono resampled to 16 kHz for the ASR model."""
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        # Average channels -> mono.
        x = x.mean(axis=tuple(range(1, x.ndim)))
    if sr != ASR_SAMPLE_RATE and x.size > 0:
        try:
            import librosa

            x = librosa.resample(
                x, orig_sr=int(sr), target_sr=ASR_SAMPLE_RATE
            ).astype(np.float32)
        except Exception as exc:  # pragma: no cover - librosa missing/odd sr
            logger.warning("ASR resample failed (sr=%s): %s", sr, exc)
    return np.ascontiguousarray(x, dtype=np.float32)


# --------------------------------------------------------------------------- #
# ASR engine (lazy)
# --------------------------------------------------------------------------- #
class ASR:
    """Lazy wrapper around a ``faster-whisper`` model.

    The model is loaded on first use. If loading fails the instance stays usable
    but ``available`` is ``False`` and transcriptions are empty strings.
    """

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None
        self._load_attempted = False
        self._load_failed = False

    @property
    def available(self) -> bool:
        """``True`` once a model is (or can still be) loaded successfully."""
        if self._model is not None:
            return True
        if self._load_failed:
            return False
        self._ensure_model()
        return self._model is not None

    def _ensure_model(self) -> None:
        if self._model is not None or self._load_failed:
            return
        self._load_attempted = True
        try:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
            logger.info(
                "Loaded faster-whisper '%s' (device=%s, compute=%s)",
                self.model_size,
                self.device,
                self.compute_type,
            )
        except Exception as exc:
            self._load_failed = True
            self._model = None
            logger.warning(
                "faster-whisper unavailable (%s); ASR metrics will be null", exc
            )

    def transcribe(self, wav: np.ndarray, sr: int) -> str:
        """Transcribe a mono waveform; returns ``""`` if ASR is unavailable.

        Parameters
        ----------
        wav:
            Float32 mono audio in ``[-1, 1]`` (any sample rate; resampled to
            16 kHz internally).
        sr:
            Sample rate of ``wav`` in Hz.
        """
        self._ensure_model()
        if self._model is None:
            return ""
        audio = _to_mono_16k(wav, sr)
        if audio.size == 0:
            return ""
        try:
            segments, _info = self._model.transcribe(
                audio,
                language="en",
                beam_size=5,
            )
            return "".join(seg.text for seg in segments).strip()
        except Exception as exc:  # pragma: no cover - runtime decode failure
            logger.warning("ASR transcription failed: %s", exc)
            return ""


# --------------------------------------------------------------------------- #
# Module-level convenience transcribe (uses a shared default engine)
# --------------------------------------------------------------------------- #
_DEFAULT_ASR: Optional[ASR] = None


def transcribe(wav: np.ndarray, sr: int, model_size: str = "base") -> str:
    """Transcribe ``wav`` using a process-wide default :class:`ASR` engine.

    Convenience for callers that do not manage their own engine. The engine is
    created lazily and reused across calls (re-created if ``model_size``
    changes).
    """
    global _DEFAULT_ASR
    if _DEFAULT_ASR is None or _DEFAULT_ASR.model_size != model_size:
        _DEFAULT_ASR = ASR(model_size=model_size)
    return _DEFAULT_ASR.transcribe(wav, sr)


# --------------------------------------------------------------------------- #
# Error rates
# --------------------------------------------------------------------------- #
def _levenshtein(ref: list, hyp: list) -> int:
    """Edit distance between two token sequences (pure-Python fallback)."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def _rate(ref_tokens: list, hyp_tokens: list) -> float:
    """Error rate = edit_distance / len(ref); handles the empty-ref edge case."""
    if len(ref_tokens) == 0:
        # No reference tokens: 0.0 if hypothesis also empty, else fully wrong.
        return 0.0 if len(hyp_tokens) == 0 else 1.0
    return _levenshtein(ref_tokens, hyp_tokens) / len(ref_tokens)


def wer_cer(ref_text: str, hyp_text: str) -> tuple[float, float]:
    """Compute (WER, CER) between a reference and hypothesis string.

    Both strings are normalized with :func:`normalize_text` first. ``jiwer`` is
    used when available; otherwise a pure-Python Levenshtein fallback produces
    identical word/character error rates.

    Edge cases: an empty normalized reference yields ``0.0`` when the hypothesis
    is also empty and ``1.0`` otherwise (so a model that emits audio for silence
    is penalized).
    """
    ref = normalize_text(ref_text)
    hyp = normalize_text(hyp_text)

    try:
        import jiwer

        # jiwer raises on an empty reference; handle those ourselves for
        # consistent, well-defined behavior.
        if ref == "":
            return (
                (0.0, 0.0)
                if hyp == ""
                else (1.0, 1.0)
            )
        wer = float(jiwer.wer(ref, hyp))
        cer = float(jiwer.cer(ref, hyp))
        return wer, cer
    except Exception as exc:  # pragma: no cover - jiwer missing or errored
        logger.debug("jiwer unavailable, using fallback edit distance: %s", exc)

    wer = _rate(ref.split(), hyp.split())
    cer = _rate(list(ref.replace(" ", "")), list(hyp.replace(" ", "")))
    return wer, cer
