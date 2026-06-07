"""Speaker-similarity KPI via ``resemblyzer`` voice embeddings.

We clone LJSpeech's single speaker, so cosine similarity between the embedding
of a synthesized utterance and that of its reference utterance is a meaningful
measure of how well the fine-tuned voice matches the target speaker identity.

``resemblyzer``'s :class:`VoiceEncoder` is lazy-loaded once. If it (or torch) is
unavailable, :class:`SpeakerSim` reports ``available == False`` and the
aggregate similarity is ``None``.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# resemblyzer expects 16 kHz mono.
EMBED_SAMPLE_RATE = 16000


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors (0.0 if either is zero-norm)."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class SpeakerSim:
    """Lazy ``resemblyzer`` voice encoder for speaker-similarity scoring."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._encoder = None
        self._load_failed = False

    @property
    def available(self) -> bool:
        """``True`` if the voice encoder is (or can still be) loaded."""
        if self._encoder is not None:
            return True
        if self._load_failed:
            return False
        self._ensure_encoder()
        return self._encoder is not None

    def _ensure_encoder(self) -> None:
        if self._encoder is not None or self._load_failed:
            return
        try:
            import torch  # noqa: F401  (imported for its side effects/availability)
            from resemblyzer import VoiceEncoder

            self._encoder = VoiceEncoder(device=self.device)
            logger.info("Loaded resemblyzer VoiceEncoder (device=%s)", self.device)
        except Exception as exc:
            self._load_failed = True
            self._encoder = None
            logger.warning(
                "resemblyzer unavailable (%s); speaker similarity will be null",
                exc,
            )

    def _embed(self, wav: np.ndarray, sr: int) -> Optional[np.ndarray]:
        """Return a normalized speaker embedding for ``wav`` or ``None``."""
        self._ensure_encoder()
        if self._encoder is None:
            return None
        x = np.asarray(wav, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=tuple(range(1, x.ndim)))
        if x.size == 0:
            return None
        try:
            from resemblyzer import preprocess_wav

            # preprocess_wav resamples to 16 kHz, normalizes loudness and trims
            # silence; pass the source_sr so it knows how to resample.
            processed = preprocess_wav(x.astype(np.float64), source_sr=int(sr))
            if processed.size == 0:
                return None
            return self._encoder.embed_utterance(processed)
        except Exception as exc:  # pragma: no cover - runtime embed failure
            logger.warning("Speaker embedding failed: %s", exc)
            return None

    def cosine(
        self,
        synth_wav: np.ndarray,
        synth_sr: int,
        ref_wav: np.ndarray,
        ref_sr: int,
    ) -> Optional[float]:
        """Cosine similarity between a synth/ref pair, or ``None`` if unavailable."""
        e_synth = self._embed(synth_wav, synth_sr)
        e_ref = self._embed(ref_wav, ref_sr)
        if e_synth is None or e_ref is None:
            return None
        return _cosine(e_synth, e_ref)


def aggregate(cosines: list[Optional[float]]) -> dict[str, Optional[float]]:
    """Aggregate per-pair cosines into mean/std plus a compared-pair count.

    ``None`` entries (pairs that could not be scored) are dropped. Returns keys
    ``cosine_mean``, ``cosine_std`` and ``n_compared``.
    """
    vals = [float(c) for c in cosines if c is not None and np.isfinite(c)]
    if not vals:
        return {"cosine_mean": None, "cosine_std": None, "n_compared": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "cosine_mean": float(arr.mean()),
        "cosine_std": float(arr.std()),
        "n_compared": int(arr.size),
    }
