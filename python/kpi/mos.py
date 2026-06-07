"""Optional no-reference predicted MOS via UTMOS.

This produces a **predicted** mean-opinion-score proxy using the UTMOS model
(`tarepan/SpeechMOS` -> ``utmos22_strong``). It is *not* a human MOS and must
never be presented as one - it is only useful as a relative naturalness signal
across training checkpoints.

If torch or the model cannot be loaded (e.g. offline), the predictor reports
``available == False`` and the scorecard records ``method="none"`` with a
``null`` value.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# UTMOS22 operates on 16 kHz mono audio.
MOS_SAMPLE_RATE = 16000

# Candidate (repo, model) pairs tried in order.
_MODEL_CANDIDATES = (
    ("tarepan/SpeechMOS", "utmos22_strong"),
    ("sarulab-speech/UTMOS22", "utmos22_strong"),
)


class MOSPredictor:
    """Lazy UTMOS predictor. Loads the model from ``torch.hub`` on first use."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._model = None
        self._torch = None
        self._method = "none"
        self._load_failed = False

    @property
    def available(self) -> bool:
        """``True`` if a UTMOS model is (or can still be) loaded."""
        if self._model is not None:
            return True
        if self._load_failed:
            return False
        self._ensure_model()
        return self._model is not None

    @property
    def method(self) -> str:
        """Identifier of the loaded predictor, or ``"none"`` if unavailable."""
        return self._method

    def _ensure_model(self) -> None:
        if self._model is not None or self._load_failed:
            return
        try:
            import torch

            self._torch = torch
        except Exception as exc:
            self._load_failed = True
            logger.warning("torch unavailable (%s); MOS prediction disabled", exc)
            return

        last_exc: Optional[Exception] = None
        for repo, entry in _MODEL_CANDIDATES:
            try:
                model = self._torch.hub.load(repo, entry, trust_repo=True)
                model = model.to(self.device).eval()
                self._model = model
                self._method = f"utmos:{repo}:{entry}"
                logger.info("Loaded UTMOS predictor %s", self._method)
                return
            except Exception as exc:  # pragma: no cover - network/offline
                last_exc = exc
                logger.debug("UTMOS load failed for %s/%s: %s", repo, entry, exc)
        self._load_failed = True
        logger.warning(
            "UTMOS unavailable (%s); MOS will be null", last_exc
        )

    def _to_16k_mono(self, wav: np.ndarray, sr: int):
        """Return a ``(1, T)`` float32 torch tensor at 16 kHz, or ``None``."""
        x = np.asarray(wav, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=tuple(range(1, x.ndim)))
        if x.size == 0:
            return None
        if sr != MOS_SAMPLE_RATE:
            try:
                import librosa

                x = librosa.resample(
                    x, orig_sr=int(sr), target_sr=MOS_SAMPLE_RATE
                ).astype(np.float32)
            except Exception as exc:  # pragma: no cover - resample failure
                logger.warning("MOS resample failed (sr=%s): %s", sr, exc)
                return None
        return self._torch.from_numpy(np.ascontiguousarray(x))[None, :].to(
            self.device
        )

    def predict(self, wav: np.ndarray, sr: int) -> Optional[float]:
        """Predict a MOS proxy for ``wav``; ``None`` when unavailable/failed."""
        self._ensure_model()
        if self._model is None:
            return None
        tensor = self._to_16k_mono(wav, sr)
        if tensor is None:
            return None
        try:
            with self._torch.no_grad():
                score = self._model(tensor, MOS_SAMPLE_RATE)
            return float(np.asarray(score.detach().cpu()).reshape(-1)[0])
        except Exception as exc:  # pragma: no cover - runtime inference failure
            logger.warning("MOS prediction failed: %s", exc)
            return None


def aggregate(
    scores: list[Optional[float]], method: str
) -> dict[str, Optional[float] | str]:
    """Aggregate predicted MOS values into the naturalness sub-scorecard.

    Returns keys ``mos_pred_mean``, ``mos_pred_std`` and ``method``. When no
    valid scores exist (predictor unavailable or every utterance failed), the
    mean/std are ``None`` and ``method`` is forced to ``"none"``.
    """
    vals = [float(s) for s in scores if s is not None and np.isfinite(s)]
    if not vals:
        return {"mos_pred_mean": None, "mos_pred_std": None, "method": "none"}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mos_pred_mean": float(arr.mean()),
        "mos_pred_std": float(arr.std()),
        "method": method,
    }
