"""TTS KPI scoring package for the jbaby Piper fine-tuning project.

This package implements a full text-to-speech KPI scorecard. A caller (the
training validation callback) synthesizes audio and then asks this package to
*score* it. Nothing in here synthesizes audio.

Design principles
-----------------
* **Graceful degradation**: every optional model/library is lazy-loaded. If a
  dependency is missing or a model cannot be fetched (e.g. offline), the
  corresponding metric is returned as ``null`` with a ``"method": "none"`` note
  rather than raising.
* **CPU-friendly defaults**: ASR runs on CPU with int8 quantization so it does
  not contend with GPU training.
* **Pure-numpy where possible**: speed/reliability/prosody math avoids heavy
  deps so partial scorecards are still produced while the env warms up.

The public entry point is :class:`kpi.scorecard.Scorer`.
"""

from __future__ import annotations

__all__ = [
    "Scorer",
    "asr_wer",
    "speed",
    "prosody",
    "speaker_sim",
    "reliability",
    "mos",
    "scorecard",
]

__version__ = "0.1.0"


def __getattr__(name: str):  # pragma: no cover - thin lazy re-export
    """Lazily expose :class:`Scorer` without importing heavy deps at import time."""
    if name == "Scorer":
        from .scorecard import Scorer

        return Scorer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
