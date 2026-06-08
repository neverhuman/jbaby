"""Gaussian-noise-in-MAS warmup (VITS2, arXiv:2307.16430) via a runtime monkeypatch.

VITS2 hardens alignment by adding small, annealed Gaussian noise to the Monotonic Alignment Search
objective (``neg_cent``) early in training, which improves intelligibility (lower WER). The MAS call
site (`piper_train.vits.models` line ~647) invokes ``monotonic_align.maximum_path(neg_cent, mask)``
by attribute lookup on the imported module object, and the whole block runs under ``torch.no_grad``.
So we can inject noise by replacing ``monotonic_align.maximum_path`` at runtime — **no vendored edit**
and autograd-safe. The injected scale is annealed to 0 by the trainer via ``set_scale``.

We warm-start from an already-aligned voice (lessac-low), so the default noise is small and short:
this is gentle *hardening*, not from-scratch alignment learning (too much would hurt a good alignment).
"""
from __future__ import annotations

import torch

import piper_train.vits.monotonic_align as _ma

_STATE = {"scale": 0.0}


def set_scale(scale: float) -> None:
    """Set the current MAS-noise std multiplier (0 disables injection)."""
    _STATE["scale"] = float(scale)


def get_scale() -> float:
    return _STATE["scale"]


def install_mas_noise_patch() -> None:
    """Idempotently wrap ``monotonic_align.maximum_path`` to add annealed noise to neg_cent."""
    if getattr(_ma, "_jbaby_patched", False):
        return
    _orig = _ma.maximum_path

    def _patched(neg_cent, mask):
        s = _STATE["scale"]
        if s > 0.0:
            neg_cent = neg_cent + torch.std(neg_cent) * torch.randn_like(neg_cent) * s
        return _orig(neg_cent, mask)

    _ma.maximum_path = _patched
    _ma._jbaby_patched = True
    _ma._jbaby_orig_maximum_path = _orig
