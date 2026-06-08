"""Exponential Moving Average of the VITS generator weights.

EMA of the generator is a cheap, well-established quality boost for GAN-based TTS: the
averaged weights are smoother and usually synthesize better than the raw last-step weights.
We keep a shadow copy of ``model_g``'s float tensors, update it every batch, and
store/copy/restore around KPI synthesis + final export so metrics and the deployable voice
use the EMA weights — while training continues on the live weights.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, Optional

import torch
from pytorch_lightning.callbacks import Callback


class EmaCallback(Callback):
    def __init__(self, decay: float = 0.9999):
        self.decay = float(decay)
        self.shadow: Optional[Dict[str, torch.Tensor]] = None
        self._backup: Optional[Dict[str, torch.Tensor]] = None

    def on_fit_start(self, trainer, pl_module):
        if self.decay <= 0:
            return
        self.shadow = {
            k: v.detach().clone()
            for k, v in pl_module.model_g.state_dict().items()
            if torch.is_floating_point(v)
        }

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.shadow is None:
            return
        for k, v in pl_module.model_g.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    # --- swap helpers (used by the KPI callback + final export) ----------------
    @torch.no_grad()
    def store_and_copy(self, pl_module) -> bool:
        """Back up live generator weights and load EMA weights. Returns True if applied."""
        if self.shadow is None:
            return False
        sd = pl_module.model_g.state_dict()
        self._backup = {k: sd[k].detach().clone() for k in self.shadow}
        for k in self.shadow:
            sd[k].copy_(self.shadow[k])
        return True

    @torch.no_grad()
    def restore(self, pl_module) -> None:
        if self._backup is None:
            return
        sd = pl_module.model_g.state_dict()
        for k in self._backup:
            sd[k].copy_(self._backup[k])
        self._backup = None

    @torch.no_grad()
    def on_train_end(self, trainer, pl_module):
        """Persist the EMA generator weights next to the checkpoints for export."""
        if self.shadow is None:
            return
        ckpt_dir = getattr(trainer, "default_root_dir", ".") or "."
        out = os.path.join(ckpt_dir, "ema_generator.pt")
        try:
            torch.save({k: v.cpu() for k, v in self.shadow.items()}, out)
        except (OSError, RuntimeError) as exc:
            # Best-effort artifact: a failed EMA dump must not abort training, but it is reported
            # explicitly (not silently swallowed) with the path for repair.
            print(f"[ema] could not persist EMA weights to {out}: {exc}", file=sys.stderr)
