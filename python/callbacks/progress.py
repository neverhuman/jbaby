"""Live, colored per-batch training progress + per-batch metrics logging.

This is the "brilliant colored output" surface: one styled line per N batches showing
epoch, batch, train "fitness" (generator/discriminator losses), throughput
(samples/s, ms/batch), live GPU memory/util, and an ETA. Every batch is also appended
to ``runs/train.jsonl`` for plotting. Rendering uses ``rich`` (emits ANSI to a TTY or
to a log you can ``tail -f``).
"""
from __future__ import annotations

import time
from typing import Optional

from pytorch_lightning.callbacks import Callback
from rich.console import Console
from rich.panel import Panel

from common.metrics_io import JsonlWriter, iso_now, safe_float


class TrainProgressCallback(Callback):
    def __init__(
        self,
        console: Console,
        train_writer: JsonlWriter,
        batch_size: int,
        telemetry=None,
        display_every: int = 5,
        total_batches: Optional[int] = None,
    ):
        self.console = console
        self.w = train_writer
        self.bs = batch_size
        self.telemetry = telemetry
        self.display_every = max(1, display_every)
        self.total_batches = total_batches
        self.batch_count = 0
        self._t0: Optional[float] = None
        self._ema_sps: Optional[float] = None

    def on_train_start(self, trainer, pl_module):
        self.console.print(
            Panel.fit(
                "[bold green]jbaby[/]  fine-tuning [bold]Piper low / 16 kHz[/] on LJSpeech\n"
                f"[dim]batch_size={self.bs}  device={pl_module.device}  "
                f"params={sum(p.numel() for p in pl_module.parameters())/1e6:.1f}M[/]",
                border_style="green",
                title="training",
            )
        )

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._t0 = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        now = time.perf_counter()
        dt = now - (self._t0 or now)
        self.batch_count += 1
        sps = (self.bs / dt) if dt > 0 else 0.0
        self._ema_sps = sps if self._ema_sps is None else 0.9 * self._ema_sps + 0.1 * sps

        m = trainer.callback_metrics
        lg = safe_float(m.get("loss_gen_all"))
        ld = safe_float(m.get("loss_disc_all"))
        lr = None
        try:
            lr = trainer.optimizers[0].param_groups[0]["lr"]
        except Exception:
            pass
        gpu = self.telemetry.latest if self.telemetry else {}
        rec = {
            "t": iso_now(),
            "global_step": int(getattr(trainer, "global_step", 0)),
            "epoch": int(getattr(trainer, "current_epoch", 0)),
            "batch": self.batch_count,
            "loss_gen": lg,
            "loss_disc": ld,
            "sec_per_batch": dt,
            "samples_per_s": sps,
            "lr": safe_float(lr),
            "gpu_mem_used_mb": gpu.get("mem_used_mb"),
            "gpu_util_pct": gpu.get("util_pct"),
        }
        self.w.append(rec)
        if self.batch_count % self.display_every == 0:
            self._print_line(rec)

    def _print_line(self, r: dict) -> None:
        eta = ""
        if self.total_batches and self._ema_sps:
            bps = self._ema_sps / self.bs
            if bps > 0:
                rem = (self.total_batches - r["batch"]) / bps
                eta = f" [dim]eta[/] [bold]{rem/60:5.1f}m[/]"
        lg = r["loss_gen"]
        ld = r["loss_disc"]
        lg_s = f"{lg:7.3f}" if lg is not None else "   n/a "
        ld_s = f"{ld:7.3f}" if ld is not None else "   n/a "
        gmem = r.get("gpu_mem_used_mb") or 0.0
        gutil = r.get("gpu_util_pct") or 0.0
        self.console.print(
            f"[dim]{r['epoch']:>2}e[/] [bold white]b{r['batch']:>6}[/] "
            f"[cyan]gen[/] {lg_s}  [magenta]disc[/] {ld_s}  "
            f"[green]{r['samples_per_s']:6.1f} smp/s[/] [dim]{r['sec_per_batch']*1000:5.0f}ms[/]  "
            f"[yellow]{gmem/1024:4.1f}GB {int(gutil):3d}%[/]{eta}",
            highlight=False,
        )
