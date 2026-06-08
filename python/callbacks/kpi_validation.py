"""KPI validation callback — the heart of "validation every ~1000 batches".

Every ``every_n_batches`` training batches we put the model in eval mode, synthesize a
fixed held-out subset, score the FULL TTS scorecard (start-speed/TTFA, throughput/RTF,
fidelity/WER-CER, naturalness/predicted-MOS, prosody/F0, speaker-similarity, reliability,
runtime cost), append it to ``runs/val.jsonl``, and print a colored summary panel — then
restore train mode. Failures here never crash training (wrapped + logged).
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import torch
from pytorch_lightning.callbacks import Callback
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from common.metrics_io import JsonlWriter, iso_now
from kpi.composite import composite_from_scorecard
from synth import load_ref_wav, synth_one


class KpiValidationCallback(Callback):
    def __init__(
        self,
        console: Console,
        val_writer: JsonlWriter,
        scorer,
        val_items: List[Dict[str, Any]],
        every_n_batches: int = 1000,
        subset: int = 50,
        telemetry=None,
        model_sample_rate: int = 16000,
        base_ckpt_path: Optional[str] = None,
        run_at_start: bool = True,
        ema=None,
        checkpoint_dir: Optional[str] = None,
        patience: int = 0,
        min_delta: float = 0.0,
    ):
        self.console = console
        self.w = val_writer
        self.scorer = scorer
        self.val_items = val_items[:subset]
        self.every_n = max(1, every_n_batches)
        self.telemetry = telemetry
        self.sr = model_sample_rate
        self.base_ckpt_path = base_ckpt_path
        self.ema = ema
        self.run_at_start = run_at_start
        self.batch_count = 0
        # B1/B2: composite-driven best-checkpoint selection + early stopping. When checkpoint_dir
        # is set, we save best.ckpt (+ best.json) whenever the composite "best overall" improves,
        # so we ship the genuine peak — not the over-trained tail. patience>0 stops training after
        # that many consecutive validations with no eligible improvement.
        self.checkpoint_dir = checkpoint_dir
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_score: Optional[float] = None
        self.best_tag: Optional[str] = None
        self.no_improve = 0
        try:
            import psutil  # noqa: F401
            self._psutil = psutil
        except Exception:
            self._psutil = None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.batch_count += 1
        if self.run_at_start and self.batch_count == 1:
            self._run(trainer, pl_module, tag="baseline@1")
        elif self.batch_count % self.every_n == 0:
            self._run(trainer, pl_module, tag=f"step@{self.batch_count}")

    def on_train_end(self, trainer, pl_module):
        self._run(trainer, pl_module, tag="final")
        self.w.close()

    # --------------------------------------------------------------------------
    def _run(self, trainer, pl_module, tag: str):
        if not self.val_items:
            return
        was_training = pl_module.training
        applied_ema = False
        try:
            pl_module.eval()
            if self.ema is not None:
                applied_ema = self.ema.store_and_copy(pl_module)  # synthesize with EMA weights
            device = pl_module.device
            items = []
            for it in self.val_items:
                out = synth_one(pl_module, it["phoneme_ids"], device)
                ref = load_ref_wav(it.get("audio_norm_path"))
                items.append({
                    "text": it["text"],
                    "synth_wav": out["wav"],
                    "synth_sr": self.sr,
                    "synth_time_s": out["synth_time_s"],
                    "first_audio_s": out["first_audio_s"],
                    "ref_wav": ref,
                    "ref_sr": self.sr if ref is not None else None,
                })
            scorecard = self.scorer.score(items)
            scorecard["runtime"] = self._runtime(pl_module)
            scorecard["runtime"]["ema"] = bool(applied_ema)
            rec = {
                "t": iso_now(),
                "global_step": int(getattr(trainer, "global_step", 0)),
                "batch": self.batch_count,
                "tag": tag,
                "scorecard": scorecard,
            }
            self.w.append(rec)
            self._print(scorecard, tag, rec["global_step"])
            # B1/B2: composite best-checkpoint + early stopping. Done here (inside the try, before
            # the finally restores live weights) so the saved best.ckpt holds the *scored* weights —
            # i.e. the EMA-smoothed generator when EMA is active. The frozen baseline is never saved.
            if tag != "baseline@1":
                self._maybe_select(trainer, rec, scorecard)
        except Exception as e:  # never kill training on a KPI hiccup
            self.console.print(f"[red]KPI validation failed ({tag}): {e}[/]")
        finally:
            if applied_ema and self.ema is not None:
                self.ema.restore(pl_module)
            if was_training:
                pl_module.train()

    def _maybe_select(self, trainer, rec: Dict[str, Any], scorecard: Dict[str, Any]) -> None:
        comp = composite_from_scorecard(scorecard)
        score, dq = comp["score"], comp["disqualified"]
        tag = rec["tag"]
        if dq:
            self.console.print(
                f"[dim]composite {score:.4f} ({tag}) — disqualified "
                f"(sim<{0.72:g} or reliability failure); not eligible[/]"
            )
            self.no_improve += 1
        elif self.best_score is None or score > self.best_score + self.min_delta:
            prev = "—" if self.best_score is None else f"{self.best_score:.4f}"
            self.best_score, self.best_tag, self.no_improve = score, tag, 0
            self.console.print(
                f"[bold green]composite {score:.4f} ({tag}) — new best[/] (was {prev})"
            )
            self._save_best(trainer, rec, comp)
        else:
            self.no_improve += 1
            self.console.print(
                f"[yellow]composite {score:.4f} ({tag}) — no improvement "
                f"({self.no_improve}/{self.patience if self.patience else '∞'}, best {self.best_score:.4f})[/]"
            )
        # Only early-stop once we actually have an eligible best to fall back on — otherwise keep
        # training to find one (a run that is all-disqualified so far must not stop early).
        if self.patience and self.best_score is not None and self.no_improve >= self.patience:
            self.console.print(
                f"[bold magenta]early stop:[/] composite has not improved for {self.no_improve} "
                f"validations (best {self.best_score:.4f} @ {self.best_tag}); stopping."
            )
            trainer.should_stop = True

    def _save_best(self, trainer, rec: Dict[str, Any], comp: Dict[str, Any]) -> None:
        if not self.checkpoint_dir:
            return
        try:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            ckpt_path = os.path.join(self.checkpoint_dir, "best.ckpt")
            trainer.save_checkpoint(ckpt_path)
            meta = {
                "tag": rec["tag"],
                "global_step": rec["global_step"],
                "batch": rec["batch"],
                "composite": comp,
                "ema": bool(rec["scorecard"].get("runtime", {}).get("ema")),
                "scorecard": rec["scorecard"],
            }
            with open(os.path.join(self.checkpoint_dir, "best.json"), "w", encoding="utf-8") as f:
                import json as _json
                _json.dump(meta, f, indent=2, default=str)
        except (OSError, RuntimeError) as e:
            self.console.print(f"[red]failed to save best.ckpt: {e}[/]")

    def _runtime(self, pl_module) -> Dict[str, Any]:
        rt: Dict[str, Any] = {}
        try:
            rt["params_m"] = round(sum(p.numel() for p in pl_module.parameters()) / 1e6, 2)
            rt["gen_params_m"] = round(sum(p.numel() for p in pl_module.model_g.parameters()) / 1e6, 2)
        except Exception:
            pass
        if self.base_ckpt_path and os.path.exists(self.base_ckpt_path):
            rt["base_ckpt_mb"] = round(os.path.getsize(self.base_ckpt_path) / 1e6, 1)
        g = self.telemetry.latest if self.telemetry else {}
        rt["gpu_mem_used_mb"] = g.get("mem_used_mb")
        rt["gpu_ours_mem_mb"] = g.get("ours_mem_mb")
        rt["gpu_power_w"] = g.get("power_w")
        if self._psutil is not None:
            try:
                rt["cpu_pct"] = self._psutil.cpu_percent(interval=None)
                rt["ram_used_gb"] = round(self._psutil.virtual_memory().used / 1e9, 1)
            except Exception:
                pass
        return rt

    def _print(self, sc: Dict[str, Any], tag: str, step: int) -> None:
        def g(d, *keys, default=None):
            for k in keys:
                if d is None:
                    return default
                d = d.get(k) if isinstance(d, dict) else default
            return d if d is not None else default

        def fmt(v, spec="{:.3f}"):
            return spec.format(v) if isinstance(v, (int, float)) else "n/a"

        table = Table(show_header=False, box=None, pad_edge=False)
        table.add_column(justify="left", style="bold")
        table.add_column(justify="left")
        rtf50 = g(sc, "throughput", "rtf_p50")
        rtf_color = "green" if isinstance(rtf50, (int, float)) and rtf50 < 1 else "red"
        table.add_row("start speed", f"TTFA p50 {fmt(g(sc,'start_speed','ttfa_ms_p50'),'{:.0f}')} ms  p95 {fmt(g(sc,'start_speed','ttfa_ms_p95'),'{:.0f}')} ms")
        table.add_row("throughput", f"RTF p50 [{rtf_color}]{fmt(rtf50)}[/] p95 {fmt(g(sc,'throughput','rtf_p95'))}  faster-than-RT {fmt(g(sc,'throughput','faster_than_realtime_frac'),'{:.0%}')}")
        table.add_row("fidelity", f"WER [bold]{fmt(g(sc,'fidelity','wer'),'{:.1%}')}[/]  CER {fmt(g(sc,'fidelity','cer'),'{:.1%}')}")
        table.add_row("naturalness", f"MOS(pred) {fmt(g(sc,'naturalness','mos_pred_mean'))}  [dim]({g(sc,'naturalness','method',default='n/a')})[/]")
        table.add_row("prosody", f"F0 {fmt(g(sc,'prosody','f0_mean_hz'),'{:.0f}')}±{fmt(g(sc,'prosody','f0_std_hz'),'{:.0f}')} Hz  voiced {fmt(g(sc,'prosody','voiced_frac'),'{:.0%}')}  pause {fmt(g(sc,'prosody','pause_frac'),'{:.0%}')}")
        table.add_row("speaker sim", f"cosine {fmt(g(sc,'speaker_sim','cosine_mean'))} (n={g(sc,'speaker_sim','n_compared',default=0)})")
        table.add_row("reliability", f"{g(sc,'reliability','failures',default=0)} fail  ({fmt(g(sc,'reliability','per_1000'),'{:.0f}')}/1000)")
        rt = sc.get("runtime", {})
        table.add_row("runtime", f"{rt.get('params_m','?')}M params  VRAM {fmt(rt.get('gpu_ours_mem_mb'),'{:.0f}')}MB  pow {fmt(rt.get('gpu_power_w'),'{:.0f}')}W")
        self.console.print(Panel(table, title=f"[bold cyan]KPI scorecard[/]  {tag}  (step {step}, n={sc.get('n','?')})", border_style="cyan"))
