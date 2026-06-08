#!/usr/bin/env python3
"""Fine-tune a Piper VITS voice (low / 16 kHz, our stand-in for "x_low") on LJSpeech.

Wraps rhasspy/piper's `piper_train` VitsModel with a custom set of callbacks:
  * GpuTelemetryCallback   — NVML/nvidia-smi sampling incl. co-tenant processes -> runs/gpu.jsonl
  * TrainProgressCallback  — brilliant colored per-batch fitness/speed/GPU line -> runs/train.jsonl
  * KpiValidationCallback  — full TTS KPI scorecard every N batches            -> runs/val.jsonl
  * ModelCheckpoint        — periodic checkpoints

Fine-tuning loads weights from a pretrained checkpoint (lessac-low: 16 kHz, 256 symbols,
default 192-channel architecture) into a freshly-constructed model, then trains on our data.

Example:
  micromamba run -r ~/.micromamba -n jbaby python train_xlow.py \
    --dataset-dir data/proc_train --val-dataset data/proc_val/dataset.jsonl \
    --finetune-ckpt checkpoints/lessac-low/lessac-low.ckpt \
    --runs-dir runs --checkpoint-dir checkpoints/jbaby-low \
    --batch-size 32 --max-steps 6000 --val-every-batches 1000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch
from torch.optim.lr_scheduler import LambdaLR
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from rich.console import Console

from piper_train.vits.lightning import VitsModel

from common.metrics_io import JsonlWriter
from callbacks.gpu_telemetry import GpuTelemetryCallback
from callbacks.progress import TrainProgressCallback
from callbacks.kpi_validation import KpiValidationCallback
from callbacks.ema import EmaCallback
from synth import load_val_items

# x-low overrides match piper_train/__main__.py; "default" matches the lessac-low base.
QUALITY_OVERRIDES = {
    "default": {},
    "x-low": {"hidden_channels": 96, "inter_channels": 96, "filter_channels": 384},
}


def _warmup_cosine(warmup: int, total: int, min_ratio: float):
    """LR multiplier: linear warmup over `warmup` steps, then cosine decay to `min_ratio`."""
    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        prog = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return fn


class SmartVitsModel(VitsModel):
    """VitsModel with a fine-tune-appropriate schedule. Base piper uses AdamW + ExponentialLR
    from step 0 with no warmup (a from-scratch schedule); for fine-tuning we want a lower LR,
    a short linear warmup, cosine decay, and weight decay. Schedule params are set as attributes
    by the caller before fit: _warmup_steps, _sched_total (in batches), _lr_min, _weight_decay.
    Pairs with EmaCallback for generator weight averaging."""

    def configure_optimizers(self):
        lr = self.hparams.learning_rate
        wd = getattr(self, "_weight_decay", 0.0)
        warmup = int(getattr(self, "_warmup_steps", 1000))
        total = max(warmup + 1, int(getattr(self, "_sched_total", 10000)))
        min_ratio = max(1e-8, getattr(self, "_lr_min", 1e-6) / max(1e-12, lr))
        opt_g = torch.optim.AdamW(self.model_g.parameters(), lr=lr, betas=self.hparams.betas,
                                  eps=self.hparams.eps, weight_decay=wd)
        opt_d = torch.optim.AdamW(self.model_d.parameters(), lr=lr, betas=self.hparams.betas,
                                  eps=self.hparams.eps, weight_decay=wd)
        fn = _warmup_cosine(warmup, total, min_ratio)
        s_g = {"scheduler": LambdaLR(opt_g, fn), "interval": "step", "frequency": 1}
        s_d = {"scheduler": LambdaLR(opt_d, fn), "interval": "step", "frequency": 1}
        return [opt_g, opt_d], [s_g, s_d]


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune Piper low/16kHz on LJSpeech with KPI scorecard")
    p.add_argument("--dataset-dir", required=True, help="Preprocessed train dir (config.json + dataset.jsonl)")
    p.add_argument("--val-dataset", required=True, help="Preprocessed val dataset.jsonl (for KPI synthesis)")
    p.add_argument("--finetune-ckpt", required=True, help="Pretrained .ckpt to warm-start from (lessac-low)")
    p.add_argument("--runs-dir", default=os.path.join(HERE, "..", "runs"))
    p.add_argument("--checkpoint-dir", default=os.path.join(HERE, "..", "checkpoints", "jbaby-low"))
    p.add_argument("--quality", default="default", choices=list(QUALITY_OVERRIDES))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--smart", action="store_true",
                   help="Fine-tune schedule: AdamW + linear warmup -> cosine decay + weight decay (+ EMA via --ema)")
    p.add_argument("--warmup-steps", type=int, default=1000, help="Warmup length in batches (--smart)")
    p.add_argument("--lr-min", type=float, default=1e-6, help="Cosine floor LR (--smart)")
    p.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay (--smart)")
    p.add_argument("--ema", type=float, default=0.0, help="Generator EMA decay (0=off; recommend 0.9999 with --smart)")
    p.add_argument("--max-steps", type=int, default=6000, help="Trainer max optimizer steps (~2x batches)")
    p.add_argument("--max-epochs", type=int, default=-1, help="If >0, overrides --max-steps")
    p.add_argument("--val-every-batches", type=int, default=1000)
    p.add_argument("--val-subset", type=int, default=50)
    p.add_argument("--display-every", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--accelerator", default="gpu")
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--precision", default="32")
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--checkpoint-every-steps", type=int, default=1000)
    p.add_argument("--max-phoneme-ids", type=int, default=None)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--gpu-interval", type=float, default=2.0)
    p.add_argument("--limit-train-batches", type=float, default=1.0, help="<1.0 or small int for a smoke test")
    p.add_argument("--no-kpi", action="store_true", help="Disable the KPI scorecard (losses/telemetry only)")
    p.add_argument("--no-mos", action="store_true", help="Disable predicted-MOS (UTMOS) to avoid torch.hub download")
    p.add_argument("--whisper-size", default="base")
    return p.parse_args()


def load_finetune_weights(model: VitsModel, ckpt_path: str, console: Console):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    model_keys = set(model.state_dict().keys())
    filtered = {k: v for k, v in state.items() if k in model_keys}
    # shape-mismatch guard (e.g. different phoneme inventory)
    cur = model.state_dict()
    kept = {k: v for k, v in filtered.items() if v.shape == cur[k].shape}
    missing_shape = sorted(set(filtered) - set(kept))
    result = model.load_state_dict(kept, strict=False)
    console.print(
        f"[green]warm-start[/] from {os.path.basename(ckpt_path)}: "
        f"loaded [bold]{len(kept)}[/]/{len(model_keys)} tensors; "
        f"missing {len(result.missing_keys)}, unexpected {len(result.unexpected_keys)}, "
        f"shape-skip {len(missing_shape)}"
    )


def main():
    args = parse_args()
    seed_everything(args.seed, workers=True)
    torch.backends.cudnn.benchmark = True
    console = Console()

    runs_dir = os.path.abspath(args.runs_dir)
    os.makedirs(runs_dir, exist_ok=True)

    with open(os.path.join(args.dataset_dir, "config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)
    num_symbols = int(config["num_symbols"])
    num_speakers = int(config["num_speakers"])
    sample_rate = int(config["audio"]["sample_rate"])
    dataset_path = os.path.join(args.dataset_dir, "dataset.jsonl")

    ModelClass = SmartVitsModel if args.smart else VitsModel
    model = ModelClass(
        num_symbols=num_symbols,
        num_speakers=num_speakers,
        sample_rate=sample_rate,
        dataset=[dataset_path],
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_workers=args.num_workers,
        seed=args.seed,
        validation_split=0.0,          # our 10% holdout is external (KPI); train on all of proc_train
        num_test_examples=0,
        max_phoneme_ids=args.max_phoneme_ids,
        **QUALITY_OVERRIDES[args.quality],
    )
    load_finetune_weights(model, args.finetune_ckpt, console)

    train_size = len(model._train_dataset) if model._train_dataset is not None else 0
    batches_per_epoch = max(1, math.ceil(train_size / args.batch_size))
    total_batches = None
    if args.max_epochs > 0:
        total_batches = batches_per_epoch * args.max_epochs

    if args.smart:
        # scheduler horizon is in *batches* (each of the 2 schedulers steps once per batch).
        sched_total = total_batches if total_batches else max(1, args.max_steps // 2)
        model._warmup_steps = args.warmup_steps
        model._sched_total = sched_total
        model._lr_min = args.lr_min
        model._weight_decay = args.weight_decay
        console.print(f"[cyan]smart schedule[/] lr={args.learning_rate:g} warmup={args.warmup_steps} "
                      f"cosine->{args.lr_min:g} over ~{sched_total} batches, wd={args.weight_decay}, "
                      f"ema={args.ema or 'off'}")

    # writers + telemetry
    train_writer = JsonlWriter(os.path.join(runs_dir, "train.jsonl"))
    val_writer = JsonlWriter(os.path.join(runs_dir, "val.jsonl"))
    telemetry = GpuTelemetryCallback(os.path.join(runs_dir, "gpu.jsonl"), interval=args.gpu_interval)
    progress = TrainProgressCallback(
        console, train_writer, args.batch_size, telemetry=telemetry,
        display_every=args.display_every, total_batches=total_batches,
    )
    callbacks = [telemetry, progress]

    ema = EmaCallback(decay=args.ema) if (args.ema and args.ema > 0) else None
    if ema is not None:
        callbacks.append(ema)  # before KPI so the shadow is updated before KPI synth

    if not args.no_kpi:
        try:
            from kpi.scorecard import Scorer
            scorer = Scorer(device="cpu", whisper_size=args.whisper_size, enable_speaker=True, enable_mos=not args.no_mos)
            val_items = load_val_items(args.val_dataset, limit=args.val_subset)
            console.print(f"[cyan]KPI[/] loaded {len(val_items)} val utterances; scorecard every {args.val_every_batches} batches")
            callbacks.append(KpiValidationCallback(
                console, val_writer, scorer, val_items,
                every_n_batches=args.val_every_batches, subset=args.val_subset,
                telemetry=telemetry, model_sample_rate=sample_rate,
                base_ckpt_path=args.finetune_ckpt, ema=ema,
            ))
        except Exception as e:
            console.print(f"[red]KPI disabled (scorer init failed): {e}[/]")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    callbacks.append(ModelCheckpoint(
        dirpath=args.checkpoint_dir, every_n_train_steps=args.checkpoint_every_steps,
        save_top_k=-1, save_last=True, filename="jbaby-low-{step}",
    ))

    logger = TensorBoardLogger(save_dir=runs_dir, name="tb")
    trainer_kwargs = dict(
        accelerator=args.accelerator,
        devices=args.devices,
        precision=int(args.precision) if args.precision.isdigit() else args.precision,
        callbacks=callbacks,
        logger=logger,
        enable_progress_bar=False,        # we render our own
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,              # PL validation disabled; KPI is our validation
        log_every_n_steps=10,
        default_root_dir=runs_dir,
        limit_train_batches=args.limit_train_batches,
    )
    if args.grad_clip:
        trainer_kwargs["gradient_clip_val"] = args.grad_clip
    if args.max_epochs > 0:
        trainer_kwargs["max_epochs"] = args.max_epochs
    else:
        trainer_kwargs["max_steps"] = args.max_steps

    trainer = Trainer(**trainer_kwargs)
    console.print(f"[bold]Starting fit[/]: train={train_size} utts, {batches_per_epoch} batches/epoch, "
                  f"quality={args.quality}, sr={sample_rate}")
    try:
        trainer.fit(model)
    finally:
        train_writer.close()
        val_writer.close()
    console.print("[bold green]Training complete.[/]")


if __name__ == "__main__":
    main()
