#!/usr/bin/env python3
"""Standalone inference-speed benchmark for a trained/fine-tuned Piper checkpoint.

Measures the runtime-cost / start-speed / throughput KPIs in isolation (no training):
time-to-first-audio (TTFA; non-streaming == full synth latency) and real-time factor
(RTF = synth_time / audio_duration), reported as p50/p95/mean, plus model size. Writes
``runs/bench.json``.

Example:
  micromamba run -r ~/.micromamba -n jbaby python inference/bench.py \
    --checkpoint checkpoints/jbaby-low/last.ckpt --val-dataset data/proc_val/dataset.jsonl \
    --device cuda --n 100 --warmup 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from piper_train.vits.lightning import VitsModel
from common.metrics_io import percentile, iso_now
from synth import load_val_items, synth_one


def main():
    p = argparse.ArgumentParser(description="Piper inference RTF/TTFA benchmark")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--val-dataset", required=True, help="dataset.jsonl with phoneme_ids")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--out", default=os.path.join(ROOT, "..", "runs", "bench.json"))
    args = p.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = VitsModel.load_from_checkpoint(args.checkpoint, dataset=None)
    model.eval().to(device)
    with torch.no_grad():
        model.model_g.dec.remove_weight_norm()
    sr = int(model.hparams.sample_rate)

    items = load_val_items(args.val_dataset, limit=args.n + args.warmup)
    if not items:
        raise SystemExit("No val items found")

    rtfs, ttfas = [], []
    for i, it in enumerate(items):
        out = synth_one(model, it["phoneme_ids"], device)
        if i < args.warmup:
            continue
        dur = len(out["wav"]) / sr if len(out["wav"]) else 0.0
        if dur > 0:
            rtfs.append(out["synth_time_s"] / dur)
            ttfas.append(out["first_audio_s"] * 1000.0)

    params = sum(p_.numel() for p_ in model.parameters())
    result = {
        "t": iso_now(),
        "device": str(device),
        "sample_rate": sr,
        "n": len(rtfs),
        "rtf": {"p50": percentile(rtfs, 50), "p95": percentile(rtfs, 95),
                "mean": (sum(rtfs) / len(rtfs)) if rtfs else None},
        "ttfa_ms": {"p50": percentile(ttfas, 50), "p95": percentile(ttfas, 95),
                    "mean": (sum(ttfas) / len(ttfas)) if ttfas else None},
        "faster_than_realtime_frac": (sum(1 for r in rtfs if r < 1) / len(rtfs)) if rtfs else None,
        "model": {"params_m": round(params / 1e6, 2),
                  "checkpoint_mb": round(os.path.getsize(args.checkpoint) / 1e6, 1)},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
