#!/usr/bin/env python3
"""Inference-scale sweep — a zero-size, zero-retrain quality lever.

Piper exposes three inference knobs (``noise_scale``, ``length_scale``, ``noise_w``) that change
sampling variability, pacing, and duration-predictor noise. They were never tuned — the shipped
config carries Piper's stock defaults (0.667 / 1.0 / 0.8). This grid-sweeps them on a held-out
subset, scores each cell with the *same* composite objective used for checkpoint selection
(``kpi.composite``), and reports the winning triple. The model architecture/size is untouched.

The model is loaded once and the Scorer (ASR/speaker/MOS) is built once and reused across all cells,
so the cost is ~(cells x subset) synth+score passes. Run on GPU for a full grid; on CPU keep the
grid/subset modest.

Example:
  micromamba run -r ~/.micromamba -n jbaby python inference/scale_sweep.py \
    --checkpoint checkpoints/jbaby-low-v2/jbaby-low-step=12000.ckpt \
    --val-dataset data/proc_val/dataset.jsonl --device cpu --subset 32 \
    --out runs/smart/scale_sweep.jsonl
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from piper_train.vits.lightning import VitsModel
from synth import load_val_items, load_ref_wav, synth_one
from kpi.scorecard import Scorer
from kpi.composite import composite_from_scorecard, DEFAULT
from common.metrics_io import iso_now


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def score_cell(model, dev, sr, val_items, scorer, noise_scale, length_scale, noise_w):
    """Synthesize the subset at the given scales and return the full scorecard."""
    items = []
    for it in val_items:
        o = synth_one(
            model, it["phoneme_ids"], dev,
            noise_scale=noise_scale, length_scale=length_scale, noise_w=noise_w,
        )
        ref = load_ref_wav(it.get("audio_norm_path"))
        items.append({
            "text": it["text"], "synth_wav": o["wav"], "synth_sr": sr,
            "synth_time_s": o["synth_time_s"], "first_audio_s": o["first_audio_s"],
            "ref_wav": ref, "ref_sr": sr if ref is not None else None,
        })
    return scorer.score(items)


def main():
    p = argparse.ArgumentParser(description="Inference-scale sweep scored by the composite objective")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--val-dataset", required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--subset", type=int, default=32, help="utterances per cell")
    p.add_argument("--offset", type=int, default=0, help="skip the first N val items (for a disjoint confirm set)")
    p.add_argument("--whisper-size", default="base")
    p.add_argument("--noise-scales", default="0.5,0.667,0.8", type=_floats)
    p.add_argument("--length-scales", default="0.95,1.0,1.05", type=_floats)
    p.add_argument("--noise-w", default="0.6,0.8", type=_floats)
    p.add_argument("--out", default=os.path.join(ROOT, "..", "runs", "smart", "scale_sweep.jsonl"))
    a = p.parse_args()

    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = VitsModel.load_from_checkpoint(a.checkpoint, dataset=None).eval().to(dev)
    sr = int(model.hparams.sample_rate)

    # Load enough val items to cover offset+subset, then take the window.
    all_items = load_val_items(a.val_dataset, limit=a.offset + a.subset)
    val_items = all_items[a.offset:a.offset + a.subset]
    if not val_items:
        raise SystemExit(f"no val items in window offset={a.offset} subset={a.subset}")

    scorer = Scorer(device="cpu", whisper_size=a.whisper_size, enable_speaker=True, enable_mos=True)

    grid = list(itertools.product(a.noise_scales, a.length_scales, a.noise_w))
    print(f"sweeping {len(grid)} cells x {len(val_items)} utts "
          f"(ckpt={os.path.basename(a.checkpoint)}, device={dev})", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    results = []
    for i, (ns, ls, nw) in enumerate(grid, 1):
        sc = score_cell(model, dev, sr, val_items, scorer, ns, ls, nw)
        comp = composite_from_scorecard(sc)
        rec = {
            "t": iso_now(),
            "checkpoint": os.path.basename(a.checkpoint),
            "scales": {"noise_scale": ns, "length_scale": ls, "noise_w": nw},
            "composite": comp,
            "scorecard": sc,
        }
        results.append(rec)
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        flag = "DQ" if comp["disqualified"] else "  "
        print(f"[{i:>2}/{len(grid)}] ns={ns:<5} ls={ls:<5} nw={nw:<4} "
              f"WER={comp['wer']*100:5.1f}% MOS={comp['mos']:.2f} sim={comp['speaker_sim']:.3f} "
              f"score={comp['score']:.4f} {flag}", flush=True)

    eligible = [r for r in results if not r["composite"]["disqualified"]]
    pool = eligible or results
    best = max(pool, key=lambda r: r["composite"]["score"])
    default_cell = next(
        (r for r in results
         if abs(r["scales"]["noise_scale"] - 0.667) < 1e-6
         and abs(r["scales"]["length_scale"] - 1.0) < 1e-6
         and abs(r["scales"]["noise_w"] - 0.8) < 1e-6),
        None,
    )
    summary = {
        "winner": best["scales"],
        "winner_composite": best["composite"],
        "default_composite": default_cell["composite"] if default_cell else None,
        "weights": DEFAULT.__dict__,
        "n_cells": len(grid),
        "subset": len(val_items),
        "offset": a.offset,
    }
    print("\n=== SWEEP WINNER ===")
    print(json.dumps(summary, indent=2, default=str))
    # Also drop a sidecar JSON with just the summary (easy to consume in A3).
    with open(a.out + ".best.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)


if __name__ == "__main__":
    main()
