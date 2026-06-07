#!/usr/bin/env python3
"""One-shot FULL TTS KPI scorecard (including predicted-MOS) for a trained checkpoint.

Complements the in-training KPI (which runs with --no-mos so a mid-train torch.hub download
can't stall it): loads a checkpoint, synthesizes a held-out subset, and scores all 8 KPI
dimensions incl. UTMOS predicted-MOS. Writes runs/final_eval.jsonl and prints the scorecard.

Example:
  micromamba run -r ~/.micromamba -n jbaby python inference/final_eval.py \
    --checkpoint checkpoints/jbaby-low/last.ckpt --val-dataset data/proc_val/dataset.jsonl \
    --device cpu --subset 50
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
from synth import load_val_items, load_ref_wav, synth_one
from kpi.scorecard import Scorer
from common.metrics_io import iso_now


def main():
    p = argparse.ArgumentParser(description="Full KPI scorecard (incl. predicted-MOS) for a checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--val-dataset", required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--subset", type=int, default=50)
    p.add_argument("--whisper-size", default="base")
    p.add_argument("--no-mos", action="store_true")
    p.add_argument("--out", default=os.path.join(ROOT, "..", "runs", "final_eval.jsonl"))
    a = p.parse_args()

    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = VitsModel.load_from_checkpoint(a.checkpoint, dataset=None).eval().to(dev)
    sr = int(model.hparams.sample_rate)

    items = []
    for it in load_val_items(a.val_dataset, limit=a.subset):
        o = synth_one(model, it["phoneme_ids"], dev)
        ref = load_ref_wav(it.get("audio_norm_path"))
        items.append({
            "text": it["text"], "synth_wav": o["wav"], "synth_sr": sr,
            "synth_time_s": o["synth_time_s"], "first_audio_s": o["first_audio_s"],
            "ref_wav": ref, "ref_sr": sr if ref is not None else None,
        })

    scorer = Scorer(device="cpu", whisper_size=a.whisper_size, enable_speaker=True, enable_mos=not a.no_mos)
    sc = scorer.score(items)
    sc["runtime"] = {
        "params_m": round(sum(x.numel() for x in model.parameters()) / 1e6, 2),
        "gen_params_m": round(sum(x.numel() for x in model.model_g.parameters()) / 1e6, 2),
        "checkpoint_mb": round(os.path.getsize(a.checkpoint) / 1e6, 1),
        "device": str(dev),
    }
    rec = {"t": iso_now(), "checkpoint": os.path.basename(a.checkpoint), "subset": len(items), "scorecard": sc}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(json.dumps(sc, indent=2, default=str))


if __name__ == "__main__":
    main()
