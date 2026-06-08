#!/usr/bin/env python3
"""Checkpoint averaging ("model soup") — a zero-size, no-retrain quality lever.

EMA gave the v2 run its best intelligibility (WER ~7.3% at the peak), but the EMA *shadow* was only
persisted at the very end (`last_ema.ckpt`); the per-step checkpoints hold the noisier **live**
weights, which are over-adapted (high speaker-sim, poor WER). Uniformly averaging the parameters of
several checkpoints approximates that smoothing after the fact — the same idea as Stochastic Weight
Averaging / model soups — without changing the architecture or size.

This averages every floating-point tensor of the state dict across the given checkpoints (non-float
tensors are copied from the last checkpoint) and writes a new, loadable/exportable `.ckpt`.

Example:
  micromamba run -r ~/.micromamba -n jbaby python inference/avg_checkpoints.py \
    --out checkpoints/jbaby-low-v2/soup.ckpt \
    checkpoints/jbaby-low-v2/jbaby-low-step=10000.ckpt \
    checkpoints/jbaby-low-v2/jbaby-low-step=12000.ckpt \
    checkpoints/jbaby-low-v2/jbaby-low-step=14000.ckpt
"""
from __future__ import annotations

import argparse
import os

import torch


def main():
    p = argparse.ArgumentParser(description="Average checkpoint weights (model soup / SWA)")
    p.add_argument("checkpoints", nargs="+", help="2+ .ckpt files to average")
    p.add_argument("--out", required=True, help="output averaged .ckpt path")
    a = p.parse_args()
    if len(a.checkpoints) < 2:
        raise SystemExit("need at least 2 checkpoints to average")

    # Use the last checkpoint as the template (keeps hyper_parameters, non-float buffers, etc.).
    template = torch.load(a.checkpoints[-1], map_location="cpu")
    tmpl_state = template.get("state_dict", template)

    float_keys = [k for k, v in tmpl_state.items() if torch.is_floating_point(v)]
    acc = {k: torch.zeros_like(tmpl_state[k], dtype=torch.float64) for k in float_keys}

    for ck in a.checkpoints:
        d = torch.load(ck, map_location="cpu")
        st = d.get("state_dict", d)
        missing = [k for k in float_keys if k not in st]
        if missing:
            raise SystemExit(f"{ck} missing {len(missing)} expected tensors (e.g. {missing[:3]})")
        for k in float_keys:
            if st[k].shape != tmpl_state[k].shape:
                raise SystemExit(f"shape mismatch for {k} in {ck}")
            acc[k] += st[k].to(torch.float64)
        print(f"  + {os.path.basename(ck)}", flush=True)

    n = len(a.checkpoints)
    for k in float_keys:
        tmpl_state[k] = (acc[k] / n).to(tmpl_state[k].dtype)

    if "state_dict" in template:
        template["state_dict"] = tmpl_state
    else:
        template = tmpl_state

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(template, a.out)
    print(f"averaged {n} checkpoints -> {a.out} ({len(float_keys)} float tensors)")


if __name__ == "__main__":
    main()
