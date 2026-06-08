#!/usr/bin/env python3
"""Fair WER audit — the FLY-TTS-comparable intelligibility measurement.

Beating FLY-TTS's *absolute* 1.77% WER is structurally impossible at 16 kHz: whisper-medium
transcribes even the REAL human LJSpeech recording at ~2.53% WER at 16 kHz (the ASR floor). So the
only honest, apples-to-apples metric is the **floor-normalized ratio**:

    ratio = WER_synth(medium) / WER_ground_truth_floor(medium)

FLY-TTS's ratio is 1.77/1.56 = 1.13x. We beat FLY-TTS *at our size* iff our ratio <= ~1.13x.

This synthesizes a seeded subset from a checkpoint, runs whisper-medium on BOTH the synth and the real
reference audio through the identical pipeline, and reports WER, the GT floor, the ratio, and a
bootstrap 95% CI. ASR model size is configurable (default medium, to match FLY-TTS); base is the
cheaper-but-higher-floor option.

Example:
  micromamba run -r ~/.micromamba -n jbaby python inference/fair_audit.py \
    --checkpoint checkpoints/jbaby-low-v5conv/best.ckpt --val-manifest data/val_manifest.jsonl \
    --n 300 --whisper-size medium --noise-scale 0.5 --length-scale 0.95 --noise-w 0.8
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch

from piper_train.vits.lightning import VitsModel
from synth import load_val_items, synth_one
from kpi.asr_wer import ASR, wer_cer


def _load_wav(path):
    import soundfile as sf
    w, sr = sf.read(path, dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    return w, sr


def _bootstrap_ci(values, n_boot=2000, seed=1):
    rng = random.Random(seed)
    m = len(values)
    if m == 0:
        return (float("nan"), float("nan"))
    means = sorted(
        100.0 * np.mean([values[rng.randrange(m)] for _ in range(m)]) for _ in range(n_boot)
    )
    return (round(means[int(0.025 * n_boot)], 2), round(means[int(0.975 * n_boot)], 2))


def main():
    p = argparse.ArgumentParser(description="Fair (floor-normalized) WER audit vs FLY-TTS")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--val-dataset", default=os.path.join(ROOT, "..", "data", "proc_val", "dataset.jsonl"),
                   help="preprocessed dataset.jsonl (phoneme_ids + audio_norm_path) to synth from")
    p.add_argument("--val-manifest", default=os.path.join(ROOT, "..", "data", "val_manifest.jsonl"),
                   help="manifest with id/text/ref_wav_16k (for the real-audio GT floor)")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=20240608)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--whisper-size", default="medium", help="medium = FLY-TTS-comparable; base = cheaper, higher floor")
    p.add_argument("--noise-scale", type=float, default=0.667)
    p.add_argument("--length-scale", type=float, default=1.0)
    p.add_argument("--noise-w", type=float, default=0.8)
    p.add_argument("--flytts-ratio", type=float, default=1.13)
    p.add_argument("--out", default=os.path.join(ROOT, "..", "runs", "fair_audit.json"))
    a = p.parse_args()

    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = VitsModel.load_from_checkpoint(a.checkpoint, dataset=None).eval().to(dev)
    sr = int(model.hparams.sample_rate)

    # Pair the preprocessed val items (for synthesis) with the manifest (for the real-audio floor),
    # by utterance id, then take a fixed seeded subset.
    manifest = {}
    for line in open(a.val_manifest, encoding="utf-8"):
        line = line.strip()
        if line:
            d = json.loads(line)
            if d.get("ref_wav_16k") and os.path.exists(d["ref_wav_16k"]):
                manifest[d["id"]] = d
    items = load_val_items(a.val_dataset)  # has phoneme_ids + text + audio_norm_path
    # match items to manifest by text (ids aren't in proc dataset); fall back to order
    paired = []
    for it in items:
        # find a manifest entry with matching text
        for mid, m in manifest.items():
            if m["text"].strip() == (it.get("text") or "").strip():
                paired.append((it, m)); manifest.pop(mid); break
    random.Random(a.seed).shuffle(paired)
    paired = paired[: a.n]
    if not paired:
        raise SystemExit("no paired (proc-item, manifest-ref) utterances found")

    asr = ASR(model_size=a.whisper_size)
    if not asr.available:
        raise SystemExit(f"whisper-{a.whisper_size} unavailable")

    print(f"fair audit: {len(paired)} utts, ASR=whisper-{a.whisper_size}, "
          f"scales={a.noise_scale}/{a.length_scale}/{a.noise_w}", flush=True)
    synth_wers, real_wers = [], []
    for i, (it, m) in enumerate(paired):
        o = synth_one(model, it["phoneme_ids"], dev,
                      noise_scale=a.noise_scale, length_scale=a.length_scale, noise_w=a.noise_w)
        synth_wers.append(wer_cer(m["text"], asr.transcribe(o["wav"], sr))[0])
        rw, rsr = _load_wav(m["ref_wav_16k"])
        real_wers.append(wer_cer(m["text"], asr.transcribe(rw, rsr))[0])
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(paired)} ...", flush=True)

    sm, rm = 100 * np.mean(synth_wers), 100 * np.mean(real_wers)
    ratio = sm / rm if rm > 0 else float("inf")
    out = {
        "checkpoint": os.path.basename(a.checkpoint), "n": len(paired), "asr": f"whisper-{a.whisper_size}",
        "scales": [a.noise_scale, a.length_scale, a.noise_w],
        "synth_wer_pct": round(sm, 2), "synth_ci": _bootstrap_ci(synth_wers),
        "gt_floor_pct": round(rm, 2), "gt_ci": _bootstrap_ci(real_wers),
        "excess_pct": round(sm - rm, 2), "ratio": round(ratio, 3),
        "flytts_ratio": a.flytts_ratio, "beats_flytts_ratio": bool(ratio <= a.flytts_ratio),
    }
    print("\n=== FAIR AUDIT ===")
    print(json.dumps(out, indent=2))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
