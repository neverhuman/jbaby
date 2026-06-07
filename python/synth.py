"""Synthesis helpers shared by the KPI-validation callback and the inference bench.

We synthesize from preprocessed phoneme ids (not raw text) so we reuse piper_train's
exact espeak phonemization that produced the dataset — no separate phonemizer needed.
The ground-truth reference audio is the cached normalized tensor (``audio_norm_path``)
that preprocess wrote at the model's sample rate (16 kHz here).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch


def load_val_items(dataset_jsonl: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Read preprocessed val utterances: phoneme_ids + text + ref audio path."""
    items: List[Dict[str, Any]] = []
    with open(dataset_jsonl, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if not d.get("phoneme_ids"):
                continue
            items.append({
                "phoneme_ids": d["phoneme_ids"],
                "text": d.get("text", "") or "",
                "audio_norm_path": d.get("audio_norm_path"),
            })
            if limit and len(items) >= limit:
                break
    return items


def load_ref_wav(audio_norm_path: Optional[str]) -> Optional[np.ndarray]:
    """Load the cached normalized ground-truth waveform (float32, model sample rate)."""
    if not audio_norm_path or not Path(audio_norm_path).exists():
        return None
    try:
        t = torch.load(audio_norm_path, map_location="cpu")
        return t.squeeze().float().numpy().astype(np.float32)
    except Exception:
        return None


@torch.no_grad()
def synth_one(
    model,
    phoneme_ids: List[int],
    device: torch.device,
    noise_scale: float = 0.667,
    length_scale: float = 1.0,
    noise_w: float = 0.8,
    sid: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Synthesize one utterance; return wav (float32 mono) + timing.

    For Piper (non-streaming) the full synth latency is the time-to-first-audio, so
    we report ``synth_time_s`` as both the latency and ``first_audio_s``.
    """
    text = torch.LongTensor(phoneme_ids).unsqueeze(0).to(device)
    text_lengths = torch.LongTensor([len(phoneme_ids)]).to(device)
    scales = [noise_scale, length_scale, noise_w]
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    audio = model(text, text_lengths, scales, sid=sid)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    wav = audio.squeeze().detach().float().cpu().numpy().astype(np.float32)
    return {"wav": wav, "synth_time_s": float(dt), "first_audio_s": float(dt)}
