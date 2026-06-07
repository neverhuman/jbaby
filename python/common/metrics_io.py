"""Shared metrics IO + small math helpers for the jbaby training harness.

Single source of truth for the JSONL schemas written to ``runs/`` and read by
``python/plots/plot_all.py``:

- ``runs/train.jsonl`` : one line per training batch
    {t, global_step, epoch, batch, loss_gen, loss_disc, sec_per_batch,
     samples_per_s, lr, gpu_mem_used_mb, gpu_util_pct}
- ``runs/val.jsonl``   : one line per KPI validation
    {t, global_step, batch, scorecard:{...}}   # scorecard schema = kpi.scorecard
- ``runs/gpu.jsonl``   : one line per telemetry sample
    {t, global_step, gpu_index, total_mem_mb, mem_used_mb, util_pct, temp_c,
     power_w, procs:[{pid,name,mem_mb,is_ours}]}

Kept dependency-free (stdlib only) so it imports anywhere.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def iso_now() -> str:
    """UTC timestamp, e.g. '2026-06-07T20:36:46.123456+00:00'."""
    return datetime.now(timezone.utc).isoformat()


def percentile(values: Iterable[float], p: float) -> Optional[float]:
    """Linear-interpolation percentile (p in [0,100]); None if empty."""
    xs = sorted(float(v) for v in values if v is not None)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    frac = k - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac


def safe_float(x: Any) -> Optional[float]:
    """Coerce tensors / numbers to float; None on failure or non-finite."""
    if x is None:
        return None
    try:
        if hasattr(x, "item"):
            x = x.item()
        f = float(x)
        if f != f or f in (float("inf"), float("-inf")):
            return None
        return f
    except (TypeError, ValueError):
        return None


class JsonlWriter:
    """Thread-safe append-only JSONL writer with line buffering + flush."""

    def __init__(self, path: os.PathLike | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fh = open(self.path, "a", encoding="utf-8")

    def append(self, record: Dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, default=_json_default)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            try:
                self._fh.flush()
                self._fh.close()
            except Exception:
                pass


def _json_default(o: Any):
    if hasattr(o, "item"):
        try:
            return o.item()
        except Exception:
            pass
    if hasattr(o, "tolist"):
        try:
            return o.tolist()
        except Exception:
            pass
    return str(o)


def read_jsonl(path: os.PathLike | str) -> List[Dict[str, Any]]:
    """Read a JSONL file into a list of dicts (skips blank/corrupt lines)."""
    out: List[Dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        return out
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out
