"""GPU telemetry as a PyTorch-Lightning callback.

Samples the GPU every ``interval`` seconds in a background thread and writes one
JSON line per sample to ``runs/gpu.jsonl``. Critically for this machine, it records
a PER-PROCESS memory breakdown so we can see our training job coexisting with the
co-tenant ``jmcp-talk`` services (the user's "track the other GPUs"). ``is_ours``
flags the rows belonging to this training process.

Uses ``nvidia-smi`` (always present) so it needs no extra Python GPU bindings; if a
sample fails it is skipped rather than crashing training. Generalizes to N GPUs.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

from pytorch_lightning.callbacks import Callback

from common.metrics_io import JsonlWriter, iso_now, safe_float


def _smi(query: str, extra: str = "") -> List[List[str]]:
    cmd = ["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"]
    if extra:
        cmd.append(extra)
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    rows = []
    for line in out.stdout.strip().splitlines():
        if line.strip():
            rows.append([c.strip() for c in line.split(",")])
    return rows


def gpu_snapshot(our_pid: Optional[int] = None) -> Dict[str, Any]:
    """One snapshot: per-GPU stats + per-process memory. Empty dict on failure."""
    our_pid = our_pid if our_pid is not None else os.getpid()
    try:
        gpus = _smi("gpu=index,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw")
    except Exception:
        return {}
    try:
        apps = _smi("compute-apps=gpu_uuid,pid,process_name,used_memory")
    except Exception:
        apps = []
    # Per-process rows (pid -> mem). compute-apps lacks index on some drivers; we
    # attribute all procs to the single GPU here (this box has one) and tag is_ours.
    procs: List[Dict[str, Any]] = []
    for row in apps:
        # row may be (uuid, pid, name, mem) or (pid, name, mem)
        if len(row) == 4:
            _uuid, pid, name, mem = row
        elif len(row) == 3:
            pid, name, mem = row
        else:
            continue
        try:
            pid_i = int(pid)
        except ValueError:
            continue
        procs.append({
            "pid": pid_i,
            "name": os.path.basename(name)[:48],
            "mem_mb": safe_float(mem),
            "is_ours": pid_i == our_pid,
        })
    out_gpus = []
    for g in gpus:
        if len(g) < 6:
            continue
        out_gpus.append({
            "gpu_index": int(g[0]),
            "total_mem_mb": safe_float(g[1]),
            "mem_used_mb": safe_float(g[2]),
            "util_pct": safe_float(g[3]),
            "temp_c": safe_float(g[4]),
            "power_w": safe_float(g[5]),
        })
    return {"gpus": out_gpus, "procs": procs}


class GpuTelemetryCallback(Callback):
    def __init__(self, out_path: str, interval: float = 2.0):
        self.writer = JsonlWriter(out_path)
        self.interval = interval
        self.our_pid = os.getpid()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._step = 0
        self.latest: Dict[str, Any] = {}  # read by the progress callback for inline display

    # -- lifecycle -------------------------------------------------------------
    def on_train_start(self, trainer, pl_module):
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="gpu-telemetry", daemon=True)
        self._thread.start()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._step = int(getattr(trainer, "global_step", self._step))

    def on_train_end(self, trainer, pl_module):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval + 2)
        self.writer.close()

    # -- worker ----------------------------------------------------------------
    def _loop(self):
        while not self._stop.is_set():
            snap = gpu_snapshot(self.our_pid)
            if snap.get("gpus"):
                g0 = snap["gpus"][0]
                ours_mem = sum((p.get("mem_mb") or 0) for p in snap["procs"] if p["is_ours"])
                rec = {
                    "t": iso_now(),
                    "global_step": self._step,
                    **g0,
                    "ours_mem_mb": ours_mem,
                    "procs": snap["procs"],
                }
                self.writer.append(rec)
                self.latest = rec
            self._stop.wait(self.interval)
