#!/usr/bin/env python3
"""Render training / validation / GPU plots from the jbaby run logs.

Reads three JSONL logs from ``--runs-dir`` (each optional - missing or empty
files are skipped with a notice) and writes PNGs to ``--out-dir``:

* ``train.jsonl`` -> ``loss_curves.png`` (gen/disc/mel/kl vs step) and
  ``throughput.png`` (samples/s and sec/batch vs step).
* ``val.jsonl``   -> ``kpi_trends.png`` (WER/CER/speaker-cosine/MOS vs step) and
  ``latency.png`` (RTF p50/p95 and TTFA p50/p95 vs step).
* ``gpu.jsonl``   -> ``gpu_timeline.png`` (memory/util/power over time plus a
  stacked per-process memory area).

Uses the non-interactive ``Agg`` backend so it runs headless.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime
from typing import Any, Callable, Optional

import matplotlib

matplotlib.use("Agg")  # headless backend; must precede pyplot import.
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger("plot_all")


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def read_jsonl(path: str) -> list[dict[str, Any]]:
    """Return parsed records from a JSONL file, or ``[]`` if absent/empty.

    Blank lines and malformed lines are skipped (with a debug log) so a partial
    or still-being-written log never aborts plotting.
    """
    if not path or not os.path.isfile(path):
        logger.info("Skipping missing file: %s", path)
        return []
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logger.debug("Skipping bad line in %s: %s", path, exc)
    if not rows:
        logger.info("No usable records in: %s", path)
    return rows


def _series(
    rows: list[dict[str, Any]],
    x_key: str,
    y_key: str,
    y_getter: Optional[Callable[[dict[str, Any]], Any]] = None,
) -> tuple[list[float], list[float]]:
    """Extract aligned (x, y) pairs where both values are present and finite.

    ``y_getter`` allows pulling a nested value (e.g. from a scorecard); when not
    given, ``y_key`` is read directly from each row.
    """
    xs: list[float] = []
    ys: list[float] = []
    for r in rows:
        x = r.get(x_key)
        y = y_getter(r) if y_getter is not None else r.get(y_key)
        if x is None or y is None:
            continue
        try:
            xf = float(x)
            yf = float(y)
        except (TypeError, ValueError):
            continue
        if xf != xf or yf != yf:  # NaN guard
            continue
        xs.append(xf)
        ys.append(yf)
    return xs, ys


def _sc_getter(*path: str) -> Callable[[dict[str, Any]], Any]:
    """Build a getter that walks ``row['scorecard'][path...]`` safely."""

    def getter(row: dict[str, Any]) -> Any:
        node: Any = row.get("scorecard", {})
        for key in path:
            if not isinstance(node, dict):
                return None
            node = node.get(key)
        return node

    return getter


def _parse_time(value: Any) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp into a naive ``datetime`` (or ``None``)."""
    if not value:
        return None
    try:
        s = str(value).replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        # Drop tz for uniform plotting on a single axis.
        return dt.replace(tzinfo=None)
    except (ValueError, TypeError):
        return None


def _save(fig: "plt.Figure", out_dir: str, name: str) -> None:
    """Write ``fig`` to ``out_dir/name`` and close it."""
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s", path)


# --------------------------------------------------------------------------- #
# Individual plots
# --------------------------------------------------------------------------- #
def plot_loss_curves(train_rows: list[dict[str, Any]], out_dir: str) -> bool:
    """Plot generator / discriminator / mel / KL losses versus global step."""
    if not train_rows:
        return False
    specs = [
        ("loss_gen", "Generator"),
        ("loss_disc", "Discriminator"),
        ("loss_mel", "Mel"),
        ("loss_kl", "KL"),
    ]
    fig, ax = plt.subplots(figsize=(10, 6))
    plotted = False
    for key, label in specs:
        xs, ys = _series(train_rows, "global_step", key)
        if xs:
            ax.plot(xs, ys, label=label, linewidth=1.5)
            plotted = True
    if not plotted:
        plt.close(fig)
        logger.info("No loss data found; skipping loss_curves.png")
        return False
    ax.set_title("Training Losses")
    ax.set_xlabel("Global step")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _save(fig, out_dir, "loss_curves.png")
    return True


def plot_throughput(train_rows: list[dict[str, Any]], out_dir: str) -> bool:
    """Plot samples/s and sec/batch versus global step on twin y-axes."""
    if not train_rows:
        return False
    sx, sy = _series(train_rows, "global_step", "samples_per_s")
    bx, by = _series(train_rows, "global_step", "sec_per_batch")
    if not sx and not bx:
        logger.info("No throughput data found; skipping throughput.png")
        return False

    fig, ax1 = plt.subplots(figsize=(10, 6))
    color1 = "tab:blue"
    handles = []
    if sx:
        (h1,) = ax1.plot(sx, sy, color=color1, label="samples/s", linewidth=1.5)
        handles.append(h1)
    ax1.set_xlabel("Global step")
    ax1.set_ylabel("Samples / s", color=color1)
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.grid(True, alpha=0.3)

    if bx:
        ax2 = ax1.twinx()
        color2 = "tab:red"
        (h2,) = ax2.plot(
            bx, by, color=color2, label="sec/batch", linewidth=1.5
        )
        ax2.set_ylabel("Seconds / batch", color=color2)
        ax2.tick_params(axis="y", labelcolor=color2)
        handles.append(h2)

    ax1.set_title("Training Throughput")
    if handles:
        ax1.legend(handles=handles, loc="best")
    _save(fig, out_dir, "throughput.png")
    return True


def plot_kpi_trends(val_rows: list[dict[str, Any]], out_dir: str) -> bool:
    """Plot WER, CER, speaker-sim cosine and predicted MOS versus global step."""
    if not val_rows:
        return False
    series = [
        ("WER", _sc_getter("fidelity", "wer")),
        ("CER", _sc_getter("fidelity", "cer")),
        ("Speaker cosine", _sc_getter("speaker_sim", "cosine_mean")),
        ("MOS (pred)", _sc_getter("naturalness", "mos_pred_mean")),
    ]
    fig, ax_err = plt.subplots(figsize=(10, 6))
    ax_other = ax_err.twinx()

    handles = []
    any_data = False
    for label, getter in series:
        xs, ys = _series(val_rows, "global_step", "", y_getter=getter)
        if not xs:
            continue
        any_data = True
        if label in ("WER", "CER"):
            (h,) = ax_err.plot(xs, ys, marker="o", label=label, linewidth=1.5)
        else:
            (h,) = ax_other.plot(
                xs, ys, marker="s", linestyle="--", label=label, linewidth=1.5
            )
        handles.append(h)

    if not any_data:
        plt.close(fig)
        logger.info("No KPI data found; skipping kpi_trends.png")
        return False

    ax_err.set_title("KPI Trends")
    ax_err.set_xlabel("Global step")
    ax_err.set_ylabel("Error rate (WER / CER)")
    ax_other.set_ylabel("Speaker cosine / MOS")
    ax_err.grid(True, alpha=0.3)
    ax_err.legend(handles=handles, loc="best")
    _save(fig, out_dir, "kpi_trends.png")
    return True


def plot_latency(val_rows: list[dict[str, Any]], out_dir: str) -> bool:
    """Plot RTF (p50/p95) and TTFA (p50/p95) versus global step."""
    if not val_rows:
        return False
    rtf_p50 = _series(val_rows, "global_step", "", _sc_getter("throughput", "rtf_p50"))
    rtf_p95 = _series(val_rows, "global_step", "", _sc_getter("throughput", "rtf_p95"))
    ttfa_p50 = _series(
        val_rows, "global_step", "", _sc_getter("start_speed", "ttfa_ms_p50")
    )
    ttfa_p95 = _series(
        val_rows, "global_step", "", _sc_getter("start_speed", "ttfa_ms_p95")
    )

    has_rtf = bool(rtf_p50[0] or rtf_p95[0])
    has_ttfa = bool(ttfa_p50[0] or ttfa_p95[0])
    if not has_rtf and not has_ttfa:
        logger.info("No latency data found; skipping latency.png")
        return False

    fig, ax_rtf = plt.subplots(figsize=(10, 6))
    handles = []
    if has_rtf:
        if rtf_p50[0]:
            (h,) = ax_rtf.plot(
                *rtf_p50, marker="o", color="tab:blue", label="RTF p50", linewidth=1.5
            )
            handles.append(h)
        if rtf_p95[0]:
            (h,) = ax_rtf.plot(
                *rtf_p95,
                marker="o",
                linestyle="--",
                color="tab:cyan",
                label="RTF p95",
                linewidth=1.5,
            )
            handles.append(h)
        # Real-time reference line (RTF == 1).
        ax_rtf.axhline(1.0, color="gray", linestyle=":", linewidth=1, alpha=0.7)
    ax_rtf.set_xlabel("Global step")
    ax_rtf.set_ylabel("Real-time factor (RTF)", color="tab:blue")
    ax_rtf.tick_params(axis="y", labelcolor="tab:blue")
    ax_rtf.grid(True, alpha=0.3)

    if has_ttfa:
        ax_ttfa = ax_rtf.twinx()
        if ttfa_p50[0]:
            (h,) = ax_ttfa.plot(
                *ttfa_p50,
                marker="s",
                color="tab:red",
                label="TTFA p50 (ms)",
                linewidth=1.5,
            )
            handles.append(h)
        if ttfa_p95[0]:
            (h,) = ax_ttfa.plot(
                *ttfa_p95,
                marker="s",
                linestyle="--",
                color="tab:orange",
                label="TTFA p95 (ms)",
                linewidth=1.5,
            )
            handles.append(h)
        ax_ttfa.set_ylabel("Time to first audio (ms)", color="tab:red")
        ax_ttfa.tick_params(axis="y", labelcolor="tab:red")

    ax_rtf.set_title("Latency: RTF & TTFA")
    if handles:
        ax_rtf.legend(handles=handles, loc="best")
    _save(fig, out_dir, "latency.png")
    return True


def plot_gpu_timeline(gpu_rows: list[dict[str, Any]], out_dir: str) -> bool:
    """Plot GPU memory/util/power over time plus stacked per-process memory."""
    if not gpu_rows:
        return False

    # Build a time axis; fall back to record index when timestamps are absent.
    times: list[Any] = []
    use_index = False
    for i, r in enumerate(gpu_rows):
        dt = _parse_time(r.get("t"))
        if dt is None:
            use_index = True
            break
        times.append(dt)
    if use_index or len(times) != len(gpu_rows):
        times = list(range(len(gpu_rows)))

    def col(key: str) -> tuple[list[Any], list[float]]:
        xs: list[Any] = []
        ys: list[float] = []
        for t, r in zip(times, gpu_rows):
            v = r.get(key)
            if v is None:
                continue
            try:
                ys.append(float(v))
                xs.append(t)
            except (TypeError, ValueError):
                continue
        return xs, ys

    mem_x, mem_y = col("mem_used_mb")
    util_x, util_y = col("util_pct")
    pow_x, pow_y = col("power_w")

    # Collect per-process memory keyed by process name, aligned to record index.
    # Names that are "ours" are suffixed so they stand out in the legend.
    def _proc_name(p: dict[str, Any]) -> str:
        name = str(p.get("name", "proc"))
        return f"{name} (ours)" if p.get("is_ours") else name

    # First pass: discover the full set of process names (stable order).
    proc_names: list[str] = []
    seen: set[str] = set()
    for r in gpu_rows:
        for p in r.get("procs") or []:
            name = _proc_name(p)
            if name not in seen:
                seen.add(name)
                proc_names.append(name)

    # Second pass: fill a per-name memory series aligned to the record index.
    proc_series: dict[str, list[float]] = {n: [0.0] * len(gpu_rows) for n in proc_names}
    for idx, r in enumerate(gpu_rows):
        for p in r.get("procs") or []:
            name = _proc_name(p)
            try:
                proc_series[name][idx] += float(p.get("mem_mb", 0.0))
            except (TypeError, ValueError):
                continue

    has_any = bool(mem_y or util_y or pow_y or proc_names)
    if not has_any:
        logger.info("No GPU data found; skipping gpu_timeline.png")
        return False

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(11, 9), sharex=False
    )

    # --- Top: memory + util + power ---
    handles = []
    if mem_y:
        (h,) = ax_top.plot(
            mem_x, mem_y, color="tab:blue", label="Mem used (MB)", linewidth=1.5
        )
        handles.append(h)
    ax_top.set_ylabel("Memory used (MB)", color="tab:blue")
    ax_top.tick_params(axis="y", labelcolor="tab:blue")
    ax_top.grid(True, alpha=0.3)

    if util_y or pow_y:
        ax_top_r = ax_top.twinx()
        if util_y:
            (h,) = ax_top_r.plot(
                util_x, util_y, color="tab:green", label="Util (%)", linewidth=1.2
            )
            handles.append(h)
        if pow_y:
            (h,) = ax_top_r.plot(
                pow_x,
                pow_y,
                color="tab:red",
                linestyle="--",
                label="Power (W)",
                linewidth=1.2,
            )
            handles.append(h)
        ax_top_r.set_ylabel("Util (%) / Power (W)")
    ax_top.set_title("GPU Timeline: memory, utilization, power")
    ax_top.set_xlabel("Time" if not use_index else "Record index")
    if handles:
        ax_top.legend(handles=handles, loc="best")

    # --- Bottom: stacked per-process memory ---
    if proc_names:
        x_idx = list(range(len(gpu_rows)))
        stacks = [proc_series[name] for name in proc_names]
        ax_bot.stackplot(x_idx, *stacks, labels=proc_names, alpha=0.8)
        ax_bot.set_title("Per-process GPU memory (stacked)")
        ax_bot.set_xlabel("Record index")
        ax_bot.set_ylabel("Memory (MB)")
        ax_bot.legend(loc="upper left", fontsize=8)
        ax_bot.grid(True, alpha=0.3)
    else:
        ax_bot.text(
            0.5,
            0.5,
            "No per-process memory data",
            ha="center",
            va="center",
            transform=ax_bot.transAxes,
        )
        ax_bot.set_axis_off()

    fig.tight_layout()
    _save(fig, out_dir, "gpu_timeline.png")
    return True


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main(argv: Optional[list[str]] = None) -> int:
    """Read run logs and render all plots; missing logs are skipped gracefully."""
    parser = argparse.ArgumentParser(
        description="Render training/validation/GPU plots from jbaby run logs."
    )
    parser.add_argument(
        "--runs-dir",
        default="/home/ubuntu/jbaby/runs",
        help="Directory containing train.jsonl, val.jsonl, gpu.jsonl",
    )
    parser.add_argument(
        "--out-dir",
        default="/home/ubuntu/jbaby/runs/plots",
        help="Directory to write PNG plots into",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Verbose logging"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    # Always surface the high-level "wrote/skip" notices.
    logger.setLevel(logging.INFO)

    os.makedirs(args.out_dir, exist_ok=True)

    train_rows = read_jsonl(os.path.join(args.runs_dir, "train.jsonl"))
    val_rows = read_jsonl(os.path.join(args.runs_dir, "val.jsonl"))
    gpu_rows = read_jsonl(os.path.join(args.runs_dir, "gpu.jsonl"))

    written = 0
    written += int(plot_loss_curves(train_rows, args.out_dir))
    written += int(plot_throughput(train_rows, args.out_dir))
    written += int(plot_kpi_trends(val_rows, args.out_dir))
    written += int(plot_latency(val_rows, args.out_dir))
    written += int(plot_gpu_timeline(gpu_rows, args.out_dir))

    logger.info("Done: wrote %d plot(s) to %s", written, args.out_dir)
    print(f"Wrote {written} plot(s) to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
