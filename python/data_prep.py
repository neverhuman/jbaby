#!/usr/bin/env python3
"""Restructure LJSpeech into a Piper fine-tuning train set + a held-out KPI val set.

Stdlib-only (csv/json/random/os/pathlib/subprocess/hashlib/argparse/datetime) plus
the system `sox` (fallback `ffmpeg`) for audio resampling. It only reshuffles and
symlinks files and resamples the val references, so it runs under the plain system
python3 (3.12) with no special environment -- DO NOT add numpy/torch/librosa here.

Outputs (under --out-root, default /home/ubuntu/jbaby/data):
  piper_ljspeech_train/   metadata.csv (id|text, train only) + wavs/<id>.wav symlinks
                          -> fed to `piper_train.preprocess --dataset-format ljspeech
                             --single-speaker`
  val_holdout/            metadata.csv (id|text, val only), wavs/ symlinks (22.05 kHz),
                          wavs16k/<id>.wav resampled to 16 kHz mono (KPI ground truth)
  val_manifest.jsonl      one {"id","text","ref_wav_16k","ref_wav_orig"} per val item
  split_summary.json      seed/fracs/counts/sha256 fingerprints of the two id sets

The train/val split is a deterministic random.Random(seed) shuffle, then a disjoint
90/10 cut. Idempotent: symlinks are overwritten, already-resampled wavs are skipped.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare LJSpeech for Piper fine-tuning + a 16 kHz KPI val holdout.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--ljspeech-dir",
        type=Path,
        default=Path("/home/ubuntu/jbaby/data/LJSpeech-1.1"),
        help="LJSpeech root containing metadata.csv and wavs/.",
    )
    p.add_argument(
        "--out-root",
        type=Path,
        default=Path("/home/ubuntu/jbaby/data"),
        help="Where the train set, val holdout, manifest and summary are written.",
    )
    p.add_argument("--val-frac", type=float, default=0.1, help="Fraction held out for validation.")
    p.add_argument("--seed", type=int, default=1234, help="Seed for the deterministic shuffle.")
    p.add_argument(
        "--sample-rate", type=int, default=16000, help="Target rate for the val KPI references."
    )
    p.add_argument(
        "--limit-val",
        type=int,
        default=0,
        help="Cap the number of val wavs resampled (0 = all). For quick smoke runs.",
    )
    return p.parse_args()


def read_metadata(ljspeech_dir: Path) -> list[tuple[str, str]]:
    """Return [(id, text)] for rows whose wav exists. text = normalized else raw."""
    metadata_path = ljspeech_dir / "metadata.csv"
    wavs_dir = ljspeech_dir / "wavs"
    if not metadata_path.exists():
        raise SystemExit(f"Missing metadata: {metadata_path}")
    if not wavs_dir.is_dir():
        raise SystemExit(f"Missing wavs dir: {wavs_dir}")

    items: list[tuple[str, str]] = []
    n_missing_wav = 0
    n_skipped_empty = 0
    with open(metadata_path, "r", encoding="utf-8", newline="") as f:
        # LJSpeech: id|raw_text|normalized_text, pipe-delimited, no header.
        reader = csv.reader(f, delimiter="|")
        for row in reader:
            if not row or not row[0].strip():
                continue
            uid = row[0].strip()
            raw = row[1] if len(row) > 1 else ""
            normalized = row[2] if len(row) > 2 else ""
            text = normalized.strip() if normalized.strip() else raw.strip()
            if not text:
                n_skipped_empty += 1
                continue
            if not (wavs_dir / f"{uid}.wav").exists():
                n_missing_wav += 1
                continue
            items.append((uid, text))

    if n_missing_wav:
        print(f"  note: skipped {n_missing_wav} rows with no matching wav")
    if n_skipped_empty:
        print(f"  note: skipped {n_skipped_empty} rows with empty text")
    return items


def split(items: list[tuple[str, str]], seed: int, val_frac: float):
    """Deterministic shuffle, then disjoint train/val cut. Returns (train, val)."""
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    n_val = int(round(len(shuffled) * val_frac))
    val = shuffled[:n_val]
    train = shuffled[n_val:]
    return train, val


def sha256_ids(items: list[tuple[str, str]]) -> str:
    """Order-independent fingerprint of an id set (sorted ids, newline-joined)."""
    h = hashlib.sha256()
    h.update("\n".join(sorted(uid for uid, _ in items)).encode("utf-8"))
    return h.hexdigest()


def write_metadata(path: Path, items: list[tuple[str, str]]) -> None:
    """Write id|text rows (two fields, pipe-delimited) for piper_train.preprocess."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="|", lineterminator="\n")
        for uid, text in items:
            writer.writerow([uid, text])


def link_wavs(items: list[tuple[str, str]], src_wavs: Path, dst_wavs: Path) -> None:
    """Symlink <id>.wav -> absolute source wav. Overwrites stale links (idempotent)."""
    dst_wavs.mkdir(parents=True, exist_ok=True)
    for uid, _ in items:
        src = (src_wavs / f"{uid}.wav").resolve()
        link = dst_wavs / f"{uid}.wav"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(src)


def _resample(src: Path, dst: Path, rate: int) -> None:
    """Resample to `rate` Hz mono via sox; fall back to ffmpeg. Atomic via temp .wav.

    The temp file keeps a trailing .wav so sox/ffmpeg infer the WAV format from the
    extension (they reject a bare .tmp), then it is atomically renamed into place.
    """
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp.wav")
    sox = [
        "sox",
        str(src),
        "-r",
        str(rate),
        "-c",
        "1",
        str(tmp),
    ]
    try:
        subprocess.run(sox, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except (FileNotFoundError, subprocess.CalledProcessError):
        ffmpeg = [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-ar",
            str(rate),
            "-ac",
            "1",
            str(tmp),
        ]
        subprocess.run(ffmpeg, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.replace(tmp, dst)


def resample_val(
    val: list[tuple[str, str]], src_wavs: Path, dst_wavs16k: Path, rate: int, limit: int
) -> int:
    """Resample val wavs to `rate` Hz mono. Skips existing outputs. Returns count present."""
    dst_wavs16k.mkdir(parents=True, exist_ok=True)
    targets = val if limit <= 0 else val[:limit]
    total = len(targets)
    done = 0
    n_made = 0
    for uid, _ in targets:
        src = (src_wavs / f"{uid}.wav").resolve()
        dst = dst_wavs16k / f"{uid}.wav"
        if dst.exists() and dst.stat().st_size > 0:
            done += 1
            continue
        _resample(src, dst, rate)
        n_made += 1
        done += 1
        if done % 200 == 0 or done == total:
            print(f"  resampled {done}/{total} val wavs to {rate} Hz")
    print(f"  resample: {n_made} created, {total - n_made} already present (of {total})")
    # Number of val items that actually have a 16k reference on disk.
    return sum(1 for uid, _ in targets if (dst_wavs16k / f"{uid}.wav").exists())


def write_manifest(
    path: Path,
    val: list[tuple[str, str]],
    src_wavs: Path,
    dst_wavs16k: Path,
    limit: int,
) -> int:
    """Write one JSON object per val item with absolute reference paths. Returns count."""
    targets = val if limit <= 0 else val[:limit]
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for uid, text in targets:
            obj = {
                "id": uid,
                "text": text,
                "ref_wav_16k": str((dst_wavs16k / f"{uid}.wav").resolve()),
                "ref_wav_orig": str((src_wavs / f"{uid}.wav").resolve()),
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> None:
    args = parse_args()
    ljspeech_dir = args.ljspeech_dir.resolve()
    out_root = args.out_root.resolve()
    src_wavs = ljspeech_dir / "wavs"

    print(f"Reading metadata from {ljspeech_dir}/metadata.csv ...")
    items = read_metadata(ljspeech_dir)
    n_total = len(items)
    if n_total == 0:
        raise SystemExit("No usable rows found in metadata.csv")

    train, val = split(items, args.seed, args.val_frac)
    n_train, n_val = len(train), len(val)

    # Hard invariants: the two id sets partition the input exactly.
    train_ids = {uid for uid, _ in train}
    val_ids = {uid for uid, _ in val}
    assert train_ids.isdisjoint(val_ids), "train and val id sets overlap"
    assert n_train + n_val == n_total, "train + val count != total"
    print(f"Split: {n_total} total -> {n_train} train / {n_val} val (seed={args.seed}, "
          f"val_frac={args.val_frac})")

    # --- train set -------------------------------------------------------------
    train_dir = out_root / "piper_ljspeech_train"
    train_dir.mkdir(parents=True, exist_ok=True)
    write_metadata(train_dir / "metadata.csv", train)
    link_wavs(train, src_wavs, train_dir / "wavs")
    print(f"Wrote train set -> {train_dir} ({n_train} rows + symlinks)")

    # --- val holdout -----------------------------------------------------------
    val_dir = out_root / "val_holdout"
    val_dir.mkdir(parents=True, exist_ok=True)
    write_metadata(val_dir / "metadata.csv", val)
    link_wavs(val, src_wavs, val_dir / "wavs")
    print(f"Wrote val holdout -> {val_dir} ({n_val} rows + symlinks)")

    print(f"Resampling val references to {args.sample_rate} Hz mono "
          f"(limit-val={args.limit_val or 'all'}) ...")
    n_resampled = resample_val(
        val, src_wavs, val_dir / "wavs16k", args.sample_rate, args.limit_val
    )

    # --- manifest --------------------------------------------------------------
    manifest_path = out_root / "val_manifest.jsonl"
    n_manifest = write_manifest(
        manifest_path, val, src_wavs, val_dir / "wavs16k", args.limit_val
    )
    print(f"Wrote {manifest_path} ({n_manifest} items, {n_resampled} have 16k refs)")

    # --- summary ---------------------------------------------------------------
    summary = {
        "seed": args.seed,
        "val_frac": args.val_frac,
        "sample_rate": args.sample_rate,
        "n_total": n_total,
        "n_train": n_train,
        "n_val": n_val,
        "train_ids_sha256": sha256_ids(train),
        "val_ids_sha256": sha256_ids(val),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    summary_path = out_root / "split_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(f"Wrote {summary_path}:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
