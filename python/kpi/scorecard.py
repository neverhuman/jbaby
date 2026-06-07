"""Scorecard orchestrator: turns synthesized utterances into a TTS KPI dict.

The :class:`Scorer` loads the (lazy) ASR / speaker / MOS models once and reuses
them across calls. :meth:`Scorer.score` consumes a list of per-utterance items
and returns a single nested scorecard dict with a fixed schema (see the project
spec / the module-level ``EMPTY_SCORECARD`` for the exact keys).

A command-line entry point (``python -m kpi.scorecard ...``) loads synthesized
wavs from a directory and references from a JSONL manifest, scores them, and
appends one JSON line ``{"t":iso,"global_step":-1,"scorecard":{...}}`` to an
output file.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np

from . import asr_wer, mos, prosody, reliability, speaker_sim, speed

logger = logging.getLogger(__name__)


def _empty_scorecard(n: int = 0) -> dict[str, Any]:
    """Return a fully-populated scorecard skeleton (used for ``n == 0``)."""
    return {
        "n": int(n),
        "start_speed": {"ttfa_ms_p50": None, "ttfa_ms_p95": None},
        "throughput": {
            "rtf_p50": None,
            "rtf_p95": None,
            "rtf_mean": None,
            "faster_than_realtime_frac": 0.0,
        },
        "fidelity": {"wer": None, "cer": None},
        "naturalness": {
            "mos_pred_mean": None,
            "mos_pred_std": None,
            "method": "none",
        },
        "prosody": {
            "f0_mean_hz": None,
            "f0_std_hz": None,
            "f0_range_hz": None,
            "voiced_frac": None,
            "pause_frac": None,
            "f0_mean_delta_vs_ref": None,
            "voiced_frac_delta_vs_ref": None,
        },
        "speaker_sim": {
            "cosine_mean": None,
            "cosine_std": None,
            "n_compared": 0,
        },
        "reliability": {
            "failures": 0,
            "per_1000": 0.0,
            "breakdown": {name: 0 for name in reliability.FLAG_NAMES},
        },
        "runtime": {},
    }


def _nan_to_none(x: Optional[float]) -> Optional[float]:
    """Map ``None``/NaN/Inf to ``None`` and otherwise return a plain float."""
    if x is None:
        return None
    fx = float(x)
    return fx if np.isfinite(fx) else None


def _mean_or_none(values: list[Optional[float]]) -> Optional[float]:
    """Mean over the finite, non-``None`` entries of ``values`` (else ``None``)."""
    arr = np.asarray(
        [float(v) for v in values if v is not None], dtype=np.float64
    )
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else None


class Scorer:
    """Compute a TTS KPI scorecard from synthesized utterances.

    Models (ASR, speaker encoder, MOS predictor) are constructed lazily and
    reused across :meth:`score` calls. Construction never raises on missing
    optional dependencies; each sub-model degrades to ``null`` metrics instead.

    Parameters
    ----------
    device:
        Torch device for speaker/MOS models (ASR always runs CPU+int8).
    whisper_size:
        ``faster-whisper`` model size for ASR (default ``"base"``).
    enable_speaker:
        If ``False``, skip speaker-similarity entirely.
    enable_mos:
        If ``False``, skip predicted MOS entirely.
    """

    def __init__(
        self,
        device: str = "cpu",
        whisper_size: str = "base",
        enable_speaker: bool = True,
        enable_mos: bool = True,
    ) -> None:
        self.device = device
        self.whisper_size = whisper_size
        self.enable_speaker = enable_speaker
        self.enable_mos = enable_mos

        # Lazy singletons.
        self._asr = asr_wer.ASR(model_size=whisper_size, device="cpu")
        self._speaker = speaker_sim.SpeakerSim(device=device) if enable_speaker else None
        self._mos = mos.MOSPredictor(device=device) if enable_mos else None

    # ------------------------------------------------------------------ #
    def score(self, items: list[dict]) -> dict:
        """Score a batch of synthesized utterances into a scorecard dict.

        Parameters
        ----------
        items:
            List of per-utterance dicts. Each item should provide:

            ``text`` : str
                Reference text that was synthesized.
            ``synth_wav`` : np.ndarray
                Float32 mono synthesized audio in ``[-1, 1]``.
            ``synth_sr`` : int
                Sample rate of ``synth_wav``.
            ``synth_time_s`` : float
                Wall-clock seconds spent synthesizing the utterance.
            ``first_audio_s`` : float | None
                Seconds until the first audio sample (streaming TTFA), or
                ``None`` for non-streaming synthesis.
            ``ref_wav`` : np.ndarray | None
                Optional reference waveform (for speaker-sim and prosody deltas).
            ``ref_sr`` : int | None
                Sample rate of ``ref_wav``.

        Returns
        -------
        dict
            The nested scorecard. ``runtime`` is left as ``{}`` for the caller
            to populate.
        """
        n = len(items)
        if n == 0:
            return _empty_scorecard(0)

        # Per-utterance accumulators.
        first_audio: list[Optional[float]] = []
        synth_times: list[float] = []
        durations: list[float] = []

        wers: list[float] = []
        cers: list[float] = []

        f0_means: list[Optional[float]] = []
        f0_stds: list[Optional[float]] = []
        f0_ranges: list[Optional[float]] = []
        voiced_fracs: list[Optional[float]] = []
        pause_fracs: list[Optional[float]] = []
        f0_mean_deltas: list[Optional[float]] = []
        voiced_frac_deltas: list[Optional[float]] = []

        cosines: list[Optional[float]] = []
        mos_scores: list[Optional[float]] = []
        rel_flags: list[dict[str, bool]] = []

        for item in items:
            text = str(item.get("text") or "")
            wav = np.asarray(item.get("synth_wav"), dtype=np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=tuple(range(1, wav.ndim)))
            sr = int(item.get("synth_sr") or 0)
            synth_time = float(item.get("synth_time_s") or 0.0)
            fa = item.get("first_audio_s", None)
            ref_wav = item.get("ref_wav", None)
            ref_sr = item.get("ref_sr", None)
            if ref_wav is not None:
                ref_wav = np.asarray(ref_wav, dtype=np.float32)

            duration = (wav.size / sr) if sr > 0 else 0.0

            # --- Speed bookkeeping ---
            first_audio.append(fa)
            synth_times.append(synth_time)
            durations.append(duration)

            # Audio sane enough to run heavy metrics on?
            audio_ok = (
                wav.size > 0
                and sr > 0
                and bool(np.all(np.isfinite(wav)))
                and duration >= reliability.MIN_DURATION_S
            )

            # --- ASR / fidelity ---
            hyp = ""
            wer: Optional[float] = None
            cer: Optional[float] = None
            if audio_ok and self._asr.available:
                hyp = self._asr.transcribe(wav, sr)
                wer, cer = asr_wer.wer_cer(text, hyp)
                if wer is not None and np.isfinite(wer):
                    wers.append(float(wer))
                if cer is not None and np.isfinite(cer):
                    cers.append(float(cer))

            # --- Prosody ---
            if audio_ok:
                pm = prosody.prosody_metrics(wav, sr, ref_wav, ref_sr)
                f0_means.append(pm["f0_mean_hz"])
                f0_stds.append(pm["f0_std_hz"])
                f0_ranges.append(pm["f0_range_hz"])
                voiced_fracs.append(pm["voiced_frac"])
                pause_fracs.append(pm["pause_frac"])
                f0_mean_deltas.append(pm["f0_mean_delta_vs_ref"])
                voiced_frac_deltas.append(pm["voiced_frac_delta_vs_ref"])

            # --- Speaker similarity ---
            if (
                self._speaker is not None
                and audio_ok
                and ref_wav is not None
                and ref_sr is not None
                and ref_wav.size > 0
            ):
                cos = self._speaker.cosine(wav, sr, ref_wav, int(ref_sr))
                cosines.append(cos)

            # --- MOS ---
            if self._mos is not None and audio_ok:
                mos_scores.append(self._mos.predict(wav, sr))

            # --- Reliability ---
            rel_flags.append(
                reliability.check_utterance(
                    wav, sr, text, wer=wer, hyp_text=hyp if self._asr.available else None
                )
            )

        # ------- Aggregate each section -------
        ttfa = speed.ttfa_percentiles(first_audio)
        rtfs = speed.rtf_values(synth_times, durations)
        throughput = speed.rtf_stats(rtfs)

        fidelity = {
            "wer": _nan_to_none(_mean_or_none(wers)),
            "cer": _nan_to_none(_mean_or_none(cers)),
        }

        prosody_section = {
            "f0_mean_hz": _nan_to_none(_mean_or_none(f0_means)),
            "f0_std_hz": _nan_to_none(_mean_or_none(f0_stds)),
            "f0_range_hz": _nan_to_none(_mean_or_none(f0_ranges)),
            "voiced_frac": _nan_to_none(_mean_or_none(voiced_fracs)),
            "pause_frac": _nan_to_none(_mean_or_none(pause_fracs)),
            "f0_mean_delta_vs_ref": _nan_to_none(_mean_or_none(f0_mean_deltas)),
            "voiced_frac_delta_vs_ref": _nan_to_none(
                _mean_or_none(voiced_frac_deltas)
            ),
        }

        speaker_section = (
            speaker_sim.aggregate(cosines)
            if self._speaker is not None
            else {"cosine_mean": None, "cosine_std": None, "n_compared": 0}
        )

        mos_method = (
            self._mos.method if (self._mos is not None and self._mos.available) else "none"
        )
        naturalness = (
            mos.aggregate(mos_scores, mos_method)
            if self._mos is not None
            else {"mos_pred_mean": None, "mos_pred_std": None, "method": "none"}
        )

        rel_section = reliability.summarize(rel_flags, n_total=n)

        return {
            "n": int(n),
            "start_speed": {
                "ttfa_ms_p50": _nan_to_none(ttfa["ttfa_ms_p50"]),
                "ttfa_ms_p95": _nan_to_none(ttfa["ttfa_ms_p95"]),
            },
            "throughput": {
                "rtf_p50": _nan_to_none(throughput["rtf_p50"]),
                "rtf_p95": _nan_to_none(throughput["rtf_p95"]),
                "rtf_mean": _nan_to_none(throughput["rtf_mean"]),
                "faster_than_realtime_frac": float(
                    throughput["faster_than_realtime_frac"]
                ),
            },
            "fidelity": fidelity,
            "naturalness": naturalness,
            "prosody": prosody_section,
            "speaker_sim": speaker_section,
            "reliability": rel_section,
            "runtime": {},
        }


# ----------------------------------------------------------------------------- #
# CLI
# ----------------------------------------------------------------------------- #
def _read_wav(path: str) -> tuple[Optional[np.ndarray], Optional[int]]:
    """Read a wav with soundfile, returning float32 mono and its sample rate.

    Returns ``(None, None)`` if the file is missing or unreadable.
    """
    if not path or not os.path.isfile(path):
        return None, None
    try:
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=False)
        data = np.asarray(data, dtype=np.float32)
        if data.ndim > 1:
            data = data.mean(axis=1)
        return data, int(sr)
    except Exception as exc:  # pragma: no cover - IO/codec failure
        logger.warning("Failed to read wav %s: %s", path, exc)
        return None, None


def _iter_manifest(path: str):
    """Yield parsed JSON objects from a JSONL manifest, skipping blank lines."""
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping bad manifest line: %s", exc)


def _build_items(synth_dir: str, manifest_path: str) -> list[dict]:
    """Build scorer items from a synth directory and a manifest.

    Manifest fields used per record: ``id`` (also accepts ``utt_id``/``name``),
    ``text``, and ``ref_wav_16k`` (also accepts ``ref_wav``). The synthesized
    wav is read from ``<synth_dir>/<id>.wav``. Records whose synth wav is missing
    are skipped with a warning.
    """
    items: list[dict] = []
    for rec in _iter_manifest(manifest_path):
        uid = rec.get("id") or rec.get("utt_id") or rec.get("name")
        if uid is None:
            logger.warning("Manifest record missing id; skipping: %r", rec)
            continue
        text = rec.get("text", "") or ""

        synth_path = os.path.join(synth_dir, f"{uid}.wav")
        synth_wav, synth_sr = _read_wav(synth_path)
        if synth_wav is None:
            logger.warning("Missing synth wav for id=%s (%s); skipping", uid, synth_path)
            continue

        ref_path = rec.get("ref_wav_16k") or rec.get("ref_wav") or ""
        ref_wav, ref_sr = _read_wav(ref_path)

        items.append(
            {
                "text": text,
                "synth_wav": synth_wav,
                "synth_sr": synth_sr,
                # Timings are unknown in the offline CLI path.
                "synth_time_s": float(rec.get("synth_time_s") or 0.0),
                "first_audio_s": rec.get("first_audio_s", None),
                "ref_wav": ref_wav,
                "ref_sr": ref_sr,
            }
        )
    return items


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point: score synth wavs against a manifest and append a result.

    Appends one line ``{"t":iso,"global_step":-1,"scorecard":{...}}`` to ``--out``.
    """
    parser = argparse.ArgumentParser(
        description="Score synthesized TTS audio into a KPI scorecard."
    )
    parser.add_argument(
        "--synth-dir",
        required=True,
        help="Directory of synthesized wavs named <id>.wav",
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="JSONL manifest with fields id, text, ref_wav_16k",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output JSONL file to append the scorecard line to",
    )
    parser.add_argument(
        "--whisper-size", default="base", help="faster-whisper model size"
    )
    parser.add_argument(
        "--device", default="cpu", help="Torch device for speaker/MOS models"
    )
    parser.add_argument(
        "--no-speaker",
        action="store_true",
        help="Disable speaker-similarity scoring",
    )
    parser.add_argument(
        "--no-mos", action="store_true", help="Disable predicted MOS scoring"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Verbose logging"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    items = _build_items(args.synth_dir, args.manifest)
    logger.info("Built %d items from manifest", len(items))

    scorer = Scorer(
        device=args.device,
        whisper_size=args.whisper_size,
        enable_speaker=not args.no_speaker,
        enable_mos=not args.no_mos,
    )
    scorecard = scorer.score(items)

    record = {
        "t": datetime.now(timezone.utc).isoformat(),
        "global_step": -1,
        "scorecard": scorecard,
    }

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")

    # Echo a short human-readable summary to stdout.
    print(
        json.dumps(
            {
                "n": scorecard["n"],
                "wer": scorecard["fidelity"]["wer"],
                "cer": scorecard["fidelity"]["cer"],
                "rtf_p50": scorecard["throughput"]["rtf_p50"],
                "cosine_mean": scorecard["speaker_sim"]["cosine_mean"],
                "mos": scorecard["naturalness"]["mos_pred_mean"],
                "failures_per_1000": scorecard["reliability"]["per_1000"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
