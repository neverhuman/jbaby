# Changelog

All notable changes to **jbaby** are recorded here (Keep-a-Changelog style). Exact KPI numbers and
methodology live in [`docs/RESULTS.md`](docs/RESULTS.md); this file is the high-level record. Until
1.0 the git history + `docs/RESULTS.md` remain authoritative.

## [Unreleased] — v5: beats FLY-TTS on the fair WER ratio (at a smaller model)

### Added
- **`python/inference/fair_audit.py`** — the FLY-TTS-comparable intelligibility measurement:
  floor-normalized WER ratio (`WER_synth / WER_real_floor`) on whisper-medium, with a seeded subset,
  the ground-truth floor scored through the identical pipeline, and a bootstrap 95% CI. Absolute WER
  across different ASR/sample-rate/normalizer setups is not comparable; the ratio is.
- **Gradient accumulation** (`--accumulate-grad-batches`, accum-aware LR horizon) enabling the
  effective-batch-16 convergence run within the VRAM borrow.

### Result
- **v5conv** (train-to-convergence: 18-epoch gentle run, eff-batch 16, grad-clip, c_mel 52, EMA,
  composite best-ckpt + early-stop) pushed the WER-vs-speaker-sim over-adaptation wall from sim ~0.72
  to ~0.80. On the fair whisper-medium ratio (n=200), **v5conv-best = 0.995× and Phase A = 1.068×,
  both beating FLY-TTS's 1.13×** — v5conv at parity with real human audio — at **16.43M deployed
  params < FLY-TTS's 17.89M**. Generator byte-identical (`model_v5.onnx` = 63,511,038 B, RTF
  unchanged). No CTC loss / frontier discriminators were needed (measurement-first showed the prior
  "WER wall" was largely a whisper-base ASR-floor artifact). n=500 confirmation in progress.

## [Unreleased] — v3: best-overall on the fixed "low" architecture

### Added
- **Composite "best overall" objective** (`python/kpi/composite.py` + Rust `jbaby-kpi select`):
  one scalar that weights WER + MOS + prosody first, with speaker-similarity as a floor gate and any
  reliability failure disqualifying. Python and Rust implementations are kept in lockstep.
- **`jbaby-kpi select`** — ranks the per-checkpoint KPI scorecards in a `val.jsonl` by the composite
  and prints the best-overall checkpoint.
- **Inference-scale sweep** (`python/inference/scale_sweep.py`) — grid-tunes
  `noise_scale`/`length_scale`/`noise_w` (a zero-retrain, zero-size quality lever) against the
  composite, on a held-out subset, with a disjoint-subset confirmation pass.
- **Checkpoint averaging** (`python/inference/avg_checkpoints.py`, "model soup" / SWA) — evaluated
  as a way to recover EMA-like smoothing from saved checkpoints (see Results; it did not help here).
- **`jbaby-infer --text "<sentence>"`** single-shot synthesis to a WAV, plus
  `--noise-scale/--length-scale/--noise-scale-w` overrides — the easy "type a sentence, get a WAV"
  path, in Rust.
- **Regularized v3 training harness**: composite-driven `best.ckpt` auto-selection + composite
  early-stopping (`python/callbacks/kpi_validation.py`), and a `--c-mel` mel-loss weight passthrough
  (`python/train_xlow.py`) — so a retrain captures and *saves* the quality peak instead of the
  over-trained tail.

### Changed
- **Pre-commit gate** now blocks on jankurai's structured ratchet
  (`decision.ratchet.{new_caps,new_hard_findings}` — "did this commit add findings?") instead of an
  absolute changed-scope cap count, which wobbled when the changed-fast scope surfaced pre-existing
  repo-level caps. Falls back to the old count-vs-baseline heuristic when JSON parsing is
  unavailable. Same intent (reject commits that *add* findings), no false positives on scope wobble.

### Fixed
- Early-stopping no longer crashes (and no longer stops prematurely) when no eligible checkpoint has
  been found yet — it keeps training until a viable model exists, then applies patience.

### Notes
- **Architecture/size unchanged** throughout (Piper "low", 16 kHz, 192 channels, ~60.6 MB ONNX).
  Selection, inference-scale tuning, and fine-tuning never alter tensor shapes.

## v2 — smarter fine-tune (AdamW + warmup→cosine + EMA) + maximal-Rust port
See `docs/RESULTS.md`. Roughly halved WER vs v1 and lifted predicted-MOS; stood up the Rust
workspace (`jbaby-gpu`/`jbaby-cli`/`jbaby-infer`/`jbaby-kpi`) and the jankurai + CI + mirror lanes.

## v1 — initial LJSpeech fine-tune
See `docs/RESULTS.md`. Warm-started from `en_US-lessac-low`; adapted the speaker (sim 0.66→0.90) but
WER rose at the from-scratch LR — superseded by v2.
