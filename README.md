# jbaby — fine-tuning a small Piper TTS voice on LJSpeech

Fine-tune a **small Piper (VITS) text-to-speech voice** on
[LJSpeech-1.1](https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2) and score it
against a full TTS KPI scorecard. Training uses the legacy
[`rhasspy/piper`](https://github.com/rhasspy/piper) `piper_train` stack (vendored in
`vendor/piper`, v1.2.0), fine-tuning from a pretrained checkpoint rather than training
from scratch.

## The voice tier: `x_low` → `low` (16 kHz)

The original ask was Piper's **`x_low`** tier (16 kHz, ~5–7M params). There is **no public
`x_low` checkpoint** to fine-tune from, and fine-tuning a tiny model from random init on a
single-speaker corpus is the slow, low-quality path. We instead target the **`low` tier**:

| Piper tier | Audio    | Params  | Public ckpt to fine-tune from |
| ---------- | -------- | ------- | ----------------------------- |
| x_low      | 16 kHz   | 5–7M    | none                          |
| **low**    | **16 kHz** | **15–20M** | **yes (`lessac-low`)**    |
| medium     | 22.05 kHz| 15–20M  | yes                           |
| high       | 22.05 kHz| 28–32M  | yes                           |

`low` keeps the **same 16 kHz audio bandwidth** that `x_low` would have produced (so the KPI
numbers stay comparable to the original intent) while letting us **warm-start from the
`lessac-low` checkpoint** (`checkpoints/lessac-low/lessac-low.ckpt`, 16 kHz, `en-us`,
single-speaker, 256 symbols). That is dramatically faster and higher-quality than
cold-starting an `x_low` net, which is why we deliberately substitute it.

## Architecture

**Python-first now, Rust orchestration later.**

- **Preprocessing / training** — the vendored legacy `piper_train` (VITS LightningModule on
  PyTorch-Lightning 1.x). `piper_train.preprocess` turns the prepared dataset into
  `config.json` + `dataset.jsonl` + cached `.pt` tensors; `piper_train` then fine-tunes from
  the `lessac-low` checkpoint.
- **Training harness** — a thin custom Lightning harness wrapping `piper_train` with **rich
  colored console output**, a **KPI validation pass every 1000 steps** (synthesize the val
  set, score it, log the scorecard), and **NVML GPU telemetry** (`nvidia-ml-py`: utilization,
  memory, power, temperature) so long runs are observable.
- **Orchestration / dashboard (later)** — a Rust layer ("Rustify") to drive runs, collect
  telemetry, and serve a live dashboard. The Python training path stays the source of truth;
  Rust wraps it.
- **Auditing** — the pipeline is **jankurai-audited** (correctness / reproducibility review of
  the data split, training config, and KPI methodology).

## Environment

Provisioned **without sudo** by [`setup/install_env.sh`](setup/install_env.sh) into a
micromamba env named **`jbaby` (Python 3.10)**. It pins the *legacy* `piper_train` stack so
the PL 1.x `optimizer_idx` VITS module runs unmodified:

- `torch==1.13.1+cu117`, `torchaudio==0.13.1+cu117` (run on driver 570 via fwd-compat)
- `pytorch-lightning==1.7.7` installed **alone first**, then its transitive
  `protobuf`/`numpy`/`torch`/`tensorboard` versions frozen into `setup/constraints.lock.txt`
  and used to constrain everything else (lightning 1.7.7 pins `protobuf<=3.20.1`, which
  otherwise fights tensorboard/onnxruntime)
- `cython<1` for the legacy `monotonic_align` `.pyx`; `piper-phonemize~=1.1` (bundles
  espeak-ng data); KPI extras `faster-whisper`, `jiwer`, `pyworld`, `resemblyzer`, `webrtcvad`

```sh
bash setup/install_env.sh            # idempotent; log mirrored to runs/install_env.log
micromamba run -n jbaby python -m piper_train ...
```

> **`python/data_prep.py` is the exception** — it is **stdlib-only** (+ system `sox`/`ffmpeg`)
> and runs under the **plain system `python3` (3.12)** with no env, because it only restructures
> files. Do not run it inside the `jbaby` env and do not add heavy deps to it.

## Data preparation

`python/data_prep.py` restructures LJSpeech into a Piper train set plus a held-out 16 kHz KPI
val set. Deterministic `random.Random(seed)` shuffle, then a **disjoint** 90/10 split.

```sh
python3 python/data_prep.py            # defaults: --seed 1234 --val-frac 0.1 --sample-rate 16000
```

Flags: `--ljspeech-dir`, `--out-root` (default `data/`), `--val-frac`, `--seed`,
`--sample-rate`, `--limit-val N` (cap resampling for quick runs; `0` = all). Idempotent:
symlinks are overwritten, already-resampled wavs are skipped.

### Layout produced (under `data/`)

```
data/
  LJSpeech-1.1/                  # input: wavs/<id>.wav (22.05 kHz) + metadata.csv
  piper_ljspeech_train/          # TRAIN set
    metadata.csv                 #   id|text (train rows only) — fed to piper_train.preprocess
    wavs/<id>.wav -> .../LJSpeech-1.1/wavs/<id>.wav   (symlinks)
  val_holdout/                   # VAL set (KPI ground truth)
    metadata.csv                 #   id|text (val rows only)
    wavs/<id>.wav  -> original 22.05 kHz (symlinks)
    wavs16k/<id>.wav             #   resampled to 16 kHz mono via sox (ffmpeg fallback)
  val_manifest.jsonl             # one {"id","text","ref_wav_16k","ref_wav_orig"} per val item
  split_summary.json             # {seed,val_frac,sample_rate,n_total,n_train,n_val,
                                 #  train_ids_sha256,val_ids_sha256,created_utc}
```

With the defaults on the full LJSpeech-1.1: **n_total 13100 → n_train 11790 / n_val 1310**
(disjoint; `train ∩ val = ∅`, `n_train + n_val == n_total`, asserted in-script).

The train `metadata.csv` is then consumed by:

```sh
micromamba run -n jbaby python -m piper_train.preprocess \
  --language en-us --input-dir data/piper_ljspeech_train --output-dir <training_dir> \
  --dataset-format ljspeech --single-speaker --sample-rate 16000
```

## TTS KPI scorecard

Every KPI validation pass synthesizes the held-out val set (`val_manifest.jsonl`) and scores
the candidate against the 16 kHz ground-truth references (`val_holdout/wavs16k`):

- **Start speed / TTFA** — time-to-first-audio (latency before the first sample).
- **Throughput / RTF** — real-time factor: synthesis time ÷ output audio duration.
- **Fidelity / WER–CER** — transcribe synth audio (faster-whisper) and compute Word- and
  Character-Error-Rate against the reference text (jiwer).
- **Naturalness / predicted-MOS** — a no-reference predicted mean-opinion-score.
- **Prosody / F0** — fundamental-frequency statistics (pyworld) vs. the reference contour.
- **Speaker similarity** — cosine similarity of speaker embeddings (resemblyzer) between synth
  and reference.
- **Reliability** — failure / dropout / truncation rate and degenerate-output checks across the
  full val set.
- **Runtime cost** — GPU utilization, memory, power and wall-clock from NVML telemetry.

## Git / CI workflow

Development pushes to a **local jeryu forge** (`origin`/`jeryu`,
`http://127.0.0.1:8787/git/jeryu/jbaby.git`). On a **PR with passing CI merged to `main`**, the
repo is **mirrored to GitHub** (`github`, `neverhuman/jbaby`). Day-to-day work lands on jeryu;
GitHub is the public mirror of `main`.
