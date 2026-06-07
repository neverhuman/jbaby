#!/usr/bin/env bash
# Phonemize + resample(16k) + cache spectrograms for the train split, and the val
# holdout (the latter only so the KPI callback can read val phoneme_ids/text/ref audio).
# Produces <out>/config.json + <out>/dataset.jsonl (+ cached .pt tensors).
set -euo pipefail
export MAMBA_ROOT_PREFIX=/home/ubuntu/.micromamba
RUN="/home/ubuntu/.local/bin/micromamba run -r /home/ubuntu/.micromamba -n jbaby"
DATA=/home/ubuntu/jbaby/data
WORKERS="${1:-48}"

echo "== preprocess TRAIN split (11790 utts) with $WORKERS workers =="
$RUN python -m piper_train.preprocess \
  --language en-us --input-dir "$DATA/piper_ljspeech_train" --output-dir "$DATA/proc_train" \
  --dataset-format ljspeech --single-speaker --sample-rate 16000 --max-workers "$WORKERS"

echo "== preprocess VAL holdout (1310 utts; KPI synthesis reference) =="
$RUN python -m piper_train.preprocess \
  --language en-us --input-dir "$DATA/val_holdout" --output-dir "$DATA/proc_val" \
  --dataset-format ljspeech --single-speaker --sample-rate 16000 --max-workers "$WORKERS"

echo "== counts =="
$RUN python - <<'PY'
for name in ("proc_train", "proc_val"):
    p = f"/home/ubuntu/jbaby/data/{name}/dataset.jsonl"
    try:
        n = sum(1 for ln in open(p) if ln.strip())
    except FileNotFoundError:
        n = -1
    print(f"{name}/dataset.jsonl: {n} utterances")
import json
cfg = json.load(open("/home/ubuntu/jbaby/data/proc_train/config.json"))
print("config: num_symbols=%s num_speakers=%s sample_rate=%s" % (
    cfg["num_symbols"], cfg["num_speakers"], cfg["audio"]["sample_rate"]))
PY
echo "PREPROCESS_DONE"
