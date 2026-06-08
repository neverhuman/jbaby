#!/usr/bin/env bash
# Finalize the v2 (smart) fine-tune once training completes:
#   apply EMA generator weights -> export ONNX -> Rust ort bench (CPU) + Python full KPI scorecard
#   (incl. predicted-MOS) -> regenerate plots.
set -uo pipefail
JB=/home/ubuntu/jbaby
RUN="/home/ubuntu/.local/bin/micromamba run -r /home/ubuntu/.micromamba -n jbaby"
CKPT="${1:-$JB/checkpoints/jbaby-low-v2/last.ckpt}"
EMA="${2:-$JB/runs/smart/ema_generator.pt}"
OUT="$JB/checkpoints/jbaby-low-v2"

echo "== apply EMA generator weights to a checkpoint copy =="
$RUN python - "$CKPT" "$EMA" "$OUT/last_ema.ckpt" <<'PY'
import sys, torch
ckpt_path, ema_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
ck = torch.load(ckpt_path, map_location="cpu")
sd = ck["state_dict"]
try:
    ema = torch.load(ema_path, map_location="cpu")
    n = 0
    for k, v in ema.items():
        key = k if k in sd else f"model_g.{k}"
        if key in sd and sd[key].shape == v.shape:
            sd[key] = v; n += 1
    print(f"applied {n} EMA tensors")
except FileNotFoundError:
    print("no EMA file found; exporting raw weights")
torch.save(ck, out)
PY

echo "== export ONNX =="
$RUN python -m piper_train.export_onnx "$OUT/last_ema.ckpt" "$OUT/model_v2.onnx"
cp "$JB/data/proc_train/config.json" "$OUT/model_v2.onnx.json" 2>/dev/null || true

echo "== Rust ort bench (CPU) =="
"$JB/target/debug/jbaby-infer" --model "$OUT/model_v2.onnx" --config "$JB/data/proc_train/config.json" \
  --manifest "$JB/data/val_manifest.jsonl" --n 50 --warmup 5 --device cpu | tee "$JB/runs/smart/bench_rust_cpu.json"

echo "== Python full scorecard (incl. predicted-MOS) on the EMA model =="
$RUN python "$JB/python/inference/final_eval.py" --checkpoint "$OUT/last_ema.ckpt" \
  --val-dataset "$JB/data/proc_val/dataset.jsonl" --device cpu --subset 50 \
  --out "$JB/runs/smart/final_eval.jsonl"

echo "== plots =="
$RUN python "$JB/python/plots/plot_all.py" --runs-dir "$JB/runs/smart" --out-dir "$JB/runs/smart/plots"
echo "FINALIZE_V2_DONE"
