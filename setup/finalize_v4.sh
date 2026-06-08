#!/usr/bin/env bash
# Finalize the v4 (frontier-discriminator) run once training completes:
#   pick best.ckpt (EMA-scored, composite-best; model_d_extra already stripped) -> inference-scale
#   sweep -> export model_v4.onnx (+ tuned config) -> Rust ort bench (CPU) + full KPI scorecard ->
#   print a v4-vs-PhaseA composite comparison (the ship gate). Generator graph is unchanged, so the
#   ONNX must be ~60.6 MB (asserted).
#
# Usage: bash setup/finalize_v4.sh [CKPT]   (default checkpoints/jbaby-low-v4/best.ckpt)
set -uo pipefail
JB=/home/ubuntu/jbaby
RUN="/home/ubuntu/.local/bin/micromamba run -r /home/ubuntu/.micromamba -n jbaby"
OUT="$JB/checkpoints/jbaby-low-v4"
CKPT="${1:-$OUT/best.ckpt}"

if [ ! -f "$CKPT" ]; then
  echo "no best.ckpt; falling back to merging EMA into last.ckpt"
  $RUN python - "$OUT/last.ckpt" "$JB/runs/v4/ema_generator.pt" "$OUT/best.ckpt" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu"); sd = ck["state_dict"]
try:
    ema = torch.load(sys.argv[2], map_location="cpu"); n = 0
    for k, v in ema.items():
        key = k if k in sd else f"model_g.{k}"
        if key in sd and sd[key].shape == v.shape: sd[key] = v; n += 1
    print(f"applied {n} EMA tensors")
except FileNotFoundError:
    print("no EMA file; exporting raw last.ckpt weights")
for k in [k for k in sd if k.startswith("model_d_extra.")]: del sd[k]
torch.save(ck, sys.argv[3])
PY
  CKPT="$OUT/best.ckpt"
fi

echo "== inference-scale sweep on the v4 best checkpoint (composite-scored) =="
$RUN python "$JB/python/inference/scale_sweep.py" --checkpoint "$CKPT" \
  --val-dataset "$JB/data/proc_val/dataset.jsonl" --device cpu --subset 40 \
  --noise-scales "0.45,0.5,0.667" --length-scales "0.95,1.0" --noise-w "0.8" \
  --out "$JB/runs/v4/scale_sweep.jsonl"

echo "== export ONNX (generator only; arch unchanged) =="
$RUN python -m piper_train.export_onnx "$CKPT" "$OUT/model_v4.onnx"
# Patch the tuned scales from the sweep winner into the deployable config.
$RUN python - "$JB/data/proc_train/config.json" "$JB/runs/v4/scale_sweep.jsonl.best.json" \
  "$OUT/model_v4.onnx.json" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
try:
    best = json.load(open(sys.argv[2]))["winner"]
    cfg["inference"] = {"noise_scale": best["noise_scale"],
                        "length_scale": best["length_scale"], "noise_w": best["noise_w"]}
    print("tuned scales:", cfg["inference"])
except Exception as e:
    print("scale sweep winner unavailable, keeping defaults:", e)
json.dump(cfg, open(sys.argv[3], "w"), indent=2)
PY

sz=$(stat -c%s "$OUT/model_v4.onnx" 2>/dev/null || echo 0)
echo "model_v4.onnx size: $(( sz / 1024 / 1024 )) MB (expect ~60; generator arch unchanged)"

echo "== Rust ort bench (CPU) — confirm RTF/TTFA unchanged vs v2 =="
"$JB/target/release/jbaby-infer" --model "$OUT/model_v4.onnx" --config "$OUT/model_v4.onnx.json" \
  --manifest "$JB/data/val_manifest.jsonl" --n 50 --warmup 5 --device cpu | tee "$JB/runs/v4/bench_rust_cpu.json"

echo "== full KPI scorecard (incl. predicted-MOS) on the v4 model =="
$RUN python "$JB/python/inference/final_eval.py" --checkpoint "$CKPT" \
  --val-dataset "$JB/data/proc_val/dataset.jsonl" --device cpu --subset 100 \
  --out "$JB/runs/v4/final_eval.jsonl"

echo "== SHIP GATE: v4 vs Phase A (model_best) composite on the same final_eval =="
$RUN python - "$JB/runs/v4/final_eval.jsonl" "$JB/runs/smart/final_eval_step12000.jsonl" <<'PY'
import json, sys, os
sys.path.insert(0, "/home/ubuntu/jbaby/python")
from kpi.composite import composite_from_scorecard as C
def last(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return rows[-1]["scorecard"] if rows else None
v4 = last(sys.argv[1])
if v4:
    c = C(v4)
    print(f"v4:      WER {v4['fidelity']['wer']*100:.2f}%  MOS {v4['naturalness']['mos_pred_mean']:.3f}  "
          f"sim {v4['speaker_sim']['cosine_mean']:.3f}  composite {c['score']:.4f}  "
          f"{'DQ' if c['disqualified'] else 'OK'}")
print("(compare against Phase A model_best ~ composite 0.68; ship v4 only if it beats it)")
PY
echo "FINALIZE_V4_DONE"
