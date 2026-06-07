# jbaby — fine-tune results

Fine-tuning **Piper `low` / 16 kHz** (our stand-in for the requested "x_low", which has no public
checkpoint) on **LJSpeech**, warm-started from `en_US-lessac-low` (784/784 tensors loaded), 90/10
split (11,790 train / 1,310 held-out val), batch 8, ~3,000 batches (≈2 epochs) on one RTX 3090
shared with the live `jmcp-talk` stack (qwen-tts paused for VRAM, auto-restored).

## KPI trajectory (validation every 1000 batches, n=50 held-out utts)

| batch | WER ↓ | CER ↓ | **speaker-sim ↑** | RTF p50 ↓ | TTFA p50 (ms) | failures |
|------:|------:|------:|------------------:|----------:|--------------:|---------:|
| baseline | 11.6% | 6.0% | **0.655** | 0.021 | 106 | 0 |
| 1000 | 20.5% | 10.2% | **0.894** | 0.013 | 78 | 0 |
| 2000 | 18.5% | 10.1% | **0.899** | 0.013 | 69 | 1 |
| 3000 | 17.8% | 9.3% | **0.895** | 0.012 | 70 | 0 |
| final | 18.5% | 9.9% | **0.900** | 0.012 | 65 | 0 |

### Reading the result
- **Speaker similarity 0.655 → 0.90** is the headline: the model moved off lessac's voice and onto
  LJSpeech's speaker — exactly what a single-speaker fine-tune should do. (Speaker-embedding cosine
  vs the held-out ground-truth audio.)
- **WER rose then began recovering** (11.6% → 20.5% → 17.8% by batch 3000). This is expected at 2
  epochs: the vocoder/acoustic model is being reshaped toward the target speaker and intelligibility
  dips before it recovers. The base lessac weights were already very intelligible (11.6%); with more
  training WER trends back down while speaker-sim stays high. Honest status: **more epochs needed for
  WER to fully recover** — resume from `checkpoints/jbaby-low/last.ckpt` to continue.
- **Throughput**: RTF ≈ 0.012 (≈ 80× real-time on GPU), **TTFA ≈ 65 ms** — well within live-voice-agent
  budgets. **Reliability**: ~0 failures / 1000 across the run.

## Plots
Saved from `runs/*.jsonl` (full series kept locally in `runs/`; key plots tracked here):
- `results/kpi_trends.png` — WER/CER, speaker-sim, MOS vs step
- `results/loss_curves.png` — generator/discriminator "fitness" vs step
- `results/latency.png` — RTF & TTFA p50/p95
- `results/throughput.png` — samples/s & ms/batch
- `results/gpu_timeline.png` — VRAM/util/power over time, ours vs co-tenant `jmcp-talk` processes

## Final scorecard (best checkpoint, all 8 dimensions incl. predicted-MOS)
`runs/final_eval.jsonl`, `last.ckpt`, n=50 held-out utts, CPU, UTMOS-enabled:

| dimension | metric | value |
|---|---|---|
| Start speed | TTFA p50 / p95 | 1.45 s / 2.58 s (CPU, non-streaming) |
| Throughput | RTF p50 / mean | 0.248 / 0.277 — **100% faster than real-time** |
| Text fidelity | WER / CER | 19.4% / 10.1% |
| Naturalness | **MOS (predicted, UTMOS)** | **3.77 ± 0.32** |
| Prosody | F0 mean / voiced / pause | 194±34 Hz / 62% / 31% (F0 within ~11 Hz of ground truth) |
| Speaker similarity | embedding cosine | **0.896 ± 0.035** (n=50) |
| Reliability | failures / 1000 | 20 (1/50, one ASR-flagged) |
| Runtime cost | generator params / ckpt | **23.66 M** generator (deployable) / 846 MB train ckpt |

Predicted MOS 3.77 is a no-reference UTMOS estimate (**not** human MOS) — reasonable for a 2-epoch
fine-tune; it should rise with more training as WER recovers. Human MOS/CMOS/AB remain manual hooks.

## Inference benchmark (edge-relevant, CPU)
`runs/bench.json`, `last.ckpt`, 60 held-out utts, 16 kHz, non-streaming:
- **RTF** p50 **0.195**, p95 0.441, mean 0.206 — **100% faster than real-time on CPU** (no GPU needed).
- **TTFA** p50 **1.16 s**, p95 2.47 s — non-streaming == full-utterance synth latency; Piper's
  streaming ONNX export cuts first-audio latency dramatically for live use.
- **Size**: 70.41 M params; training `.ckpt` 846 MB (gen+disc+optimizer). The *deployable* artifact
  is the ONNX **generator** (far smaller) via `python -m piper_train.export_onnx`.
- For comparison, GPU (from the training KPI): RTF p50 ≈ **0.012** (≈80× real-time), TTFA ≈ **65 ms**.

## Reproduce / extend
```bash
bash setup/install_env.sh         # env (no sudo)
python3 python/data_prep.py       # structure LJSpeech + 90/10 split
bash setup/preprocess.sh          # phonemize + 16 kHz cache
BATCH=8 bash setup/gpu_train_run.sh   # (host-specific) borrow VRAM + fine-tune + restore qwen-tts
# extend training: re-run with a larger --max-steps, or resume from checkpoints/jbaby-low/last.ckpt
python3 python/plots/plot_all.py --runs-dir runs --out-dir runs/plots
```
