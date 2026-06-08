# jbaby error surface

Repair-oriented documentation for the error kinds declared in `agent/exceptions.toml`. Inspect the
reason and apply a documented fix rather than bypassing the guard.

## gpu-unavailable
NVML/driver not reachable. `jbaby-gpu::snapshot` returns a clean `Err` (never panics). Fix: run on a
GPU host with the NVIDIA driver + `libnvidia-ml`. Rerun `jbaby gpu`; `cargo test -p jbaby-gpu`.

## model-load-failed
`ort`/`piper-rs` could not open/parse the `.onnx` model or its config JSON. Fix: check the
`--model` / `--config` paths; re-export with `python -m piper_train.export_onnx <ckpt> <out.onnx>`
and pair it with the preprocessed `config.json`. Rerun `jbaby-infer`; `cargo test -p jbaby-infer`.

## phonemization-failed
piper-rs phonemizes via espeak-ng and could not find `espeak-ng-data`. Fix: set
`PIPER_ESPEAKNG_DATA_DIRECTORY` (or pass `--espeak-data`) to the directory **containing**
`espeak-ng-data` — e.g. the bundled `piper_phonemize` data in the micromamba env.

## manifest-invalid
A JSONL line (val manifest or metrics) was not valid JSON or lacked required fields
(`id` / `text` / `ref_wav_16k`). Fix: regenerate via `python/data_prep.py`. Rerun `jbaby-kpi`;
`cargo test -p jbaby-kpi`.
