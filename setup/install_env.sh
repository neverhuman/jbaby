#!/usr/bin/env bash
# Provision the jbaby training environment WITHOUT sudo. Recreates a clean micromamba env
# `jbaby` (Python 3.10) holding the pinned *legacy* rhasspy/piper `piper_train` (VITS) stack.
#
# Why a written constraints file (setup/constraints.txt): pytorch-lightning 1.7.7 has an
# UNBOUNDED torchmetrics dependency; modern torchmetrics needs torch>=2.0, which silently drags
# torch to 2.x and breaks piper_train (needs torch<2) + the PL 1.x optimizer_idx API. The
# constraints freeze torch/torchmetrics/numpy/protobuf/tensorboard/onnxruntime to a mutually
# compatible legacy set. pip is pinned to 24.0 (>=24.1 rejects PL 1.7.x's legacy metadata).
set -euo pipefail

export MAMBA_ROOT_PREFIX=/home/ubuntu/.micromamba
MM=/home/ubuntu/.local/bin/micromamba
ENV=jbaby
RUN="$MM run -r $MAMBA_ROOT_PREFIX -n $ENV"
PIPER=/home/ubuntu/jbaby/vendor/piper/src/python
CONSTR=/home/ubuntu/jbaby/setup/constraints.txt

echo "== recreate clean env (py3.10 + compilers) =="
$MM env remove -y -n "$ENV" 2>/dev/null || true
$MM create -y -n "$ENV" -c conda-forge python=3.10 pip setuptools wheel pkg-config gcc gxx cmake ninja

echo "== pin pip to 24.0 =="
$RUN python -m pip install -q "pip==24.0"

echo "== torch 1.13.1 + torchaudio (cu117 wheels; run on driver 570 via fwd-compat) =="
$RUN python -m pip install -q "torch==1.13.1+cu117" "torchaudio==0.13.1+cu117" \
  --index-url https://download.pytorch.org/whl/cu117

echo "== core deps (constrained so nothing cascades torch/numpy/protobuf) =="
$RUN python -m pip install -q -c "$CONSTR" \
  "pytorch-lightning==1.7.7" "torchmetrics==0.11.4" "numpy==1.23.5" \
  "protobuf==3.20.1" "tensorboard==2.11.2" "onnxruntime==1.15.1" \
  "cython==0.29.37" "librosa>=0.9.2,<1" "setuptools<80" soundfile rich matplotlib psutil nvidia-ml-py

echo "== piper-phonemize (legacy phonemizer; bundles espeak-ng data) =="
$RUN python -m pip install -q -c "$CONSTR" "piper-phonemize~=1.1.0"

echo "== KPI extras (faster-whisper uses CTranslate2; resemblyzer w/o deps to keep torch pinned) =="
$RUN python -m pip install -q -c "$CONSTR" "faster-whisper==1.0.3" jiwer pyworld
$RUN python -m pip install -q -c "$CONSTR" --no-deps resemblyzer webrtcvad

echo "== build VITS monotonic_align cython extension =="
$RUN bash "$PIPER/build_monotonic_align.sh"

echo "== install piper_train (deps already pinned) =="
$RUN python -m pip install -q -e "$PIPER" --no-deps

echo "== verify =="
$RUN python - <<'PY'
import torch, torchaudio, pytorch_lightning as pl, numpy, librosa, onnxruntime, piper_phonemize
print("torch", torch.__version__, "| numpy", numpy.__version__, "| cuda_avail", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
print("lightning", pl.__version__, "| onnxruntime", onnxruntime.__version__)
import piper_train
from piper_train.vits import monotonic_align  # noqa: F401
from piper_train.vits.lightning import VitsModel  # noqa: F401
print("piper_train + monotonic_align + VitsModel OK")
import faster_whisper, jiwer  # noqa: F401
print("faster_whisper + jiwer OK")
try:
    from resemblyzer import VoiceEncoder  # noqa: F401
    print("resemblyzer OK")
except Exception as e:
    print("resemblyzer WARN:", e)
PY
echo "INSTALL_ENV_DONE"
