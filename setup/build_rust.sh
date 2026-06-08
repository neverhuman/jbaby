#!/usr/bin/env bash
# Build the jbaby Rust workspace.
#
# Notes for this (no-sudo) box:
#   * `jbaby-infer` -> piper-rs -> espeak-rs-sys builds espeak-ng from source via CMake. There is no
#     system cmake, so we put the micromamba env's cmake + ninja on PATH and force the Ninja
#     generator (avoids needing system `make`).
#   * `ort` downloads the ONNX Runtime (incl. CUDA EP) at build time (network required first time).
#   * jbaby-gpu / jbaby-cli build without any of this; only jbaby-infer needs cmake.
set -euo pipefail
export CARGO_TERM_COLOR=never
export CMAKE_GENERATOR="${CMAKE_GENERATOR:-Ninja}"
export PATH="/home/ubuntu/.micromamba/envs/jbaby/bin:$PATH"   # cmake + ninja for espeak-rs-sys
exec cargo build --manifest-path /home/ubuntu/jbaby/Cargo.toml "$@"
