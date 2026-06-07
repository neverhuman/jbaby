#!/usr/bin/env bash
# Put a working `jankurai` on PATH for local and hosted (GitHub Actions) gates.
#
# Strategy (simplest-first):
#   1. If a `jankurai` is already on PATH (e.g. the system install at
#      ~/.local/bin/jankurai, or a previously-built ~/.cargo/bin/jankurai),
#      use it as-is and exit 0. This keeps local runs instant.
#   2. Otherwise build/fetch a PINNED jankurai from git via `cargo install`
#      and verify it lands on PATH. Pinning to a rev keeps hosted CI
#      reproducible; override any of the env vars below to move the pin.
#
# Env knobs (all optional):
#   JANKURAI_REPO  git source for the pinned build
#   JANKURAI_REV   exact commit to install (reproducible)
#   JANKURAI_TAG   human-facing tag for the pinned rev (informational)
#   CARGO_HOME     where cargo installs the binary (default ~/.cargo)
set -euo pipefail

JANKURAI_REPO="${JANKURAI_REPO:-https://github.com/neverhuman/jankurai.git}"
JANKURAI_TAG="${JANKURAI_TAG:-v1.6.10-deadlang-precision}"
JANKURAI_REV="${JANKURAI_REV:-68bd6114373cf407a930011b76669af306cb0cb1}"

# 1. Prefer whatever jankurai is already installed. A repo with the system
#    binary on PATH should never pay the cost of a fresh cargo build.
if command -v jankurai >/dev/null 2>&1; then
  echo "jankurai already on PATH: $(command -v jankurai) ($(jankurai --version 2>&1 || echo 'version unknown'))"
  exit 0
fi

# 2. No jankurai found: build the pinned rev from git.
PINNED_BIN="${CARGO_HOME:-$HOME/.cargo}/bin/jankurai"
echo "jankurai not on PATH; installing pinned ${JANKURAI_TAG} (${JANKURAI_REV}) from ${JANKURAI_REPO}"
cargo install --git "${JANKURAI_REPO}" --rev "${JANKURAI_REV}" --locked --bin jankurai jankurai

# Make sure the freshly built binary is reachable for the steps that follow.
if ! command -v jankurai >/dev/null 2>&1; then
  if [ -x "${PINNED_BIN}" ]; then
    echo "adding $(dirname "${PINNED_BIN}") to GITHUB_PATH / PATH"
    if [ -n "${GITHUB_PATH:-}" ]; then
      echo "$(dirname "${PINNED_BIN}")" >>"${GITHUB_PATH}"
    fi
    export PATH="$(dirname "${PINNED_BIN}"):${PATH}"
  else
    echo "jankurai install did not produce ${PINNED_BIN}" >&2
    exit 1
  fi
fi

echo "jankurai ready: $(command -v jankurai) ($(jankurai --version 2>&1 || echo 'version unknown'))"
