#!/usr/bin/env bash
# Security + supply-chain lane for jbaby: blocking secret scanning + dependency advisory audit
# (Rust via `cargo audit`, Python via `pip-audit`). Mirrored locally and in
# .github/workflows/security.yml. No remote code is piped into a shell.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "security lane: secret scanning + dependency scanning (cargo audit, pip-audit)"

# Secret scanning (blocking).
bash scripts/secret-scan.sh

# Rust dependency advisories.
if cargo audit --version >/dev/null 2>&1; then
  cargo audit --deny warnings
else
  echo "cargo-audit not installed; 'cargo install cargo-audit' enables the blocking Rust advisory gate"
fi

# Python dependency advisories.
if command -v pip-audit >/dev/null 2>&1; then
  pip-audit -r setup/constraints.txt
else
  echo "pip-audit not installed; 'pipx install pip-audit' enables the blocking Python advisory gate"
fi

echo "security lane: done"
