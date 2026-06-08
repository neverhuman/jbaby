#!/usr/bin/env bash
# Blocking secret scan over tracked, non-vendored source dirs (gitleaks if available, else grep).
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$ROOT"
SOURCES="crates python ops scripts agent setup .github"

if command -v gitleaks >/dev/null 2>&1; then
  rc=0
  for src in $SOURCES; do
    [ -e "$src" ] || continue
    gitleaks detect --no-git --source "$src" --redact --exit-code 1 --verbose=false || rc=1
  done
  if [ "$rc" = 0 ]; then
    echo "secret-scan: gitleaks clean"
  else
    echo "secret-scan: leaks found" >&2
    exit 1
  fi
  exit 0
fi

echo "secret-scan: gitleaks not found, using grep fallback"
patterns='(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN (RSA|OPENSSH|EC) PRIVATE KEY-----|xox[baprs]-[A-Za-z0-9-]{8,})'
hits="$(git grep -nIE "$patterns" -- crates python ops scripts agent setup .github 2>/dev/null || true)"
if [ -n "$hits" ]; then
  echo "POTENTIAL SECRETS DETECTED:" >&2
  echo "$hits" >&2
  exit 1
fi
echo "secret-scan: clean"
