#!/usr/bin/env bash
# Mirror the canonical `main` from the jeryu forge (origin) to the public
# GitHub mirror (the `github` remote -> neverhuman/jbaby) AFTER a change has
# already gone through the jeryu PR + CI (jankurai audit) flow and merged.
#
# This is the LAST hop in the workflow documented in ops/ci/README.md:
#   code -> push to jeryu (origin) -> PR on jeryu -> CI -> merge to main
#        -> THIS SCRIPT pushes main to github (neverhuman/jbaby).
#
# Local gate first (mirrors the spirit of jeryu's ci-fast-push.sh): we never
# mirror code that has not passed the diff audit, and we require a clean tree
# so the mirror is exactly the merged commit — no stray local edits leak out.
#
# Steps:
#   1. Require a clean working tree (no staged / unstaged / untracked changes).
#   2. Be on `main` (or pass --branch to override).
#   3. Run `jankurai diff-audit --base-ref origin/main` and abort on failure.
#   4. `git push github main`.
#
# Flags:
#   --dry-run   Run every gate but print the final push instead of executing it.
#   --branch B  Mirror branch B instead of `main` (advanced; default main).
#   -h|--help   Show this help.
set -euo pipefail

DRY_RUN=0
BRANCH="main"
GITHUB_REMOTE="github"
ORIGIN_REMOTE="origin"

usage() {
  sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --branch) shift; BRANCH="${1:?--branch requires a value}" ;;
    --branch=*) BRANCH="${1#--branch=}" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

cd "$(git rev-parse --show-toplevel)"

say()  { printf '\033[1;36m▶ %s\033[0m\n' "$*"; }
ok()   { printf '\033[32m✓ %s\033[0m\n' "$*"; }
die()  { printf '\033[31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

# --- 0. sanity: the github mirror remote must exist -------------------------
git remote get-url "${GITHUB_REMOTE}" >/dev/null 2>&1 \
  || die "remote '${GITHUB_REMOTE}' not configured; add it before mirroring"

# --- 1. clean tree ----------------------------------------------------------
say "checking working tree is clean"
if [ -n "$(git status --porcelain)" ]; then
  git status --short >&2
  die "working tree is dirty; commit/stash/clean before mirroring so the mirror == merged commit"
fi
ok "working tree clean"

# --- 2. on the expected branch ---------------------------------------------
current_branch="$(git rev-parse --abbrev-ref HEAD)"
say "on branch '${current_branch}', mirroring '${BRANCH}'"
if [ "${current_branch}" != "${BRANCH}" ]; then
  die "expected to be on '${BRANCH}' (the merged canonical branch); switch with: git checkout ${BRANCH}"
fi
ok "on branch ${BRANCH}"

# --- 3. local jankurai gate (diff-audit vs origin/main) ---------------------
say "running jankurai diff-audit --base-ref ${ORIGIN_REMOTE}/${BRANCH}"
if ! command -v jankurai >/dev/null 2>&1; then
  die "jankurai not on PATH; run: bash ops/ci/ensure-jankurai.sh"
fi
if git rev-parse --verify -q "${ORIGIN_REMOTE}/${BRANCH}" >/dev/null 2>&1; then
  jankurai diff-audit . --base-ref "${ORIGIN_REMOTE}/${BRANCH}" \
    || die "jankurai diff-audit failed (hard findings or new caps); refusing to mirror"
else
  die "${ORIGIN_REMOTE}/${BRANCH} not found; fetch origin first (git fetch ${ORIGIN_REMOTE}) so the diff has a base"
fi
ok "jankurai diff-audit passed"

# --- 4. push to the github mirror ------------------------------------------
if [ "${DRY_RUN}" = "1" ]; then
  ok "DRY-RUN: all gates green; would run: git push ${GITHUB_REMOTE} ${BRANCH}"
  exit 0
fi

say "pushing ${BRANCH} -> ${GITHUB_REMOTE}"
git push "${GITHUB_REMOTE}" "${BRANCH}"
ok "mirrored ${BRANCH} to ${GITHUB_REMOTE} (neverhuman/jbaby)"
