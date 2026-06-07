# jbaby CI / governance ops

This repo uses the **jankurai** governance control plane plus an aggressive
pre-commit gate, two CI lanes, and a mirror-on-merge step. The canonical
source of truth is the **jeryu forge** (`origin`); GitHub
(`github` -> `neverhuman/jbaby`) is a **read-only mirror** of `main`.

## End-to-end workflow

```
            (local)                 (jeryu forge)                 (github mirror)
  code  ──►  push to jeryu  ──►  PR on jeryu  ──►  CI  ──►  merge to main  ──►  mirror-to-github.sh
           (origin)                              (jankurai                       pushes main to
                                                  audit)                         neverhuman/jbaby
```

1. **Code locally.** On `git commit`, the tracked pre-commit gate
   (`.githooks/pre-commit`, wired via `git config core.hooksPath .githooks`)
   runs `jankurai diff-audit` scoped to your staged change. It **blocks** the
   commit on hard findings or new capability ("caps") findings, degrades to
   **advisory** if the audit exceeds its timeout (cold cache), and self-skips
   when there is no `HEAD` yet. Bypass for emergencies:
   `JANKURAI_SKIP_HOOKS=1 git commit` (or `git commit --no-verify`).

2. **Push to jeryu (`origin`).** `origin` and `jeryu` both point at the local
   jeryu forge (`http://127.0.0.1:8787/git/jeryu/jbaby.git`). Push your feature
   branch there.

3. **Open a PR on jeryu** against `main`.

4. **CI runs on the PR** (GitHub-Actions-compatible workflows in
   `.github/workflows/`):
   - **`jankurai.yml`** — puts a pinned `jankurai` on PATH
     (`ops/ci/ensure-jankurai.sh`) and runs the repo-score gate
     `jankurai . --json .jankurai/repo-score.json --md .jankurai/repo-score.md
     --fail-under 80`, uploading the score JSON/MD as artifacts.
   - **`ci.yml`** — a Python syntax gate (`actions/setup-python` 3.10 →
     `python -m compileall python/` + `python -m py_compile` on every
     `python/**/*.py`) plus a `jankurai diff-audit` step against `origin/main`.

5. **Merge to `main`** once the PR is approved and CI is green.

6. **Mirror to GitHub.** After the merge, run the mirror script. It re-checks
   the local gate before pushing so nothing un-audited reaches the public
   mirror:

   ```bash
   git checkout main
   git fetch origin
   git pull --ff-only origin main        # get the merged commit locally
   bash ops/ci/mirror-to-github.sh --dry-run   # verify gates pass
   bash ops/ci/mirror-to-github.sh             # git push github main
   ```

   `mirror-to-github.sh`:
   - requires a **clean working tree** (so the mirror is exactly the merged commit),
   - requires you to be on **`main`**,
   - runs **`jankurai diff-audit --base-ref origin/main`** and aborts on failure,
   - then runs **`git push github main`** (skipped, only printed, under `--dry-run`).

## Files

| Path | Purpose |
|------|---------|
| `.githooks/pre-commit` | Aggressive jankurai pre-commit gate (diff-scoped; blocks hard findings / new caps). |
| `.github/workflows/jankurai.yml` | CI repo-score lane (`jankurai . --fail-under 80`). |
| `.github/workflows/ci.yml` | Python syntax gate + `jankurai diff-audit` lane. |
| `ops/ci/ensure-jankurai.sh` | Puts a (system or pinned) `jankurai` on PATH for local + hosted gates. |
| `ops/ci/mirror-to-github.sh` | Gated mirror of `main` from jeryu (`origin`) → GitHub (`github`). |
| `agent/audit-policy.toml` | jankurai audit policy (min score, fail/advisory tiers, scan scope). |
| `agent/owner-map.json`, `agent/test-map.json` | jankurai ownership / test routing maps. |
| `.jankurai/repo-score.*` | jankurai repo score outputs (written by CI). |

## Local convenience

```bash
# Make sure jankurai is available (uses the system binary if present):
bash ops/ci/ensure-jankurai.sh

# Reproduce the CI repo-score gate locally:
jankurai . --json .jankurai/repo-score.json --md .jankurai/repo-score.md --fail-under 80

# Reproduce the diff-audit the pre-commit hook / mirror script run:
jankurai diff-audit . --base-ref origin/main
```
