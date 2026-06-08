# jbaby release process

Release control surface for the dual-remote workflow (local **jeryu** forge → public **GitHub
`neverhuman/jbaby`**).

## Version source
- Rust workspace version: `Cargo.toml` `[workspace.package] version` (currently `0.1.0`).
- Releases are tagged on `main` (`vMAJOR.MINOR.PATCH`); the git tag is the canonical version record.

## Changelog
- `CHANGELOG.md` (Keep-a-Changelog style); each release section lists Added/Changed/Fixed and the
  commit range. Until 1.0 the git history + `docs/RESULTS.md` are the authoritative record.

## Release process
1. Land changes on the jeryu forge: `git push origin main` (the aggressive jankurai pre-commit gate
   must pass — `hard=0`, `caps ≤ agent/jankurai-cap-baseline.txt`).
2. CI (`.github/workflows/{ci,jankurai,security}.yml`) runs the Python compile lane, the jankurai
   audit (`--fail-under`), and the security/supply-chain lane.
3. On a green PR + CI merge to `main`, mirror to GitHub: `bash ops/ci/mirror-to-github.sh`
   (re-runs `jankurai diff-audit` + requires a clean tree, then `git push github main`).
4. Tag: `git tag vX.Y.Z && git push github vX.Y.Z`.

## Integrity / provenance
- Commits are gated by `jankurai diff-audit`; CI uploads `jankurai` repo-score evidence
  (`.jankurai/repo-score.{json,md}`) as artifacts.
- The security lane (`ops/ci/security.sh`) runs secret scanning + dependency audit
  (`cargo audit`, `pip-audit`) before release.
- Deployable model artifact: the exported ONNX generator (`model_v2.onnx`) + its `config.json`.

## Rollback
- Revert the offending commit (`git revert <sha>`), push to jeryu, and re-mirror via
  `ops/ci/mirror-to-github.sh`. For a released tag, publish a follow-up patch tag rather than
  rewriting history (the mirror push is non-force).
