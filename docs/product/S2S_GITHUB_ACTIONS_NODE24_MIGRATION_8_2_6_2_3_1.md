# S2S GitHub Actions Node24 Migration Audit — 8.2.6.2.3.1

**Status:** `MIGRATION_COMPLETE` — PR #42 **MERGED** (merge commit `f319917399116b1c7840cd84ea90da8c27636ff6`); merge-triggered S2S CI run `50734483263` — **success** (post-merge status updated 2026-12-21)
**Date:** 2026-12-21
**PR:** https://github.com/timbo4u1/S2S/pull/42 (merged)
**Branch:** `ci/node24-actions-migration` (merged)
**Base:** `main` @ `dd6ca417d` (PR #41 merge)

## 1. Workflow action inventory

Two workflow files exist under `.github/workflows/`:

| File | Actions |
|---|---|
| `ci.yml` | `actions/checkout` ×6, `actions/setup-python` ×5 (jobs: `test` matrix 3.9/3.10/3.11/3.12, `admission-mvp`, `admission-python-compat` ×3 versions, `admission-dist-packaging`, `packaging`) |
| `release-admission.yml` | `actions/checkout`, `actions/setup-python`, `actions/upload-artifact`, `actions/download-artifact`, `pypa/gh-action-pypi-publish@release/v1` (Docker — unchanged) |

No other workflows, composite actions, or local actions exist.

## 2. Old → new references

| Action | Old | New (major tag, repo convention) | Latest upstream release | Tag commit SHA |
|---|---|---|---|---|
| `actions/checkout` | `@v4` | `@v7` | v7.0.1 (2026-07-20) | `3d3c42e5aac5ba805825da76410c181273ba90b1` |
| `actions/setup-python` | `@v5` | `@v7` | v7.1.0 (2026-10-22) | `6d4fd22b20465ccc0f7354476588e8df7c9ca0e0` |
| `actions/upload-artifact` | `@v4` | `@v7` | v7.0.2 (2026-10-07) | `cf430e030ddbb5b0abf93d22962f4752f3646cd9` |
| `actions/download-artifact` | `@v4` | `@v8` | v8.0.2 (2026-10-07) | `9000827ccba6bdab643e8b6fd33ac0654aef8333` |

Upstream versions rechecked via `gh api repos/actions/<action>/releases/latest` immediately before editing. Version-reference convention preserved (mutable major tags, as previously used `@v4`/`@v5`).

`pypa/gh-action-pypi-publish@release/v1` is a Docker container action — no JavaScript/Node runtime — intentionally untouched.

## 3. Node runtime evidence

- All four migrated actions ship Node24-based JavaScript runtimes in their current major releases (per upstream release notes for checkout v5+, setup-python v6+, upload-artifact v5+/v7, download-artifact v6+/v8 lines).
- GitHub Actions runner minimum for Node24: **v2.327.1**. Current runner release observed: `actions/runner` **v2.339.1** → compatible. `ubuntu-latest` and `ubuntu-22.04` hosted images satisfy this.
- Post-run log audit: no "Node20 deprecation" annotations. One pre-existing runner-internal `(node) [DEP0005] Buffer() is deprecated` warning inside `download-artifact@v8` step output — emitted by the action's own JS, present on prior versions too; not a runtime deprecation and not actionable here.

## 4. Preserved configuration

- Python matrix unchanged: 3.9 on `ubuntu-22.04`, 3.10, 3.11, 3.12 on `ubuntu-latest`.
- Required `test` job name unchanged; all job dependencies (`needs:`) unchanged.
- All test commands, `twine check`, wheel content audit, security audit (`pip-audit`), and build checks unchanged.
- `release-admission.yml`: `workflow_dispatch` + `s2s-admission-v*` tag triggers, separate build/publish jobs, `contents: read` (build) / `id-token: write` (publish), `pypi` environment — all unchanged. Workflow was **not** dispatched; zero runs triggered.

## 5. Artifact round-trip test (new, in `admission-dist-packaging`)

Steps added: record SHA-256 of `admission-dist/dist/*` → `actions/upload-artifact@v7` (`s2s-admission-dist-ci`, 1-day retention) → `actions/download-artifact@v8` to `/tmp/dl_artifacts` → `sha256sum -c` + `twine check`.

CI evidence (run `50732030371`, job `156547918051`):

| Artifact | SHA-256 (pre == post transfer) |
|---|---|
| `s2s_admission-0.1.0-py3-none-any.whl` | `71458defd712ec7af62cd9f9e2986bacabffa9fde7c47a84e7526965384d113e` |
| `s2s_admission-0.1.0.tar.gz` | `db8240fa1f17773999db418a7ec1f3d77ae203026bf4775d7de292a9fbe13078` |

`sha256sum -c`: both `OK`; `twine check` on downloaded artifacts: both `PASSED`; "artifact round-trip OK" logged. Note: hashes differ from 8.2.5.1/8.2.6.2.1.1 artifacts because archive timestamps differ per build — file contents were previously verified identical.

## 6. OIDC / permission comparison

| Permission | Before | After |
|---|---|---|
| Build job `contents` | `read` | `read` |
| Publish job `id-token` | `write` | `write` |
| `pypi` environment | present | present |
| PyPI publish action | `pypa/gh-action-pypi-publish@release/v1` | unchanged |

No permission, trigger, environment, or trusted-publisher configuration modified.

## 7. CI results

PR #42 — run `50732030371`: **8/8 green**

| Job | Result |
|---|---|
| `test` | pass (8m6s) |
| `packaging` | pass |
| `admission-mvp` | pass |
| `admission-dist-packaging` | pass (incl. round-trip) |
| `admission-python-compat` 3.9 (ubuntu-22.04) | pass |
| `admission-python-compat` 3.10 | pass |
| `admission-python-compat` 3.11 | pass |
| `admission-python-compat` 3.12 | pass |

## 8. Remaining warnings / limitations

- `DEP0005 Buffer()` warning inside `download-artifact` step is upstream-internal; no action on our side.
- Mutable major-tag pinning retained per repo convention; commit SHAs recorded above for audit. If SHA-pinning is desired, that is a separate hardening decision.
- `release-admission.yml` changes were not exercised (by design — dispatch/tag triggers forbidden). Its upload/download steps are identical in shape to the verified CI round-trip, but the release-path artifact transfer has not been run end-to-end.
- No application code, package versions, admission semantics, or `s2s-certify` touched.

## 9. Operating-restriction compliance

No PyPI/TestPyPI upload, no tags, no GitHub release, no direct commits to `main`, working tree preserved, `release-admission.yml` never triggered. **Post-merge update (2026-12-21):** PR #42 was merged at `f319917399116b1c7840cd84ea90da8c27636ff6`; merge-triggered CI run `50734483263` succeeded. Migration audit details above remain accurate.
