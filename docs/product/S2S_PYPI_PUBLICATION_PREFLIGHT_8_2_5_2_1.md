# S2S `s2s-admission` PyPI Publication Preflight — 8.2.5.2.1

**Status:** `LICENSE_SCOPE_READY_FOR_OWNER_APPROVAL` (publication NOT authorized)
**Date:** 2026-12-21
**Source baseline:** `main` @ `f31991739` (includes merged PRs #38, #40, #41, #42)
**Package:** `s2s-admission==0.1.0` from `admission-dist/`

## 1. Name / version availability

| Check | Method | Result |
|---|---|---|
| PyPI project `s2s-admission` | `GET https://pypi.org/pypi/s2s-admission/json` | **HTTP 404 — name available** |
| PyPI version 0.1.0 | same endpoint | N/A (project absent) |
| TestPyPI | not checked this milestone | — |

Re-verified 2026-12-21. PyPI names are first-come; availability can change before publication.

## 2. Trusted Publisher prerequisites

| Item | Status |
|---|---|
| GitHub `pypi` environment | **Exists** (`gh api repos/timbo4u1/S2S/environments` → `pypi`, plus `github-pages`) |
| Workflow file | `.github/workflows/release-admission.yml` — correct name/filename |
| Triggers | `workflow_dispatch` + tags `s2s-admission-v*` only; nothing on push/PR |
| Build job permissions | `contents: read` only |
| Publish job permissions | `id-token: write` only (OIDC), `environment: pypi` |
| Publish action | `pypa/gh-action-pypi-publish@release/v1` (Docker; untouched by Node24 migration) |
| PyPI-side trusted publisher | **PENDING OWNER ACTION** — project must be registered on PyPI (or created) with publisher = GitHub `timbo4u1/S2S`, workflow `release-admission.yml`, environment `pypi`. Cannot be verified until the PyPI project exists. |
| Release tag `s2s-admission-v*` | **None exist** — `git ls-remote --tags origin "s2s-admission*"` empty; existing tags are `v1.x` certify line only |

## 3. Workflow integrity (post-Node24 migration, PR #42 merged)

`release-admission.yml` now uses `actions/checkout@v7`, `actions/setup-python@v7`, `actions/upload-artifact@v7`, `actions/download-artifact@v8`. All other contract elements unchanged. Workflow has **never been dispatched**; upload/download path verified via the new CI round-trip test (SHA-256 + `twine check` on downloaded artifacts).

## 4. Artifact SHA-256 inventory

Two verified artifact sets exist; **rebuild deferred until LICENSE scope wording is approved** (Phase 4 ordering). Archive timestamps make hashes build-dependent; file contents previously verified identical across builds.

| Build | whl SHA-256 | sdist SHA-256 | Verification |
|---|---|---|---|
| 8.2.5.1 release-readiness | `d8704f42…` (audit) | `e61ad5c8…` (audit) | full matrix pass |
| 8.2.6.2.1.1 handoff ZIP | `ff5fca7d…1d980` | `60fd1dbb…6564` | 4/4 install combos pass |
| CI run 50733118510 (post-Node24) | `71458defd712ec7af62cd9f9e2986bacabffa9fde7c47a84e7526965384d113e` | `db8240fa1f17773999db418a7ec1f3d77ae203026bf4775d7de292a9fbe13078` | round-trip + twine PASSED |

Exact full hashes for the handoff artifacts are in `S2S_EXTERNAL_EVALUATOR_HANDOFF_AUDIT_8_2_6_2_1_1.md` and `SHA256SUMS` inside `~/Downloads/S2S_EXTERNAL_EVALUATOR_HANDOFF_0_1_0.zip`.

## 5. Clean-install evidence (carried forward; rerun required after LICENSE rebuild)

From 8.2.6.2.1.1: wheel + sdist × Python 3.9.6 / 3.11.13 — install, `s2s-admission --help`, `python -m s2s_admission --help`, inspect/assess/validate r1–r3, manifest, verify, tamper→exit 1, site-packages-only resolution: **all pass**. Python 3.10/3.12 covered by green CI matrix (`admission-python-compat`).

## 6. Publication sequence (when authorized)

1. Owner approves Licensed Work wording → apply identical edit to `LICENSE` + `admission-dist/LICENSE`.
2. Optionally add License section to `admission-dist/README.md`.
3. Rebuild in `/tmp`, `twine check`, wheel LICENSE-content check, clean-install 3.9/3.11, record new SHA-256s.
4. Owner registers PyPI trusted publisher for `s2s-admission` (project may need manual creation first for trusted publishing on first publish — PyPI supports "pending publisher" only after a project exists; verify current PyPI behavior at that time).
5. Tag `s2s-admission-v0.1.0` on the merged release commit → workflow builds and publishes via OIDC.
6. Post-publish: verify `pypi.org/pypi/s2s-admission/json`, `pip install s2s-admission==0.1.0` in clean venv, update handoff docs' publication disclosure.

## 7. Blockers / owner decisions

- **BLOCKER:** Licensed Work scope wording approval (see scope doc §2).
- **BLOCKER:** PyPI trusted-publisher registration is owner-side; project does not yet exist on PyPI.
- Decide whether first publish uses pending-publisher flow or manual project creation.
- BUSL-1.1 license itself remains flagged for owner confirmation (unchanged this milestone).
- `s2s-certify` packaging confirmed unchanged (pyproject 1.8.0, no dependency on `admission-dist/`).

## 8. Compliance

No PyPI/TestPyPI upload, no tag, no release, no workflow dispatch, no commits to `main`, no code or license-term changes. Working tree preserved.
