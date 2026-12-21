# S2S `s2s-admission` PyPI Publication Preflight — 8.2.5.2.1 (refreshed 8.2.5.2.2.1)

**Status:** `SUPERSEDED — PUBLISHED` — `s2s-admission==0.1.0` was published to PyPI on 2026-12-21 via `release-admission.yml` run `50785842438` (`workflow_dispatch`, source commit `67fb22b277f47d065350f0d0eca18fc0d1533348`). See `S2S_ADMISSION_PYPI_RELEASE_RECORD_0_1_0.md` for the permanent release record and independent verification.
**Refreshed:** 2026-12-21 (post-merge of PRs #42, #43, #44); publication note added 2026-12-21
**Source baseline:** `main` @ `20c8b3976a14a26868940308bbfeed761ca98cf7` (PR #44 merge)
**Package:** `s2s-admission==0.1.0` from `admission-dist/`

## 0. Current status summary

| Item | State |
|---|---|
| Project-wide license alignment (BUSL-1.1 Licensed Work scope) | **COMPLETE** — merged via PR #44 |
| `LICENSE` + `admission-dist/LICENSE` | Byte-identical, project-wide scope + third-party exclusion |
| `admission-dist/README.md` License section | **Added** (PR #44) |
| Wheel + sdist rebuild | **COMPLETE** — `twine check` PASSED |
| Clean install | **PASSED** — Python 3.9.6 and 3.11.13 (wheel + sdist) |
| Admission test suite | **18 passed** |
| Merge-triggered CI (PR #44, run `50744087053`) | **8/8 successful** |
| PyPI publication | **PUBLISHED 2026-12-21** — this preflight is now historical |
| Release tag `s2s-admission-v*` | **NOT CREATED** — first release used `workflow_dispatch` (see release record §6) |
| `release-admission.yml` dispatch | **DISPATCHED once** — run `50785842438`, SUCCESS |
| PyPI package `s2s-admission` | **PUBLISHED** — `0.1.0` live; verified via JSON API + download + attestations |

## 1. Name / version availability

| Check | Method | Result |
|---|---|---|
| PyPI project `s2s-admission` | `GET https://pypi.org/pypi/s2s-admission/json` | **PUBLISHED** — project live, version `0.1.0` (verified 2026-12-21 post-release) |
| PyPI version 0.1.0 | same endpoint | **EXISTS** — wheel + sdist, digests match workflow logs |
| TestPyPI | not checked | — |

PyPI names are first-come, first-served. **A pending Trusted Publisher registration does NOT reserve the name** — another party could register `s2s-admission` before the first successful publication. Re-check immediately before tagging.

## 2. Trusted Publisher prerequisites

### 2.1 GitHub-side configuration (verified 2026-12-21)

| Item | Expected | Verified state |
|---|---|---|
| Workflow file | `.github/workflows/release-admission.yml` | **MATCH** — file present, name `release-s2s-admission` |
| Triggers | `workflow_dispatch` + tags `s2s-admission-v*` only | **MATCH** — nothing on push/PR |
| Job split | separate `build` / `publish` jobs | **MATCH** — `publish needs: build` |
| Build job permissions | `contents: read` only | **MATCH** |
| Publish job permissions | `id-token: write` only (OIDC) | **MATCH** |
| Publish job environment | `environment: pypi` | **MATCH** |
| Publish action | `pypa/gh-action-pypi-publish@release/v1` (Docker) | **MATCH** — untouched by Node24 migration |
| Actions versions | Node24 line (checkout@v7, setup-python@v7, upload-artifact@v7, download-artifact@v8) | **MATCH** |
| GitHub `pypi` environment | exists | **MATCH** — exists via API |
| `pypi` environment protection rules | required reviewers / manual approval intended | **NOT VERIFIED / FINDING** — `gh api repos/timbo4u1/S2S/environments/pypi` returned `protection_rules: []`. **No required-reviewers rule is visible.** Owner must verify in repo Settings → Environments whether approval is configured; if absent, the publish job would run without manual approval once triggered. |
| Release tag `s2s-admission-v*` | none | **MATCH** — `git ls-remote --tags` shows only certify `v1.x` tags |

### 2.2 PyPI-side Trusted Publisher (pending publisher)

Per PyPI documentation (`https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/`):

- PyPI supports a **pending Trusted Publisher** for a project that does not yet exist.
- It is registered from the **PyPI account-level Publishing settings** (not the project page, since no project exists yet).
- On the **first successful trusted publication**, PyPI creates the project automatically — **manual project creation or a preliminary manual upload is NOT required**.
- A pending publisher **does not reserve the project name**; the name can be claimed by anyone before first publish.

**Actual pending-publisher registration — CANNOT BE VERIFIED from this environment** (requires the owner's authenticated PyPI account). **Update 2026-12-21: the publisher proved operational** — the trusted-publishing upload succeeded and PyPI publish attestations verify against `timbo4u1/S2S` + `release-admission.yml` + env `pypi` (see release record §3). Owner must visually confirm in PyPI → Account settings → Publishing the following expected values:

| Field | Expected value | Verified state |
|---|---|---|
| PyPI project name | `s2s-admission` | **NOT VERIFIED** |
| Publisher | GitHub | **NOT VERIFIED** |
| Owner | `timbo4u1` | **NOT VERIFIED** |
| Repository | `S2S` | **NOT VERIFIED** |
| Workflow | `release-admission.yml` | **NOT VERIFIED** |
| GitHub environment | `pypi` | **NOT VERIFIED** |

If no pending publisher is registered, the owner must create one before tagging — otherwise the publish job's OIDC exchange will fail.

## 3. Verified release artifacts (post-PR #44)

Source of truth: `S2S_LICENSE_ALIGNMENT_IMPLEMENTATION_8_2_5_2_2.md` §4–6 (built from merged `main` @ `20c8b3976`).

| Artifact | Size | SHA-256 |
|---|---|---|
| `s2s_admission-0.1.0-py3-none-any.whl` | 17,298 bytes | `df31f12442de1b814703a19dd02d98960911acf129207b02ce73bac062fb7446` |
| `s2s_admission-0.1.0.tar.gz` | 13,924 bytes | `da12a5c71bae3f420a5cd99f13f918887bfaa260852916b888502290e12300f5` |

Verification already completed: `twine check` PASSED both; wheel contains updated project-wide LICENSE at `dist-info/licenses/LICENSE`; METADATA `License-Expression: BUSL-1.1`; sdist contains LICENSE + README + PKG-INFO; clean-install e2e passed on Python 3.9.6 and 3.11.13 (wheel and sdist); `pytest tests/test_admission_mvp.py` 18 passed; tamper → exit 1.

**Important:** archive timestamps make hashes build-dependent. These are the verified local-build hashes — **they are not necessarily the hashes of the future release-workflow artifacts**, which are rebuilt inside CI at publish time. The release workflow's own `twine check` + artifact transfer is the authoritative gate for published files.

Historical artifact sets (pre-license-alignment, superseded): 8.2.5.1 audit hashes, 8.2.6.2.1.1 handoff ZIP hashes, CI run 50733118510 hashes — retained in prior milestone docs for provenance only.

## 4. Clean-install evidence (current)

From PR #44 implementation (8.2.5.2.2): wheel installed in fresh venvs on Python 3.9.6 and 3.11.13 — version 0.1.0, `s2s-admission --help`, `python -m s2s_admission`, inspect/assess/validate r1–r3/manifest/verify, tamper detection, site-packages-only resolution: **all pass**. Sdist `pip install` verified on 3.11.13. Python 3.10/3.12 covered by CI `admission-python-compat` matrix (8/8 green on PR #44 merge run `50744087053`).

## 5. Remaining publication sequence (when owner authorizes)

> **COMPLETED 2026-12-21:** all steps below were executed — name confirmed, pending publisher worked, `pypi` deployment approved, owner authorized, `workflow_dispatch` run `50785842438` published `0.1.0`. Retained as the historical plan.

License wording approval, LICENSE alignment, README section, rebuild, and clean-install verification are **already complete** — removed from the sequence.

1. Re-confirm PyPI name `s2s-admission` availability (§1).
2. Owner verifies the pending Trusted Publisher registration exists with the exact expected values (§2.2) — or creates it in PyPI account Publishing settings.
3. Owner verifies/configures GitHub environment `pypi` required-reviewers protection (§2.1 finding).
4. **Explicit owner authorization** for publication.
5. Only after authorization: create tag `s2s-admission-v0.1.0` on the intended release commit (post-PR-#44 `main`).
6. `release-admission.yml` triggers on the tag → build job → publish job → Trusted Publishing to PyPI.
7. Post-publish verification: PyPI project page, release metadata, artifact hashes, clean `pip install s2s-admission==0.1.0` in a fresh venv; then update external-handoff docs' publication disclosure.

## 6. Blockers / owner actions

> **RESOLVED 2026-12-21:** publication completed (run `50785842438`). Items below are the pre-publication record.

- **Owner action:** verify/create PyPI pending Trusted Publisher (all six fields, §2.2) — NOT VERIFIED from here.
- **Owner action:** verify GitHub `pypi` environment has intended approval protection — API shows none configured.
- **Owner action:** final publication authorization, then tag creation.
- BUSL-1.1 license choice itself remains an owner-confirmed decision (unchanged; project-wide scope now implemented).
- `s2s-certify` packaging unchanged (pyproject 1.8.0).

## 7. Compliance

No PyPI/TestPyPI upload, no project creation, no tag, no release, no workflow dispatch, no Trusted Publisher or environment changes, no LICENSE/code/workflow modifications, no commits to `main`. Documentation refresh only.
