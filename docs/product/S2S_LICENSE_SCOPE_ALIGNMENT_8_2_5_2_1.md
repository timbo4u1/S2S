# S2S License Scope Alignment — 8.2.5.2.1

> **HISTORICAL PROPOSAL — SUPERSEDED BY MILESTONE 8.2.5.2.2 / PR #44**
>
> The proposed project-wide Licensed Work scope below was **implemented and merged** via PR #44 (merge commit `20c8b3976a14a26868940308bbfeed761ca98cf7`, 2026-12-21). The explicit third-party-material exclusion was implemented; both LICENSE files were aligned and verified byte-identical; the `admission-dist/README.md` License section was added; fresh wheel/sdist builds passed `twine check` and clean-install verification. See `S2S_LICENSE_ALIGNMENT_IMPLEMENTATION_8_2_5_2_2.md` for the final implementation record. The proposal text below is preserved for historical context — where it differs from the merged wording, the merged LICENSE files are authoritative.

**Original status (at time of writing):** `LICENSE_SCOPE_READY_FOR_OWNER_APPROVAL` — proposal and pre-implementation audit only; no LICENSE files were modified by PR #43.
**Date:** 2026-12-21
**Scope:** Clarify BUSL-1.1 Licensed Work scope across the whole S2S project and prepare `s2s-admission==0.1.0` for publication. **No publication authorized or performed.**

## 1. License inventory (verified 2026-12-21, `main` @ `f31991739`)

| Item | Location | Finding |
|---|---|---|
| Root LICENSE | `LICENSE` | BUSL-1.1, full standard text |
| Package LICENSE | `admission-dist/LICENSE` | **Byte-identical** to root (`diff` clean) |
| Root pyproject | `pyproject.toml` | `license = "BUSL-1.1"`, `license-files = ["LICENSE"]`, `s2s-certify` 1.8.0 |
| Admission pyproject | `admission-dist/pyproject.toml` | `license = "BUSL-1.1"`, `license-files = ["LICENSE"]`, `s2s-admission` 0.1.0 |
| README | `README.md` L126–130 | "BUSL-1.1 — see LICENSE"; notes upstream dataset licenses not granted |
| Admission README | `admission-dist/README.md` | **No license section** — recommends adding one (see §5) |
| Handoff/recruitment docs | `docs/product/S2S_EXTERNAL_*` | Consistently flag BUSL-1.1 as a licensing consideration; no legal claims |

**Consistency check:** BUSL-1.1 identifier, Licensor (`Timur Davkarayev`), Additional Use Grant, Change Date (`2028-01-01`), Change License (Apache-2.0), and `(c) 2026` attribution are identical in both LICENSE copies. Only the **Licensed Work** description is distribution-specific (§2).

## 2. Licensed Work scope — proposed wording (OWNER REVIEW REQUIRED)

Current text (both files):

```
Licensed Work:        S2S — SCAN2SELL Physical Motion Certification v1.3
                      The Licensed Work is (c) 2026 Timur Davkarayev
```

This describes only the certify product line. Proposed project-wide replacement:

```
Licensed Work:        S2S — the SCAN2SELL Physical Motion Certification
                      project, including the `s2s-certify` and
                      `s2s-admission` Python distributions and their
                      associated documentation, demonstrations, and
                      synthetic evaluation data.
                      The Licensed Work is (c) 2026 Timur Davkarayev
```

Rationale:
- Names the project umbrella plus both distributions explicitly.
- "Associated documentation, demonstrations, and synthetic evaluation data" covers repo docs, `demo/`, `admission-dist/profiles/synthetic`, and the handoff bundle without claiming third-party datasets.
- No raw DROID or other upstream dataset content is or becomes Licensed Work — consistent with README's existing disclaimer.
- Standard BUSL-1.1 boilerplate untouched; only the Parameters block Licensed Work lines change.

**Unchanged parameters (require separate approval to alter):**
- Additional Use Grant: research, education, non-commercial personal projects without restriction.
- Change Date: `2028-01-01`.
- Change License: Apache License, Version 2.0.

## 3. Research and education disclosure (proposed doc text)

For inclusion in `admission-dist/README.md` and/or a `docs/` licensing note after owner approval:

> **License:** `s2s-admission` is licensed under the **Business Source License 1.1 (BUSL-1.1)** — a *source-available* license, **not** an OSI-approved open-source license.
>
> - **Research, education, and non-commercial personal projects** are expressly permitted by the Additional Use Grant, without restriction.
> - **Non-production evaluation** (installing, running, and assessing the package for evaluation purposes) is permitted under the standard BUSL terms.
> - **Redistribution and modifications** are allowed but remain subject to BUSL-1.1 — recipients receive the same license obligations.
> - **Commercial production use** and **incorporation into open-source projects** require a separate license from the Licensor.
> - On the Change Date (`2028-01-01`), each version converts to Apache License 2.0.
>
> BUSL-1.1 is not universally accepted by all institutions; recipients should review the LICENSE and consult their own legal counsel. S2S makes no legal determination.

This wording deliberately avoids claiming institutional acceptance or providing legal guarantees.

## 4. Package consistency actions — DEFERRED pending owner approval

Phase 4 steps (align LICENSE copies, rebuild wheel/sdist, verify LICENSE inside wheel, `twine check`, clean-install py3.9/3.11, README metadata check, SHA-256 inventory, confirm `s2s-certify` packaging unchanged) are **not executed** because the scope wording in §2 awaits owner approval. If approved, both `LICENSE` and `admission-dist/LICENSE` receive the identical one-block edit; `s2s-certify` packaging (`pyproject.toml`, version 1.8.0, no `admission-dist` coupling) is untouched.

## 5. Recommended ancillary change (optional, owner decision)

`admission-dist/README.md` currently lacks a License section and shows `pip install s2s-admission`. Recommend adding the §3 disclosure plus a note that pre-publication installs use the checksummed wheel/sdist handoff. Not applied in this milestone.

## 6. Deliverables status

| Deliverable | Status |
|---|---|
| Proposed project-wide Licensed Work wording | §2 — awaiting owner approval |
| License consistency report | §1 — complete |
| Research/education disclosure | §3 — drafted, not yet committed to package docs |
| Updated package artifacts | Deferred until §2 approved |
| SHA-256 inventory | See `S2S_PYPI_PUBLICATION_PREFLIGHT_8_2_5_2_1.md` §4 (existing verified hashes; rebuild pending approval) |
| Clean-install report | Existing matrix in preflight doc §5 (from 8.2.6.2.1.1; rerun after rebuild) |
| PyPI publication preflight | `S2S_PYPI_PUBLICATION_PREFLIGHT_8_2_5_2_1.md` — complete |

**No file changes to LICENSE, pyproject, code, or workflows were made.** Documentation-only PR contains this report and the preflight report.
