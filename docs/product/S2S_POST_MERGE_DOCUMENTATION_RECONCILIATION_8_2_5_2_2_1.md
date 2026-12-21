# S2S Post-Merge Documentation Reconciliation — 8.2.5.2.2.1

**Status:** `RECONCILIATION_COMPLETE` — PR #45 MERGED (`67fb22b277f47d065350f0d0eca18fc0d1533348`).
> **POST-PUBLICATION NOTE (2026-12-21):** `s2s-admission==0.1.0` has since been published to PyPI (run `50785842438`). Statements below describing publication as pending/not-authorized reflect the state at reconciliation time; see `S2S_ADMISSION_PYPI_RELEASE_RECORD_0_1_0.md`.
**Date:** 2026-12-21
**Base:** `origin/main` @ `20c8b3976a14a26868940308bbfeed761ca98cf7` (PR #44 merge commit)

## 1. Merge-state verification (preflight)

| PR | State | Merge commit | Merge CI |
|---|---|---|---|
| #42 (Node24 migration) | MERGED | `f319917399116b1c7840cd84ea90da8c27636ff6` | S2S CI run `50734483263` — **success** |
| #43 (license scope proposal) | MERGED | `ee86b83816eb74f46196fb01f09aa6f8dda756f7` | runs `50738198539`, `50738196798` — **success** |
| #44 (license alignment impl.) | MERGED | `20c8b3976a14a26868940308bbfeed761ca98cf7` | run `50744087053` — **8/8 jobs successful** |

All verified via `gh pr view` / `gh run view` on 2026-12-21. Work performed in dedicated worktree `/tmp/s2s_recon`; the user's checkout (with unrelated uncommitted work on `feat/cross-embodiment-mmfit-3f2b`) was not modified.

## 2. Repository-wide stale-status audit

Searched all Markdown under `docs/`, `admission-dist/`, root `README.md`, and `experiments/` for: `pending owner`, `owner approval`, `unmerged`, `awaiting`, `draft`, `LICENSE_SCOPE_READY`, `rebuild deferred/required`, `PR open`, `not yet merged`, `remains open`, and PR references #34–#44.

### Files reviewed

`docs/product/` (all 30+ milestone docs incl. release candidate, packaging audit, installation guide, MVP readiness, competitive landscape, external-evaluation suite, license docs, Node24 audit, preflight), `docs/research/` (preservation readiness + execution report), `admission-dist/README.md`, root `README.md`, `experiments/cross_embodiment/*.md`.

### Corrections applied (category A — stale)

| File | Stale content | Correction |
|---|---|---|
| `S2S_LICENSE_ALIGNMENT_IMPLEMENTATION_8_2_5_2_2.md` | "complete pending owner review (PR open, unmerged)"; "no merge" in compliance | Status → `COMPLETE`, PR #44 MERGED + merge commit + CI run 8/8; compliance updated with post-merge note |
| `S2S_LICENSE_SCOPE_ALIGNMENT_8_2_5_2_1.md` | `LICENSE_SCOPE_READY_FOR_OWNER_APPROVAL` as live status | Added `HISTORICAL PROPOSAL — SUPERSEDED BY 8.2.5.2.2 / PR #44` banner with merge commit + link to implementation report; original proposal preserved |
| `S2S_PYPI_PUBLICATION_PREFLIGHT_8_2_5_2_1.md` | License-approval/rebuild blockers as current; wrong pending-publisher guidance; old artifact table | Full refresh — see §3 |
| `S2S_GITHUB_ACTIONS_NODE24_MIGRATION_8_2_6_2_3_1.md` | "PR #42 (draft, unmerged)", "PR left as draft unmerged" | Status/compliance → MERGED `f31991739`, post-merge CI `50734483263` success |
| `S2S_ADMISSION_PYPI_RELEASE_CANDIDATE_8_2_5.md` | "PR #38 branch (draft, unmerged)" baseline | `HISTORICAL SNAPSHOT — SUPERSEDED` banner + baseline line corrected |
| `S2S_ADMISSION_PACKAGING_AUDIT_8_2_5.md` | PR #38 working-tree build presented without later context | Historical note added (PR #38 merged; LICENSE aligned in PR #44) |
| `S2S_PUBLIC_MVP_READINESS_8_2_4.md` | "Draft PR ⏳" row | Marked historical — PR merged |
| `docs/research/PRESERVATION_PR_EXECUTION_REPORT.md` | "All three PRs are open, unmerged" | Inline historical note — PRs #35/#36/#37 merged (`bf81c225a`, `fd92efc3d`, `5b4f026fa`) |
| `docs/research/GITHUB_PRESERVATION_AND_PR_READINESS.md` | Plan written pre-merge | Historical-plan banner noting PRs #35–#37 merged |
| `S2S_ADMISSION_INSTALLATION_GUIDE_8_2_5.md` | "(current state — PR #38)" | → "(PR #38 merged; `admission-dist/` on `main`)" |

### Historical records intentionally preserved (category B)

- All milestone implementation/audit details inside the corrected docs (artifact hashes, test results, findings) — accurate as-of their execution dates.
- `experiments/cross_embodiment/MILESTONE_3F3_TECHNICAL_PLAN.md` "unmerged" references — refer to **local-only research workstreams**, not GitHub PRs; unrelated and accurate.
- `S2S_ADMISSION_PYPI_RELEASE_CANDIDATE_8_2_5.md` body content — retained under the superseded banner.

### Genuine pending statuses intentionally preserved (category C)

- External-evaluation suite (`PROTOCOL`, `REPORT_TEMPLATE`, `ADAPTER_CHECKLIST`, `CANDIDATES`, `RECRUITMENT_BRIEF`, `INVITATION_DRAFT`, `CONTINGENCY_PLAN`): evaluator outreach, recruitment approval, and validation remain **pending owner decisions** — untouched.
- `S2S_EXTERNAL_EVALUATOR_HANDOFF_AUDIT_8_2_6_2_1_1.md` exists only in the user's local working tree (untracked); not referenced by any tracked doc after the preflight refresh. Its `HANDOFF_READY_FOR_OWNER_APPROVAL` status remains accurate (no evaluator contacted).
- BUSL-1.1 owner confirmation, PyPI publication authorization — still open (§5).

## 3. PyPI preflight refresh — key corrections

`S2S_PYPI_PUBLICATION_PREFLIGHT_8_2_5_2_1.md` rewritten:

- Removed license-approval and rebuild blockers (both complete via PR #44).
- Current artifact hashes recorded (whl `df31f124…`, 17,298 B; sdist `da12a5c7…`, 13,924 B) with explicit note they are **local-build** hashes, not necessarily the CI release-workflow artifacts.
- **Corrected Trusted Publisher guidance:** pending publisher is registered at PyPI **account level** and auto-creates the project on first trusted publish — manual project creation is NOT required; pending publisher does NOT reserve the name. Cites `https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/`.
- **Pending-publisher registration: NOT VERIFIED** — requires owner's authenticated PyPI account; all six expected fields (name `s2s-admission`, GitHub, `timbo4u1`, `S2S`, `release-admission.yml`, env `pypi`) listed for owner-side visual check.
- **New finding:** GitHub `pypi` environment exists but `protection_rules: []` — **no required-reviewers rule visible via API**; owner must verify approval protection before tagging.
- Publication sequence reduced to: name re-check → publisher verification → environment approval check → owner authorization → tag `s2s-admission-v0.1.0` → trusted publish → post-publish verification.

## 4. Verification results

- PyPI `s2s-admission`: `GET /pypi/s2s-admission/json` → **404** (2026-12-21) — name still available, not reserved.
- No `s2s-admission-v*` tags exist (local + remote).
- `release-admission.yml` unchanged: `workflow_dispatch` + `s2s-admission-v*` tags, build/publish split, `contents: read` / `id-token: write`, `environment: pypi`, Node24 action line.
- `git diff --check`: clean. No LICENSE, workflow YAML, code, or package-metadata changes in this PR.
- No credentials, tokens, account data, or private local paths added to tracked docs.

## 5. Outstanding owner decisions (unchanged, preserved)

1. Verify/create PyPI pending Trusted Publisher (6 fields).
2. Verify/configure GitHub `pypi` environment approval protection.
3. Final publication authorization → then tag.
4. BUSL-1.1 license confirmation; external-evaluator outreach approval; handoff distribution approval.

## 6. Files changed (this PR)

- `docs/product/S2S_LICENSE_ALIGNMENT_IMPLEMENTATION_8_2_5_2_2.md`
- `docs/product/S2S_LICENSE_SCOPE_ALIGNMENT_8_2_5_2_1.md`
- `docs/product/S2S_PYPI_PUBLICATION_PREFLIGHT_8_2_5_2_1.md`
- `docs/product/S2S_GITHUB_ACTIONS_NODE24_MIGRATION_8_2_6_2_3_1.md`
- `docs/product/S2S_ADMISSION_PYPI_RELEASE_CANDIDATE_8_2_5.md`
- `docs/product/S2S_ADMISSION_PACKAGING_AUDIT_8_2_5.md`
- `docs/product/S2S_PUBLIC_MVP_READINESS_8_2_4.md`
- `docs/product/S2S_ADMISSION_INSTALLATION_GUIDE_8_2_5.md`
- `docs/research/PRESERVATION_PR_EXECUTION_REPORT.md`
- `docs/research/GITHUB_PRESERVATION_AND_PR_READINESS.md`
- `docs/product/S2S_POST_MERGE_DOCUMENTATION_RECONCILIATION_8_2_5_2_2_1.md` (this report)

Documentation-only. No merge, publication, tag, or release performed.
