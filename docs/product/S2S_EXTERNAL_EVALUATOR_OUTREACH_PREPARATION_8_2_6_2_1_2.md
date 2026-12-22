# S2S External Evaluator Outreach Preparation — 8.2.6.2.1.2

**Status:** `OUTREACH_PREPARED_AWAITING_OWNER_APPROVAL` — **no contact made or authorized**
**Date:** 2026-12-21
**Base:** `origin/main` @ `dc0fef0e674ea21b2879f625d5dd1049f22ec5a7` (PR #47 merge; CI 8/8 on run `50795135458`)
**Prerequisite state:** `s2s-admission==0.1.0` published and independently verified — see `S2S_ADMISSION_PYPI_RELEASE_RECORD_0_1_0.md`.

## 1. Contact identity

- Single project contact: **timur.davkarayev@gmail.com** — already the author email in both `pyproject.toml` and `admission-dist/pyproject.toml`; reused everywhere, no second identity invented.
- Sender identity in invitations: **Timur Davkarayev** (project author per package metadata).

## 2. Corrections applied

| File | Correction |
|---|---|
| `S2S_EXTERNAL_EVALUATION_INVITATION_DRAFT_8_2_6_2_1.md` | Rewritten for owner review: "open-source tool" → "source-available tool licensed under BUSL-1.1"; alpha status preserved; PyPI `0.1.0` availability stated; `[Contact route]`/`[Sender name]` placeholders replaced with real identity + email; voluntary participation + negative-results-welcome explicit; 1–2 days / 5–20 episodes / raw-data-stays-local / sanitized-artifacts-only / no-publication-without-permission all stated; links to repo, PyPI, install guide, protocol added. Per-recipient customization table preserved. |
| `S2S_EXTERNAL_EVALUATOR_RECRUITMENT_BRIEF_8_2_6_2_1.md` §8 | Removed "license may be revisited before publication" → published under BUSL-1.1, review LICENSE, no change promised. Scope/safeguards/limitations untouched. |
| `README.md` | New **Contact and independent evaluation** section: 5-route table (evaluation inquiry → project email; questions/pilot → Discussions; bugs → Issues; contributions → fork+PR; security → private reporting) + evaluation-scope summary. |
| `CONTRIBUTING.md` | Contact-routes table added; fork+PR rules clarified (own forks, PRs to `main`, no direct write access for evaluators, no datasets/credentials/personal data/absolute paths, synthetic fixtures OK); support limited to blocking questions in agreed window. |
| `SECURITY.md` | "`s2s-admission` MVP is unreleased" → `0.1.0` publicly released 2026-12-21; private reporting and disclosure policy unchanged. |

## 3. First-batch candidate re-verification (2026-12-21)

Official public sources only; no personal emails harvested; lab/mailing-list addresses used only where published on official pages.

| # | Organization | Route | Status |
|---|---|---|---|
| 1 | Stanford IRIS (Chelsea Finn) | irislab.stanford.edu/contact.html; PI email on official Stanford page | VERIFIED — contact page targets prospective members; PI email fallback noted |
| 2 | Stanford REAL (Shuran Song) | real.stanford.edu; lab list `real-people@lists.stanford.edu`; PI email on official page | VERIFIED |
| 3 | UC Berkeley RAIL / InterACT | rail.eecs.berkeley.edu/contact.html; interact.berkeley.edu (published emails) | VERIFIED |
| 4 | TRI-ML (TRI) | contact@tri.global general inbox; GitHub org active | VERIFIED (general route); **lab-specific route NOT VERIFIED** |
| 5 | UT Austin RPL / Texas Robotics (Yuke Zhu; RoboCasa, robomimic) | ut-austin-rpl.github.io people page (PI email); robotics.utexas.edu | VERIFIED |

Dossier scores remain ordinal research aids, not probabilities. No assumption that any group owns/shares a specific dataset — invitations ask them to choose data they control.

## 4. Private deliverables (NOT in repo)

`~/Downloads/S2S_EVALUATOR_OUTREACH_PRIVATE_8_2_6_2_1_2/`:

- `CONTACT_ROUTES_VERIFIED.md` — per-candidate routes, sources, limitations.
- `INVITATION_DRAFTS.md` — five recipient-specific drafts (IRIS, REAL, RAIL/InterACT, TRI-ML, UT Austin RPL).
- `OUTREACH_TRACKER.md` — owner-controlled tracker; all five `NOT SENT — AWAITING OWNER APPROVAL`; no invented dates/responses.
- `CAMPAIGN_PLAN_30DAY.md` — 30-day active schedule starting only on first approved send.

## 5. Evaluation-integrity preservation

Protocol untouched: evaluator-controlled datasets, raw data stays local, pre-registered expectations, retained failures, adapter/engine defect distinction, logged assistance, COI disclosure, publication only with permission, no training-utility claims.

## 6. Owner decisions required before any send

1. Approve/adjust each invitation draft and recipient list.
2. Choose send channel per candidate (lab form vs. published email).
3. Confirm sender identity/sign-off.
4. Authorize first send — only then does the 30-day clock start.

## 7. Compliance

No emails/messages/posts/accounts created; no partnership claims; no evaluator acceptance claimed; no write access granted; no BUSL/license/code/API/dependency/version changes; no protocol threshold changes; PR is documentation-only and unmerged.
