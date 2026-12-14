# Correction 3A — Selection Topology Verdict & Identity-Isolation Report

Policy version: `3g.2.selection.v3.1` (supersedes `3g.2.selection.v3`;
v1/v2/v3 entry points preserved unchanged and reproducible).

Runtime: Python 3.9.6, pytest 8.4.2, darwin. Branch
`feat/cross-embodiment-mmfit-3f2b`.

## 1. Audit findings and corrections

| # | Finding | Correction |
|---|---------|-----------|
| 1 | Missing required identity dims became the shared `"unknown"` sentinel inside one group key — unrelated passports merged (later BLOCKED, but merged) | `_temporal_groups_v3_1` isolates every passport with a missing required grouping dim (`dataset_id`, `session_id`, `participant_id`, `embodiment_id`; `dataset_version` keeps the G_obs exemption) or conflicting identity aliases into its own deterministic group keyed `('__isolated__', fingerprint)` where fingerprint = `segment_id` (content-hash fallback). No passport discarded; diagnostics retained; group remains BLOCKED via the identity gate; permutation-stable. |
| 2 | Aggregate verdict was worst-of over ALL members — an optional/unexpected INADMISSIBLE member could invalidate a complete required bundle | `_member_role` classifies every member `required`/`optional`/`unexpected`/`unknown`; `_gating_labels` restricts the aggregate to required-slot members (multi-device UCs) or eligible recognized+unambiguous members (single-device UC). Optional/unexpected verdicts remain fully visible in `member_verdicts`/`member_roles`. |
| 3 | `inertial_movement_pretraining` had zero required devices → vacuous completeness; invalid/unidentified members could qualify | `min_valid_members=1`: ≥1 eligible member (recognized role, known device/stream, unambiguous) with valid positive-int `n_samples` (row-span validated when bounds present) must qualify, else BLOCKED_NOT_ESTABLISHED. Does NOT require all three devices. |
| 4 | Duplicate `(device,stream,window)` members could not block a temporal window | `_group_verdict_base_v3_1` applies the ambiguous-required-member gate at BOTH granularities; duplicates on optional/unexpected members are reported but cannot poison sufficient required evidence. |
| 5 | (hardened additionally) A required device with a missing/empty/conflicting stream contract could be treated as complete | `_requirement_contract_errors` fails closed: `missing_contract:<dev>`, `no_required_streams:<dev>`, `stream_role_conflict:<dev>` → BLOCKED with `invalid_requirement_contract:` reason. |

## 2. Association-policy review (item 3 sub-question)

`ASSOCIATION_EVIDENCE` measures whether all device streams share one
acquisition timeline with per-device rates unverified — it is
inherently a **cross-device fusion** restriction. For
`inertial_movement_pretraining` (single-stream signal use, no fusion)
the profile now declares `association_applies=False`: the
NOT_ASSESSED/WARNING gates and the CONDITIONAL cap do not apply.
All multi-device profiles keep `association_applies=True` — WARNING
still caps at CONDITIONAL and `contact_aware_manipulation`'s
synchronization requirement still fails closed. Rationale is
evidence-based (the evidence dimension itself is about relating
multiple device streams) and is recorded in the v3.1 requirement
rationale string.

## 3. Files changed

- `milestone_3g/selection.py` — appended ~700-line v3.1 section
  (`POLICY_VERSION_V3_1`, `USE_CASE_DEVICE_REQUIREMENTS_V3_1`,
  `_passport_fingerprint`, `_temporal_groups_v3_1`, `_member_role`,
  `_requirement_contract_errors`, `_bundle_completeness_v3_1`,
  `_gating_labels`, `_group_verdict_base_v3_1`,
  `_member_detail_v3_1`, `temporal_window_views_v3_1`,
  `bundle_views_v3_1`, `build_corpus_views_v3_1`). All v3 code
  untouched.
- `milestone_3g/milestone_3g3/runner3g3p4.py` — emits
  `outputs/v4/corpus_views_v3_1.json` (394,725,335 bytes); manifest
  `selection_policy_version` → v3.1 with `selection_policy_version_v3`
  and `_legacy_v2` retained; `views_v3_1` + sha256 recorded.
- `tests/test_3g_correction3a.py` — 47 tests.
- This report.

## 4. Test results (session transcripts, exit 0)

- `pytest tests/test_3g_correction3a.py -x -q` → **47 passed in
  45.62s** (includes real-data v3↔v3.1 regression on 31,851
  passports).
- `pytest tests/test_3g_correction3.py test_3g_correction2.py
  test_3g_correction2a.py test_3g_hardening_p4.py
  test_3g3_graphs.py test_3g_hardening_p2.py test_3g_passport.py
  test_3g2_passport.py -x -q` → **242 passed in 89.44s** (1
  pre-existing urllib3 NotOpenSSLWarning).
- `pytest tests/test_3g4_package.py test_3g5_independent.py
  test_3g_hardening_p1.py test_3g_hardening_p3.py -x -q` → **94
  passed in 369.00s** (exit 0).
- `python3 -m pytest tests/ -q` (FULL suite) → **979 passed, 0
  failed, 0 skipped in 707.38s** (exit 0; 932 prior + 47 new;
  same 14 pre-existing warnings — urllib3 NotOpenSSLWarning +
  numpy RuntimeWarnings).

## 5. Real PAMAP2 v3 vs v3.1 comparison (bundle granularity)

| use case | v3 selected/cond/blocked/excluded | v3.1 selected/cond/blocked/excluded |
|---|---|---|
| inertial_movement_pretraining | 0/1636/2402/6579 | **136**/1500/2402/6579 |
| human_activity_learning | 0/1021/3017/6579 | 0/1021/3017/6579 |
| action_sequence_learning | 0/1021/3017/6579 | 0/1021/3017/6579 |
| robot_behavior_cloning | 0/0/10617/0 | 0/0/10617/0 |
| contact_aware_manipulation | 0/0/10617/0 | 0/0/10617/0 |

- Groups: 10,617 bundles / 10,617 temporal windows — identical.
- Isolated groups: **0** (clean corpus — every passport has complete
  known identity; isolation is latent-defect hardening proven
  synthetically).
- Multi-device UCs: **every bucket id-set identical** v3↔v3.1.
- Inertial: blocked_retained and excluded id-sets **identical**;
  the only movement is conditional→selected for 136 bundles whose
  gating members are all ADMISSIBLE — the removed association cap
  (association_applies=False). The remaining 1,500 conditional
  bundles have genuinely CONDITIONAL member verdicts.
- Temporal windows: **identical** bucket id-sets for all five use
  cases (tw never applied the association cap; gating sets coincide
  on this corpus).
- G_obs/G_act/candidates: unchanged (28,357 nodes / 25,575 edges /
  15,013 BLOCKED candidates / 0 G_act edges) — scientific evidence
  untouched.

## 6. Output schema changes (v3.1 vs v3)

New/changed fields (additive; v3 artifact untouched):

- member detail: `isolated`, `isolation_reasons`, `member_roles`
- completeness: `contract_errors`, `min_valid_members_required`,
  `qualifying_members`, `n_qualifying_members`, `min_members_met`;
  `member_diagnostics[*]` gains `role`, `eligible`
- bundle member detail: `min_valid_members_required`,
  `association_applies`
- group IDs: well-formed groups keep the identical label format;
  isolated groups use `iso:<fingerprint>` (absent on clean corpus)
- requirement dicts gain `min_valid_members`, `association_applies`

Correction 4 decides which policy version the 3G.4 builder / 3G.5
consumer adopt; they currently consume the frozen v1 artifact.

## 7. Full-suite result

`python3 -m pytest tests/ -q` → **979 passed, 0 failed, 0 skipped,
14 warnings in 707.38s (0:11:47)**, exit 0. 979 = 932 (post-
Correction-3) + 47 new Correction-3A tests. Warnings identical to
prior runs (1 urllib3 NotOpenSSLWarning + 13 numpy RuntimeWarnings —
all pre-existing, none from this change).

## 8. Remaining limitations

- Isolation keys on `segment_id`; passports lacking it fall back to a
  content hash — still deterministic, but two byte-identical
  malformed passports would share an isolated group (duplicate
  detection then applies).
- `association_applies=False` for inertial is a policy judgment
  documented in §2; if reviewers disagree it is a one-field change.
- v3.1 gating assumes `DEVICE_STREAM_REQUIREMENTS` covers the corpus
  device vocabulary; undeclared devices are `unexpected` (reported,
  non-gating) rather than errors.
