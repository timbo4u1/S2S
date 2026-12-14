# S2S Audit Correction 3 — Selection Topology & Completeness Hardening

**Status:** COMPLETE
**Scope:** `milestone_3g/selection.py` (new v3 policy),
`milestone_3g3/runner3g3p4.py` (emit v3 views + manifest),
`tests/test_3g_correction3.py` (new)
**Constraint honored:** v1/v2 selection code frozen; G_obs, evidence
gate, passports, and raw data untouched.

---

## 1. Existing topology defects (verified in code, not just reports)

| # | Defect | Location (pre-fix) |
|---|---|---|
| D1 | `_scope_dims()` mapped missing dims to `"unknown"`; `_temporal_groups_v2` grouped those together → unrelated records could share a "group" | `selection.py:_scope_dims`, `_temporal_groups_v2` |
| D2 | `groups[key][device_id] = passport` — second passport for same device **overwrote** the first; multiple streams per device impossible | `_temporal_groups`, `_temporal_groups_v2` |
| D3 | `USE_CASE_DEVICE_REQUIREMENTS[].required_streams` was one global list for all devices — a stream on device A could satisfy device B's requirement | `USE_CASE_DEVICE_REQUIREMENTS` |
| D4 | `n_samples = {…get("n_samples")…}; window_coverage_ok = len(n_samples) <= 1` — all-missing counts collapse to `{None}` → "consistent" | `_bundle_completeness` |
| D6 | Incomplete mandatory bundle kept worst-of member verdict → could remain CONDITIONAL/ADMISSIBLE | `bundle_views_v2` |
| D7 | No detection of duplicate (device,stream,window) membership or conflicting identity aliases | grouping layer |

## 2. Files/functions inspected

`selection.py` (all), `spec.py` (USE_CASES), `passport.py`,
`harden.py`, `milestone_3g3/obs_graph.py` (`scope_identity`,
`scope_identity_conflicts`, `SCOPE_IDENTITY_DIMS`,
`UNKNOWN_SCOPE_DIM`, `build_g_obs_v2` edge-identity rule),
`action_graph.py`, `runner3g3p4.py`, `runner2.py`,
`milestone_3g4/{builder,consumer}.py`, `milestone_3g5/client.py`,
`tests/test_3g2_passport.py`, `tests/test_3g_hardening_p4.py`,
`tests/test_3g_correction2.py`, plus both correction reports.

Actual PAMAP2 passport inspection: 31,851 passports, exactly three
(device, stream) pairs — hand/chest/ankle × `acc16g+gyro` (~10,617
each); `dataset_version` absent everywhere; `embodiment.type =
"human_wearable"`. Stream identifiers were taken from real passports,
not invented.

## 3. New identity rules (canonical, shared with G_obs)

`selection.py` now imports `obs_graph` and uses the **same**
`scope_identity()` / `scope_identity_conflicts()` /
`SCOPE_IDENTITY_DIMS` / `UNKNOWN_SCOPE_DIM` as authoritative G_obs —
no second implementation to drift.

- Group key: `(dataset_id, dataset_version, session_id,
  participant_id, embodiment_id, window_index)` — device/stream are
  member dims (unchanged from v2 intent).
- Admissibility-eligible identity requires `dataset_id`, `session_id`,
  `participant_id`, `embodiment_id` all **known**; `dataset_version`
  keeps the documented G_obs exemption.
- Any member passport with contradictory identity aliases
  (`scope_identity_conflicts`) marks the whole group ambiguous.
- Groups failing either check are **retained** (nothing discarded)
  with `identity.missing_identity_dims` /
  `conflicting_identity_dims` / `ambiguous_members` and can never
  reach ADMISSIBLE — capped at BLOCKED_NOT_ESTABLISHED.

## 4. Stream-level grouping model

`_temporal_groups_v3` returns `members[(device_id, stream_id)] =
[passports]`:

- every distinct (device, stream) survives — no overwrite;
- multiple passports per key are kept as a list, sorted by
  `segment_id` (deterministic regardless of input order);
- `len > 1` ⇒ `duplicate_or_conflicting` — ambiguous members fail
  closed for required slots and are reported everywhere;
- unknown device/stream members are flagged
  (`unknown_device_or_stream`, `valid_required_member=False`) and can
  never satisfy a required (device, stream) slot.

## 5. Per-device requirement contract

`USE_CASE_DEVICE_REQUIREMENTS_V3` + `DEVICE_STREAM_REQUIREMENTS`:

- `required_devices`: `{hand, chest, ankle}` for the four
  multi-device UCs; `{}` + all-optional for
  `inertial_movement_pretraining`.
- Per device: `required_streams=("acc16g+gyro",)`,
  `optional_streams=()` (real PAMAP2 stream ids).
- Evaluator distinguishes: required/optional/unexpected devices,
  required/optional/unexpected streams, missing streams **per
  device**, duplicate/ambiguous members, invalid coverage.
- `REQUIRED_BUNDLE_DEVICES`/`REQUIRED_BUNDLE_STREAMS` retained as
  derived metadata only.

## 6. Completeness rules (`_bundle_completeness_v3`)

Complete requires ALL of: no missing required devices; every required
`(device, stream)` present exactly once (unambiguous, known
identity); every required member's coverage valid; no coverage
mismatch when `equal_sample_coverage_required`; group identity ok.

`_sample_coverage` per member: `n_samples` must be int (bool
rejected), >0; when `row_start`/`row_end_exclusive` are ints it
additionally requires `row_start >= 0`, `row_end > row_start`,
`n_samples == row_end − row_start`. Missing row bounds →
`row_bounds: "unavailable"`, `row_bounds_valid: None` — distinguished
from validated (`"present"`/`True`), never counted as failure *or*
silent success. Output reports per-member `n_samples`, row spans,
missing/mismatched/ambiguous/invalid members, unexpected streams.

## 7. Verdict aggregation (`_group_verdict_base`)

Order (bundle granularity): association NOT_ASSESSED → BLOCKED;
`requires_synchronization` && assoc≠PASS → BLOCKED; identity not ok
→ BLOCKED with named dims; `multi_device_required` && incomplete →
BLOCKED with named causes; else worst-of member verdicts, capped at
CONDITIONAL while association ≠ PASS.

Temporal windows apply **only** the identity gate over worst-of —
they never claim bundle completeness or synchronization (verified:
single-device window still reaches `selected`).

## 8. Old vs new PAMAP2 results (real data, 31,851 passports)

| Metric | v2 | v3 |
|---|---|---|
| temporal windows | 10,617 | 10,617 |
| bundles | 10,617 | 10,617 |
| groups w/ bad identity | — | 0 |
| duplicate (dev,stream) members | n/a (silent) | 0 found |
| unknown device/stream members | n/a | 0 found |

Verdict buckets **identical for all five use cases** — e.g.
`human_activity_learning`: 1,021 conditional / 3,017 blocked /
6,579 excluded in both. Zero moved bundles.

**Why zero changes (honest):** real PAMAP2 passports have complete
known identity, exactly one stream per device, and uniform
`n_samples=256` with valid row bounds — every latent defect requires
adversarial/malformed input that this corpus does not contain. The
corrections are verified by the 40 synthetic tests; the real-data
regression proves no behavioral drift on well-formed input.

## 9. Tests added — `tests/test_3g_correction3.py` (40 tests)

All 35 required cases covered (identity ×10, multi-stream ×5,
per-device requirements ×5, coverage ×8, verdicts ×7) plus extras
(unknown members retained, worst-of member verdicts, deterministic
order, real-data v2-vs-v3 comparison). Notable: `test_incomplete_
bundle_blocked_not_conditional` asserts the **v2→v3 divergence**
directly (same input: v2 `conditional`, v3 `blocked_retained`).

## 10. Test execution (Python 3.9.6, pytest 8.4.2 — transcripts)

| Suite | Result |
|---|---|
| `test_3g_correction3.py` | **40/40** (28.7s) |
| corr2+2a+p4+3g3+p2+passport+3g2 | **202/202** (124.2s) |
| 3g4+3g5+p1+p3 | **94/94** (516.7s) |
| **Full suite** | `pytest tests/ -q` → **932 passed / 0 failed / 0 skipped** (772.1s = 12m52s; same 14 pre-existing numpy/urllib3 warnings; 932 = 892 prior + 40 new Correction-3 tests) |

## 11. PAMAP2 production re-run

`runner3g3p4.py` re-executed on the real dataset:

```
[3g.3p4] G_obs v2: 28357 nodes, 25575 edges
[3g.3p4] candidates v2: 15013 {'BLOCKED_NOT_ESTABLISHED': 15013};
         G_act v2 edges: 0
```

Unchanged, as required. New artifact `outputs/v4/corpus_views_v3.json`
(330 MB, policy `3g.2.selection.v3`); `corpus_views_v2.json`
regenerated byte-stable under frozen v2 semantics; manifest records
`selection_policy_version: 3g.2.selection.v3` +
`selection_policy_version_legacy_v2` + `views_v3` hash.

## 12. Downstream compatibility

- 3G.4 builder/consumer and 3G.5 client consume the **frozen**
  `outputs/v2/corpus_views_v2.json` (policy `3g.2.selection.v1`) —
  untouched; 94/94 package/consumer tests pass.
- `device_window_views`, `temporal_window_views_v2`,
  `bundle_views_v2`, `build_corpus_views{,_v2}` unchanged — p4's 15
  v2 bundle tests still pass.
- v3 is additive: new `*_v3` functions + `POLICY_VERSION_V3`
  (`3g.2.selection.v3`); no schema fields removed or renamed.
- `corpus_views_v3.json` member detail uses `device/stream` labels
  and nested `completeness`/`identity` blocks — new keys only.

## 13. Remaining limitations

- `dataset_version` grouping still splits groups by version string;
  the exemption applies to admissibility, not grouping (G_obs parity).
- Unexpected streams/devices are reported but non-blocking by design
  (extra evidence cannot invalidate required evidence); declared
  `optional_streams` are currently empty for all devices — a future
  corpus with real optional streams should declare them.
- `equal_sample_coverage_required` is True for all multi-device UCs
  (uniform 256-sample window geometry); a use case legitimately
  needing heterogeneous window sizes would need a profile flag.
- Temporal-window verdicts intentionally do NOT apply bundle
  completeness/synchronization gates — by design; bundle granularity
  is where those requirements live.
- selection.py now imports `milestone_3g3.obs_graph` (previously
  standalone) — accepted per the shared-canonical-helper
  requirement; obs_graph has no heavy deps (no numpy) and no import
  cycle exists.

## 14. Git state

Before/after: `feat/cross-embodiment-mmfit-3f2b` @ `07bf577f`.
Porcelain **92 → 93** (new `tests/test_3g_correction3.py`; report +
selection.py live inside the already-untracked `milestone_3g/`
directory entry). Sole tracked mod still the readiness matrix.
Regenerated `outputs/v4/*` untracked. No staging/commits/pushes.
