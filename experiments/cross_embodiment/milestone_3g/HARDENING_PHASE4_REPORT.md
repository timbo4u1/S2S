# S2S Hardening — Phase 4 Report: Evidence-Backed Action Transitions and Topology Integrity

Scope: Phase 4 only. Phases 1–3 preserved. No PhysicsEngine changes, no new
datasets, no Git actions. All v3 and earlier outputs are untouched; the new
hardened representation lives exclusively under `milestone_3g/outputs/v4/`
with graph spec `3g.3.2` / evidence spec `3g.3.2/evidence_v1` /
selection policy `3g.2.selection.v2`.

## 1. Files changed

New:
- `milestone_3g/milestone_3g3/evidence.py` — evidence-record contract,
  reference resolution, integrity gate, conservative status combination.
- `milestone_3g/milestone_3g3/runner3g3p4.py` — v4 artifact generator
  (writes only `outputs/v4/`).
- `milestone_3g/outputs/v4/` — 8 artifacts + hash-pinned
  `reproducibility_manifest_v4.json`.
- `tests/test_3g_hardening_p4.py` — 28 tests (adversarial, positive
  synthetic, scope/bundle, regression).

Modified (additive only; v1/v3 paths unchanged):
- `milestone_3g/milestone_3g3/action_graph.py` — `build_candidates_v2`,
  `build_g_act_v2`.
- `milestone_3g/milestone_3g3/obs_graph.py` — `build_g_obs_v2` (7-dim
  identity grouping).
- `milestone_3g/milestone_3g3/selection.py` — `POLICY_VERSION_V2`,
  `_temporal_groups_v2`, `_bundle_completeness`,
  `temporal_window_views_v2`, `bundle_views_v2`.

## 2. Evidence-reference contract (requirement B)

Every supporting reference must resolve to a record satisfying all of:

- stable `evidence_id` present and unique in the store;
- `record_kind`/`schema` recognised (`evidence_record_v1` family);
- `content_sha256` verifies over the canonical record body (tamper →
  `INTEGRITY_FAILED`, distinct from any physical verdict);
- `source.artifact` + `source.sha256` identify a verified source
  (where a verifier is supplied, it must pass);
- `scope` matches the candidate's dataset/session/participant (and
  dataset_version/device when declared), under canonical key
  normalisation (`dataset`↔`dataset_id`, etc.);
- `applies_to` covers the specific source action, target action, and
  segment/transition scope;
- `status` ∈ {PASS, WARNING, NOT_ASSESSED, REJECTED} and is *applicable*
  to the declared condition kind.

An empty reference list never supports a condition. A status string
alone (no resolvable record) contributes nothing — `PASS` in a profile
without validated records yields `NOT_ASSESSED`, never `SUPPORTED`.

## 3. Transition verdict rules (requirements A, 3)

`assess_condition` implements the conservative combination:

| declared profile | validated evidence | effective |
|---|---|---|
| any | REJECTED | REJECTED → INADMISSIBLE |
| mandatory, no valid refs / NOT_ASSESSED | — | NOT_ASSESSED → BLOCKED_NOT_ESTABLISHED |
| PASS-permitted | WARNING | WARNING → CONDITIONAL |
| PASS-permitted | all PASS | PASS → eligible for SUPPORTED |

Integrity failures (bad hash, missing record, wrong scope) are recorded
as `evidence_integrity: FAILED` and count as *unvalidated* evidence —
they produce BLOCKED_NOT_ESTABLISHED, **not** a fabricated physical
REJECTED/INADMISSIBLE. Only a record that itself validates and reports
REJECTED yields INADMISSIBLE.

Verdicts preserved: SUPPORTED / CONDITIONAL (policy-permitted only) /
BLOCKED_NOT_ESTABLISHED / INADMISSIBLE. `build_g_act_v2` emits edges only
for SUPPORTED; all 15,013 assessed candidates remain in the registry.

## 4. Scope and identity model (requirement C)

v2 grouping key is the full 7-tuple:
`(dataset_id, dataset_version, session_id, participant_id,
embodiment_id, device_id, stream_id)`. Missing dimensions are stored
explicitly as `"unknown"` — never invented, never merged. No edge may
cross dataset, dataset_version, session, participant, device or stream.
Cross-device relationships are only expressible through the typed
bundle/association layer (§5), backed by association evidence.

## 5. Multi-device topology rules (requirement D)

`bundle_views_v2` validates per-use-case required devices/streams:

- Required device/stream presence, window coverage and per-device
  evidence verdicts are checked independently.
- Shared timestamps/window indices alone do **not** establish
  synchronization; `association_status == "WARNING"` caps every bundle
  at CONDITIONAL (or BLOCKED for mandatory-sync-fusion use cases) and
  can never satisfy a mandatory synchronization requirement.
- Optional missing devices do not invalidate single-device use cases —
  completeness is evaluated against the declared profile, not the
  maximal device set.
- Incomplete bundles are retained in the registry with explicit
  `missing_required`/`incomplete_streams` fields; nothing is silently
  promoted.

## 6. Adversarial test results (requirement 7 + E)

`tests/test_3g_hardening_p4.py` — 28 tests, all pass:

- empty references, unresolvable IDs, tampered `content_sha256`,
  wrong dataset/session/participant/device scope, foreign-participant
  records, NOT_ASSESSED and REJECTED evidence statuses, each of the
  four mandatory conditions missing in turn, and "declared PASS with
  absent record" — all yield non-SUPPORTED verdicts (BLOCKED or
  INADMISSIBLE as appropriate), and none can produce a G_act edge.
- Integrity-failure tests confirm corrupted/mis-scoped records are
  classified as validation failures, not physical REJECTED.
- Status-only evidence (PASS string, no record) cannot support.

## 7. Positive synthetic transition test

A fully evidenced synthetic candidate — four conditions each backed by
a validated PASS record with correct scope, source hash, segment and
transition applicability — reaches SUPPORTED and produces exactly one
G_act edge in the synthetic fixture. No PAMAP2 or robotics claims were
invented; the fixture is explicitly synthetic.

## 8. Historical preservation

- `outputs/v3/` (G_obs v3, candidates v1, G_act v3), `outputs/v2/`,
  `outputs/passports.jsonl.gz`, the 3G.4 package and all 3G.5
  conformance artifacts: untouched (v3 dir mtime unchanged; v4 is a
  new directory only).
- PAMAP2 result preserved honestly: all 15,013 candidates remain
  BLOCKED_NOT_ESTABLISHED (all four conditions NOT_ASSESSED — no
  precondition/end/context/outcome evidence exists for PAMAP2),
  `g_act_n_edges: 0`. The graph was **not** forced non-empty.
- Candidate count identical to v3 (15,013); G_obs v2 node/edge sets
  verified identical to v3 for this single-dataset corpus (expected —
  the 7-tuple collapses to one group per (participant, device, stream)
  here; the hardening matters for multi-dataset corpora).

## 9. Regression results

Full 3G suite re-run: **192/192 pass**

- test_3g_passport 19, test_3g2_passport 18, test_3g3_graphs 15,
  test_3g4_package 22, test_3g5_independent 8,
  test_3g_hardening_p1 15, p2 18, p3 49, p4 28.

## 10. Remaining limitations

- Evidence records are validated structurally and by hash/scope; there
  is no external attestation chain — a well-formed fabricated record
  with a self-consistent hash would pass. Mitigation is procedural
  (evidence store provenance), not cryptographic.
- `dataset_version`/`embodiment_id`/`stream_id` are `"unknown"` for
  current passports; cross-version compatibility mapping is not yet
  defined (explicitly out of scope).
- Bundle synchronization still relies on declared association evidence;
  sample-exact multi-device alignment is not claimed anywhere.
- v4 artifacts are new files; 3G.4/3G.5 package consumers do not yet
  consume v4 graphs (no contract change was made — Phase 3 contract
  remains `3g.4.1`).

Git: 90 porcelain entries (was 89 — new v4/test/report files only);
only tracked modification remains the pre-existing readiness matrix.
No staging, commits, pushes or PRs.
