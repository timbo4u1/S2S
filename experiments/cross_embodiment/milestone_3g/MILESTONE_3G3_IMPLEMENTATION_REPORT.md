# Milestone 3G.3 — Observed Sequence and Action Transition Evidence

**Status:** complete. Implements `MILESTONE_3G3_TECHNICAL_PLAN.md`
exactly. No PhysicsEngine runs or modifications; 3G.1/3G.2 outputs
untouched. All graph artifacts link to 3G.2 v2 passport `segment_id`s.

## Core rule upheld

> Chronological adjacency is evidence of ordering, not evidence of
> physical action composability.

`E_obs ⊄ E_act` is enforced structurally: `build_g_act` inserts only
candidates whose verdict is `SUPPORTED`, and no PAMAP2 candidate can
reach that verdict (§4).

## G_obs — Observed Sequence Graph (`obs_graph.py`)

Built per (participant, device) stream — 27 streams — from the 31,851
v2 passports:

| Artifact | Count |
|---|---|
| evidence_segment nodes (assessed windows) | 25,602 |
| gap_node records (invalid-window runs) | 2,755 |
| **total nodes** | **28,357** |
| observed_sequence edges | 25,575 |
| — `ADJACENT_CONTIGUOUS` | 22,829 |
| — `ADJACENT_ACROSS_GAP` | 2,746 |
| gap classes | SHORT 1,815 / MEDIUM 799 / LONG 132 |

- Every edge carries `adjacency_class`, `gap_class`,
  `windows_skipped_between`, `elapsed_timestamp_gap_s`,
  `bridges_gap`, `temporal_continuity` (CONTIGUOUS/LIMITED), and the
  WARNING timestamp-association caveat.
- **Maximum observed gap reproduced exactly: 120.33 s**
  (`subject102:ankle` w01606→w01654, a 47-window invalid run) —
  classified LONG with explicit "not continuously observed motion"
  limitation.
- Gap nodes aggregate each maximal invalid run, carry
  `member_passport_refs`, elapsed duration, and the explicit meaning
  *"missing observation interval; NOT evidence of motion, action, or
  continuity."* A gap node is never an edge and never motion evidence.
- No edge crosses participant/session/device boundaries (verified by
  test on node lookup, not just edge metadata).
- Segment nodes preserve passport ref + version, scope, window
  indices, timestamps, duration, WARNING-grade activity label with
  provenance, physical-validity status, engine-tier reference,
  continuity block, and source artifact sha256.

## Candidate transition registry (`action_graph.py`)

Pre-registered generation policy (`spec3g3.CANDIDATE_GENERATION`):
candidates arise **only** from `ADJACENT_CONTIGUOUS` edges whose both
endpoints carry a recorded label (activity_id ≠ 0). Gap-bridging edges
never generate candidates.

**Result: 15,013 candidates — every one `BLOCKED_NOT_ESTABLISHED`.**

Each candidate records: src/dst passport refs, generation reasons
(`OBSERVED_CONTIGUOUS_ADJACENCY`, plus `ACTIVITY_LABEL_CHANGE` when
labels differ — a generation reason, never transition evidence),
temporal relationship, scope, label evidence marked
`protocol_annotation_warning`, all four mandatory conditions
(`preconditions`, `end_conditions`, `context`, `outcome`) =
`NOT_ASSESSED` with `no_evidence_source_in_pamap2` refs, verdict,
reason codes (`CAND:…`, `COND:ALL_NOT_ASSESSED`, `GEN:…`), limitations.

## G_act — Supported Action Transition Graph

**Zero edges. `n_candidates_assessed = 15,013`, all
BLOCKED_NOT_ESTABLISHED.** This is the required PAMAP2 result: the
dataset contains no object-state, contact, phase-boundary,
precondition, or outcome evidence, so every mandatory condition is
NOT_ASSESSED and no candidate can be SUPPORTED. Requirements were not
weakened; blocked candidates remain in the registry, not the graph.

## Semantic limitations preserved

activityID retained as WARNING-grade protocol annotation only. No
object identity/state, contact events, action intent, physical
preconditions, successful outcomes, or robot equivalence inferred or
claimed anywhere in the artifacts.

## Sensor topology

Single-device sequences are the only sequence substrate built.
Temporal-window and multi-device bundle scopes from 3G.2 remain
distinct views; no synchronized multi-device sequence was constructed
(association stays WARNING; 0 ADMISSIBLE bundles unchanged).

## Outputs (`outputs/v3/`)

- `observed_sequence_nodes_v1.jsonl.gz` — 28,357 nodes
- `observed_sequence_edges_v1.jsonl.gz` — 25,575 edges
- `observed_sequence_graph_v1.json` — graph metadata/summary
- `action_transition_candidates_v1.jsonl.gz` — 15,013 candidates
- `action_transition_graph_v1.json` — G_act (0 edges + counts)
- `gap_discontinuity_report_v1.json`,
  `transition_status_report_v1.json`
- `reproducibility_manifest_v3.json` — input v2 sha256s + output sha256s

## Tests — `tests/test_3g3_graphs.py` (15 tests, all pass)

Deterministic construction; node/edge provenance and passport
resolution; participant/session/device isolation; chronological
ordering; gap classification incl. the 120.33 s LONG case; GAP_NODE
missingness semantics; no silent bridging (every gap edge carries
`bridges_gap`+metrics+LIMITED); label provenance; candidate generation
restricted to contiguous labeled edges; **negative tests proving
adjacency alone cannot produce SUPPORTED** (verdict precedence unit
tests incl. all-PASS→SUPPORTED only when conditions genuinely PASS);
zero supported edges under the PAMAP2 profile; artifact reconciliation.

Focused+related: **52/52 pass** (3g + 3g2 + 3g3). Full suite:
**648 collected, 647 passed, 1 failed** (217 s) — sole failure the
known timing-sensitive `test_sensor_freeze.py::test_latency_budget`
(7.29 ms vs 5 ms; unrelated, not weakened).

## What 3G.3 establishes / does not establish

Establishes: a complete, deterministic, traceable observed-chronology
layer over all PAMAP2 evidence — every assessed window ordered, every
invalid interval explicit, every gap classified — plus an audited
candidate registry proving that chronological adjacency generates
15,013 *assessable* transition candidates, none of which can be
supported under current evidence.

Does not establish: any supported action transition, action
composability, semantic action identity, or cross-embodiment
correspondence. Level-3/4 compositional readiness remains
NOT_ASSESSED, as designed.

## Working tree

Initial: 82 porcelain entries (1 tracked modification = readiness
matrix; rest untracked milestone trees). Final: same plus new
`milestone_3g3/` files, `outputs/v3/`, `tests/test_3g3_graphs.py`,
this report. No staging, commits, pushes, or PRs.
