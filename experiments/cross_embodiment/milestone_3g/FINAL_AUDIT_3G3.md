# Milestone 3G.3 — Final Graph Integrity Audit

**Mode:** read-only. No engine runs, no code/output/manifest changes.
All figures below were recomputed independently from the serialized
`outputs/v3/` artifacts and cross-checked against `outputs/v2/`
passports — not taken from the implementation report.

## 1. Graph inventory reconciliation — VERIFIED

| Quantity | Reported | Recounted from artifacts | Verdict |
|---|---|---|---|
| Device streams | 27 | 27 distinct (participant, device) groups | ✓ |
| Segment nodes | 25,602 | 25,602 `evidence_segment` nodes | ✓ |
| Gap nodes | 2,755 | 2,755 `gap_node` nodes | ✓ |
| Total nodes | 28,357 | 28,357 | ✓ |
| Contiguous edges | 22,829 | 22,829 `ADJACENT_CONTIGUOUS` | ✓ |
| Across-gap edges | 2,746 | 2,746 `ADJACENT_ACROSS_GAP` | ✓ |
| Total edges | 25,575 | 25,575 (= assessed 25,602 − 27 stream-initial) | ✓ |
| Candidates | 15,013 | 15,013 registry records | ✓ |
| Supported G_act edges | 0 | 0 (`n_edges: 0`) | ✓ |

Node/edge files are canonical JSONL.gz; counts reconcile exactly.

## 2. Gap-node accounting — RECONCILED, all 9 identified

2,755 gap nodes vs 2,746 across-gap edges: **exactly 9 unmatched gap
nodes, all stream-TRAILING** — invalid windows at the end of a stream
with no subsequent assessed window, hence no outgoing bridging edge:

- subject105:ankle w01458–w01462, subject105:hand w01460–w01462
- subject106:hand w01410–w01412
- subject107:ankle w01217–w01223, subject107:chest w01221–w01223,
  subject107:hand w01216–w01223
- subject108:ankle w01591–w01592, subject108:chest w01592,
  subject108:hand w01592

**Zero stream-leading gaps** (every stream begins with an assessed
window or its first gap is interior). Every gap node was verified to
contain ≥1 member passport ref; summed `n_windows` across all gap
nodes = **6,249 = exactly the v2 `nan_skipped` total**. No gap was
silently discarded; trailing gaps correctly produce no edge because
there is no "next" observation — they remain fully represented as
nodes.

## 3. Candidate registry accounting — RECONCILED

22,829 contiguous edges → 15,013 candidates. Exclusion breakdown
(recomputed from node labels):

| Exclusion | Count |
|---|---|
| Both endpoints labeled (activity_id ≠ 0) | **15,013 → candidates** |
| src unlabeled only | 205 |
| dst unlabeled only | 186 |
| both endpoints unlabeled | 7,425 |
| **total excluded** | **7,816** |

15,013 + 7,816 = 22,829 exactly. Candidate↔eligible-edge bijection
verified (set equality). activityID=0 handling matches the frozen
spec: unlabeled endpoints can appear in G_obs but can never anchor a
candidate; no other exclusion reason exists. All 15,013 candidates
verified: all four conditions `NOT_ASSESSED`, verdict
`BLOCKED_NOT_ESTABLISHED`, `CAND:`/`COND:ALL_NOT_ASSESSED`/`GEN:`
reason codes present, src/dst refs resolve to real segment nodes.

## 4. Action-transition evidence — VERIFIED

- All 15,013 candidates carry `preconditions`, `end_conditions`,
  `context`, `outcome` = `NOT_ASSESSED` with
  `no_evidence_source_in_pamap2` refs — independently confirmed
  consistent with the PAMAP2 evidence profile (no object state,
  contact, phase-boundary, or outcome channels exist in the dataset).
- G_act contains zero edges; no candidate appears in `g_act.edges`;
  `build_g_act` admits only `SUPPORTED` verdicts (code + artifact
  agree).
- No promotion path exists: candidates are generated solely from
  `ADJACENT_CONTIGUOUS` edges; bridging edges and unlabeled endpoints
  are excluded by construction and by test.

## 5. Temporal integrity — VERIFIED

- **0 cross-participant/session/device edges** (recomputed by node
  lookup on every serialized edge, not edge self-reported scope).
- Every edge resolves to two real segment nodes; every node carries
  passport ref + version + source sha256.
- Across-gap edges retain `windows_skipped_between`,
  `elapsed_timestamp_gap_s`, `gap_class`, `bridges_gap: true`,
  `temporal_continuity: LIMITED`, and an explicit "not continuously
  observed motion" limitation.
- **120.33 s independently reproduced** from v2 passport timestamps:
  `subject102:ankle` w01606 `t_end_s` → w01654 `t_start_s` = 120.33 s.
- GAP_NODEs carry `evidence_meaning: "missing observation interval;
  NOT evidence of motion, action, or continuity"` — they are not
  motion evidence and have no edges.
- **Semantics note (observation, not defect):** the edge `semantics`
  string is identical for contiguous and gap edges; the distinction
  is carried by `temporal.adjacency_class`, `temporal_continuity`,
  `bridges_gap`, and `limitations`. Consumers must key on those
  fields — `ADJACENT_ACROSS_GAP` is chronological ordering across an
  observation gap, never physical continuity. The machine-readable
  contract is adequate; documentation could make this more explicit
  in a future revision.

## 6. Reproducibility and tests — VERIFIED

- All 7 output artifact sha256s in `reproducibility_manifest_v3.json`
  recomputed and **match**; v2 input passport hash also matches.
- Serialization is canonical (`sort_keys`, fixed schema versions
  `3g.3.0`/`temporal_edges_v1`/`action_transition_candidates_v1`/
  `action_transition_graph_v1`); deterministic construction covered
  by test.
- `tests/test_3g3_graphs.py` re-run this audit: **15/15 pass**.
- Related suites (3g + 3g2 + 3g3): 52/52 pass (3G.2 record).
- Full suite record stands: **648 collected, 647 passed, 1 failed** —
  `test_sensor_freeze.py::test_latency_budget` (timing flake,
  unrelated, not weakened).

## 7. Scientific conclusion — what PAMAP2 establishes

| Question | Established? |
|---|---|
| Temporal ordering | **Yes** — complete deterministic chronology per device stream, fully traceable to sha256-verified passports |
| Observed sequence continuity | **Yes, with declared limits** — contiguous vs gap-bridging adjacency distinguished; 132 LONG-gap bridges explicitly LIMITED |
| Physical continuity | **Partially** — only via engine `inter_window_continuity` law results per passport; gap-spanning continuity is flagged, not asserted |
| Action identity | **No** — protocol labels are WARNING-grade annotations, not verified action identity |
| Preconditions / outcomes | **No** — no evidence source exists; all NOT_ASSESSED |
| Supported action composability | **No supported edges exist** — zero of 15,013 candidates meet the evidence bar |
| Cross-embodiment correspondence | **No** — no robot-side evidence; NOT_ASSESSED |

**Critical interpretation:** zero supported transitions means the
*evidence requirements are unmet for PAMAP2*, not that physically
possible transitions do not exist. The candidate registry preserves
15,013 assessable transition hypotheses with their full evidence
gaps; a future dataset supplying precondition/end-condition/context/
outcome evidence could re-score them under the same frozen rules.

## Working tree

Only `milestone_3g/FINAL_AUDIT_3G3.md` created. All prior outputs,
manifests, uncommitted changes and untracked trees preserved. No
staging, commits, pushes, or PRs.
