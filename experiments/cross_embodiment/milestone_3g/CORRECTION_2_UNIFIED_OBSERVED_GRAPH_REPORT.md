# S2S Correction 2 — Unified Observed Graph

Scope: unify the Phase-2 hardened temporal-continuity classification
and the Phase-4 identity-aware `build_g_obs_v2` into one authoritative
observed-graph construction path. G_obs remains observed chronology
only — never action-transition evidence. No evidence-gate redesign.

## 1. Original divergence (verified in current code)

Three public construction paths existed in
`milestone_3g/milestone_3g3/obs_graph.py`:

| Path | Grouping | Edge classification |
|---|---|---|
| `build_g_obs` (v1, → v3 artifacts) | (participant, device) | `observed_edge`: `skipped_between == 0` → CONTIGUOUS — window-count adjacency only |
| `build_g_obs_hardened` + `observed_edge_hardened` (Phase 2) | (participant, device) | contiguous requires consecutive `source_row_index` rows + boundary dt within `[DT_MIN_S, DT_MAX_S]` + zero endpoint anomalies |
| `build_g_obs_v2` + `observed_edge_v2` (Phase 4, production) | 7-dim scope identity | **called the WEAK `observed_edge`** — the audit finding: missing source rows could be treated as contiguous |

`phase2_impact.py` was analysis-only; the hardened classifier was
never wired into the Phase-4 path. Downstream: `runner3g3p4.py` →
`outputs/v4/` → `build_candidates_v2`/`build_g_act_v2` (Correction
1/1B/1C/1D evidence gate unchanged).

## 2. Canonical path (implemented)

- `observed_edge_v2` now delegates classification to
  `observed_edge_hardened` — ONE continuity implementation — then
  overlays the 7-dimension `scope_identity` and the v2 spec version.
  v2 edges gain `boundary_interval_s`,
  `boundary_interval_within_jitter`, `source_row_gap_between_windows`,
  `source_rows_consecutive`, `endpoint_temporal_anomalies` and the
  Phase-2 reason codes (`SOURCE_ROW_DISCONTINUITY`,
  `BOUNDARY_TIMING_ANOMALY`, `ENDPOINT_TEMPORAL_ANOMALIES:n`,
  `TEMPORAL_EVIDENCE_INCOMPLETE`).
- `build_g_obs_v2` additionally suppresses edges when EITHER endpoint
  passport has contradictory identity aliases
  (`scope_identity_conflicts`); counted in the new
  `n_edges_suppressed_identity_conflict` field.
- `build_g_obs_hardened`/`observed_edge_hardened` unchanged — already
  canonical. `build_g_obs` (v1) is FROZEN legacy: it reproduces the
  historical v3 artifacts byte-for-byte and is retained only for that
  purpose; it is not the authoritative path. Documented, not silently
  divergent — see §8.

## 3. Temporal rules enforced (reused, not recreated)

From `observed_edge_hardened` + `temporal_audit`:

- Source-row continuity via original `source_row_index`
  (`source_row_start`/`source_row_end_inclusive`); parsed indices are
  never substituted; missing provenance → not contiguous
  (`TEMPORAL_EVIDENCE_INCOMPLETE`).
- Boundary `t_start(dst) − t_end(src)` must lie in
  `[0.0075, 0.0125]` s (documented ±25 % jitter band).
- Endpoint anomaly counts (`n_duplicate`, `n_reversal`,
  `n_sub_nominal`, `n_off_nominal`, `n_long_gap`) must be zero —
  full-interval audit counts, not a median check.
- `skipped_between > 0` → `ADJACENT_ACROSS_GAP` with SHORT/MEDIUM/LONG
  gap class; chronology preserved, contiguity never inferred.

## 4. Identity rules (preserved + alias conflicts)

- 7-dim `scope_identity`; edges require all stream-identity dims
  known (`dataset_version` exempt); unknown dims suppress edges.
- NEW: `scope_identity_conflicts` detects contradictory aliases
  (`participant` vs `participant_id`, `dataset` vs `dataset_id`,
  `session`/`session_id`, `device`/`device_id`, `stream`/`stream_id`,
  `embodiment.type` vs `scope.embodiment`, `dataset_version` pair)
  and suppresses affected edges.
- No edge crosses dataset/session/participant/embodiment/device/
  stream; two records sharing only `"unknown"` are never joined.

## 5. Missing source-row provenance for PAMAP2

The historical v2 passport FILES predate the Phase-2 fields — they
carry no `source_row_*` or per-window anomaly counts (verified:
31,851/31,851 lack `source_row_index_basis`). Rather than modify
historical artifacts, `runner3g3p4._enrich_passports_temporal`
recomputes the evidence IN MEMORY from the raw PAMAP2 sources using
the same functions as the Phase-2 audit
(`pamap2.window_source_rows`, `temporal_audit.assess_window_temporal`)
and injects it into passport COPIES. Unresolvable passports pass
through unenriched → fail closed. Manifest `inputs` records this.

## 6. Contiguous vs gap edges

Unchanged semantics: `skipped_between == 0` AND all temporal
conditions → `ADJACENT_CONTIGUOUS`/`CONTIGUOUS`; otherwise
`ADJACENT_ACROSS_GAP`/`LIMITED` with gap class. Gap nodes unchanged.

## 7. Files changed

- `milestone_3g3/obs_graph.py` — `observed_edge_v2` → hardened
  classifier; `scope_identity_conflicts`; conflict suppression +
  counter; semantics/docstring updates.
- `milestone_3g3/runner3g3p4.py` — `_enrich_passports_temporal`;
  `run(data_dir=None)`; manifest input note.
- `tests/test_3g_correction2.py` — NEW, 27 tests.
- `outputs/v4/*` — regenerated (counts identical).

## 8. Public API compatibility

- `build_g_obs_v2(passports)` signature unchanged; edges gain
  additive temporal fields and may reclassify contiguous→across-gap
  for inputs lacking temporal provenance (fail-closed, intended).
- `observed_edge_v2`, `scope_identity`, `build_g_obs`,
  `build_g_obs_hardened`, `observed_edge_hardened`, `graph_summary`
  signatures unchanged.
- `build_candidates_v2`/`build_g_act_v2` untouched — they consume
  `adjacency_class`/`bridges_gap`, unchanged semantics.
- v1 `build_g_obs` is legacy-frozen (v3 reproduction); documented
  divergence-by-design, not an authoritative path.

## 9. Tests added — `tests/test_3g_correction2.py` (27 tests)

Source-row continuity (5): consecutive→contiguous; missing source row
→gap+`SOURCE_ROW_DISCONTINUITY`; inside-span drop recorded;
parsed-adjacency≠source-contiguity; missing provenance→fail closed.
Temporal (6): duplicate/reversal/off-nominal-both-bands/long-gap
anomalies→gap; median-looking-but-off-nominal counts→gap.
Identity (10): unknown session/participant/embodiment/device/stream
→0 edges; dataset_version exemption; alias conflict→suppressed;
cross-session/participant not joined; known-identity control.
Graph semantics (6): gap class retained, gap≠contiguous, no
cross-session edges, hardened↔v2 classification equivalence,
deterministic rebuild, G_act chronology-alone→0 edges.

## 10. Test results (Python 3.9.6, pytest 8.4.2)

| Suite | Result |
|---|---|
| `tests/test_3g_correction2.py` | **27 passed** |
| `test_3g_hardening_p4 + p2 + test_3g3_graphs` | **118 passed** |
| 3G.4/3G.5 + p1/p3 + passport suites | **131 passed** (12m01s) |
| Full `tests/` suite | **872 passed, 0 failed, 0 skipped** (14m19s; same 14 pre-existing warnings) |

## 11. PAMAP2 before/after

`runner3g3p4.py` re-run with enrichment:

- G_obs nodes **28,357**, edges **25,575**, gap nodes 2,755
- Adjacency: **22,829 ADJACENT_CONTIGUOUS / 2,746 ADJACENT_ACROSS_GAP**
  — IDENTICAL to pre-correction v4 (the Phase-2 audit's "no flips"
  finding confirmed end-to-end)
- `n_edges_suppressed_unknown_identity: 0`,
  `n_edges_suppressed_identity_conflict: 0`
- Candidates **15,013 all BLOCKED_NOT_ESTABLISHED**; G_act edges **0**
- All `reproducibility_manifest_v4.json` hashes verify; edges now
  carry the hardened temporal fields.

## 12. Downstream compatibility

- 3G.4 package / 3G.5 client: consume passports + selection views,
  not G_obs edges — unaffected (regression suites pass).
- `build_candidates_v2`/`build_g_act_v2`: unchanged; candidate count
  identical (15,013).
- Serialized schemas: additive fields only; no version bump needed
  (`graph_spec_version` remains `3g.3.2`; edge semantics strengthened
  under the same spec — documented here).

## 13. Remaining limitations

- v1 `build_g_obs` retains weak classification BY DESIGN for v3
  byte-reproduction; it is not the authoritative path.
- Enrichment depends on raw PAMAP2 availability at
  `spec.DATA_DIR`; without it, edges fail closed (non-contiguous).
- `dataset_version` remains exempt from edge-identity requirements
  (documented exception).
- Evidence adequacy vs payload presence (Correction-1C §7) unchanged.
- SourceVerifier trust boundary (Corrections 1C/1D) untouched.
