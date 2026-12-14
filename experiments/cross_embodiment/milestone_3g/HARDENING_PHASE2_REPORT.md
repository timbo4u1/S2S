# S2S Hardening — Phase 2 Report: Temporal and Source-Index Integrity

Scope: Priority-2 audit findings (source-row provenance, timestamp
integrity, graph continuity). Phases 3–4 not started. Branch
`feat/cross-embodiment-mmfit-3f2b` @ `07bf577fa`; no Git actions.

## 1. Files modified / created

- `milestone_3g/pamap2.py` — `DroppedRow`, `source_row_indices`,
  `n_source_rows`, `dropped_rows`, `source_id`; drop-reason
  accounting (blank_line / wrong_field_count / non_numeric);
  extended `timestamp_audit` (duplicate vs reversal split, p0.1/p99/
  p99.9, >2x/>5x-median counts, max-gap location in both index
  bases, quantization); new `window_source_rows()`.
- `milestone_3g/passport.py` — segment gains `row_index_basis:
  "parsed_row_index"` plus `source_row_start`,
  `source_row_end_inclusive`, `source_row_span`,
  `dropped_rows_inside_span`, `consecutive_source_rows`; source
  block gains `source_id`, `n_source_rows`.
- `milestone_3g/temporal_audit.py` — **new**: full interval-distribution
  analysis + window-level assessment + proposed threshold constants.
- `milestone_3g/dimensions.py` — `dim_temporal` now inspects EVERY
  interval (duplicates, reversals, sub-/off-nominal, long gaps,
  source-row continuity) instead of median-only; reports
  `assessment_version: "phase2.interval_audit"`.
- `milestone_3g/milestone_3g3/obs_graph.py` — new
  `observed_edge_hardened` / `build_g_obs_hardened` (spec label
  `3g.3.1-phase2`). `build_g_obs` (v3 semantics) is unchanged.
- `milestone_3g/runner.py` — manifest subject entries gain
  `source_id`, `n_source_rows`, `drop_reasons` (future runs only).
- `milestone_3g/phase2_impact.py` — **new** read-only impact analyzer.
- `milestone_3g/outputs/phase2/impact_analysis.json` — **new**
  versioned analysis artifact (no historical output touched).
- `tests/test_3g_hardening_p2.py` — **new**, 18 tests.

## 2. Source-row mapping design

- `source_row_index`: 0-based ordinal of each record line in the
  original file, assigned **before** filtering; every line counts
  (valid, blank, malformed).
- `parsed_row_index`: position in the filtered numpy arrays —
  explicitly labelled `row_index_basis: "parsed_row_index"` in every
  new passport segment; it is never presented as a source-row
  reference.
- `source_row_indices[i]` maps parsed row `i` → `source_row_index`.
- `window_source_rows(sd, s, e)` returns the inclusive source-row
  span, span size, parsed count, dropped-inside count and
  `consecutive_source_rows`.
- Stable source/session identity: `source_id = "pamap2:<subject>"`;
  dataset/session/participant/device remain distinct fields
  (`scope.dataset`, `scope.session="protocol"`,
  `scope.participant`, `scope.device`).

## 3. Malformed-row accounting

`load_subject` now records every dropped line as `DroppedRow(
source_row_index, reason, n_fields)` with reasons `blank_line`,
`wrong_field_count`, `non_numeric`. `timestamp_audit.
source_row_provenance` summarizes counts per reason.

**Measured on real data:** the entire 9-subject corpus contains
exactly **one** dropped record — subject101.dat source_row_index
223,187 (the final line, `wrong_field_count`). All other subjects:
0 drops. `n_source_rows = n_rows_valid + n_dropped` holds for every
subject.

## 4. Timestamp distribution and interval analysis

`temporal_audit.analyze_intervals` measured every inter-sample
interval (~3.1 M intervals total):

| subject | n_valid | med dt | min dt | max dt | dup | rev | >band | >0.05 s |
|---|---|---|---|---|---|---|---|---|
| 101–109 (all) | 3,100,403 | 0.010000 s | ≥0.0099999999998 | ≤0.0100000000003 | 0 | 0 | 0 | 0 |

- **Zero** duplicates, reversals, sub-nominal, off-nominal or long
  intervals anywhere in the corpus. Timestamps are quantized to
  ~1e-13 s around exactly 0.01 s — far inside any justified jitter
  band. The merged-timeline caveat (per-IMU real rates differ <0.4%)
  remains the binding limitation, not interval regularity.
- Source-row gaps with continuous timestamps: only the single
  subject101 trailing drop, which lies **beyond the last complete
  window** — no assessed window contains a dropped row.
- Timestamp gaps with consecutive source indices: none exist.

## 5. Proposed timing thresholds and justification

`temporal_audit` constants (documented, not silently applied to
history):

| Parameter | Value | Justification |
|---|---|---|
| nominal dt | 0.010 s | official PAMAP2 ~100 Hz spec |
| jitter band | ±25 % → [0.0075, 0.0125] s | covers documented <0.4 % per-device rate spread + timestamp quantization with >60× margin |
| long gap | > 0.05 s (5× nominal) | an order of magnitude above jitter, far below window scale |
| duplicates / reversals | any dt ≤ 0 | non-physical on a monotone acquisition timeline |

Sensitivity: the observed corpus spread is ~4e-13 s; **any** band
wider than ±0.1 % yields identical classifications on this data.

## 6. Historical verdict impact analysis

`phase2_impact.py` recomputed both layers against the historical
v2 passports and v3 edge classes (fast-parse verified against
recorded row counts for all 9 subjects; full-parser fallback armed):

- **Temporal status flips: 0** — every window's new
  `phase2.interval_audit` status equals its historical v2 status
  (PASS where PASS, WARNING where WARNING).
- **Edge reclassifications: 0** — hardened classifier reproduces
  exactly `ADJACENT_CONTIGUOUS: 22,829` / `ADJACENT_ACROSS_GAP:
  2,746`; zero `SOURCE_ROW_DISCONTINUITY`, `BOUNDARY_TIMING_ANOMALY`
  or `ENDPOINT_ANOMALIES` downgrades.
- Reason: the corpus has no in-window timestamp anomalies and no
  in-window dropped rows, so the stricter rules confirm — rather
  than change — the historical results.

**Stop condition not triggered:** no historical evidence status
would change, so no regeneration is required or performed. Versioned
regeneration (passport schema bump + `build_g_obs_hardened` runner)
remains available but awaits explicit authorization.

## 7. Graph-continuity changes

`observed_edge_hardened` now requires, for `ADJACENT_CONTIGUOUS`:
no skipped invalid windows **AND** consecutive original source rows
**AND** boundary interval within the jitter band **AND** zero
endpoint temporal anomalies. Otherwise `ADJACENT_ACROSS_GAP` with
reason codes `SOURCE_ROW_DISCONTINUITY`, `BOUNDARY_TIMING_ANOMALY`,
`ENDPOINT_TEMPORAL_ANOMALIES:n`, or `TEMPORAL_EVIDENCE_INCOMPLETE`
when provenance fields are absent — legacy passports can never be
silently contiguous. Chronological ordering is preserved in all
cases; `temporal_continuity` is `CONTIGUOUS` only under the full
rule. Boundary intervals (never covered by per-window diffs) are now
explicitly measured as `boundary_interval_s`.

## 8. Engine-state verification

- PhysicsEngine untouched; `runner.py` still feeds parsed-row
  windows with the same `timestamps_ns` derivation. No reset,
  bridging or contamination introduced — the new fields are
  additive metadata computed outside the engine path.
- Inter-window continuity semantics unchanged (engine still carries
  state across assessed windows; skipped windows don't update it —
  documented in `harden.annotate_continuity`).
- Malformed rows were already excluded pre-engine; source-row
  tracking only makes the exclusion visible.

## 9. Test results

- `tests/test_3g_hardening_p2.py`: **18/18 pass** — stable source-row
  ids, all three drop reasons, original-vs-parsed indices, duplicate/
  reversal/isolated-long-interval/sub-nominal detection, the required
  negative test (10 ms median cannot conceal a 0.5 s gap),
  non-consecutive source rows, timestamp-gap-with-consecutive-rows,
  hardened edge classes (contiguous / source-row gap / boundary
  anomaly / endpoint anomalies / missing evidence / across-gap),
  stream isolation, no chronology→composability promotion.
- Regression: `test_3g_passport` + `test_3g2_passport` +
  `test_3g3_graphs` + `test_3g_hardening_p1` +
  `test_3g_hardening_p2` = **85/85 pass**.

## 10. Historical artifact preservation

- `outputs/v2/passports_v2.jsonl.gz` sha256 still equals the value
  recorded in `reproducibility_manifest_v2.json` — verified.
- All `outputs/v3/*` artifact hashes re-verified against
  `reproducibility_manifest_v3.json` — all match.
- `outputs/passports.jsonl.gz` sha256 =
  `a926c11f…b500de`, identical to the `v1_passports_sha256` input
  hash recorded by the 3G.2 manifest.
- 3G.4 package and 3G.5 outputs untouched (Phase-1 state preserved).
- `git status --short`: 88 entries (was 87); only tracked
  modification remains the pre-existing readiness matrix.

## 11. Remaining limitations

- The corrected temporal assessment is implemented but **not
  applied** to historical passports — v2/v3 artifacts retain their
  original (median-based) temporal details. A versioned regeneration
  requires review.
- `build_g_obs_hardened` exists but has no runner/output yet.
- Source-row provenance covers PAMAP2 only; other datasets need
  their own adapters.
- Per-device true sampling rates remain unobservable (merged
  timeline); interval regularity of the merged column does not prove
  per-IMU phase alignment.
- `phase2_impact.py`'s fast parser verifies counts against recorded
  manifests and falls back to the authoritative parser on any
  disagreement; all 9 subjects verified fast.

**Phase 2 complete. Awaiting review before Phase 3.**
