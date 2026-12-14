# S2S Hardening — Phase 3 Report: Consumer and Integration Contract Consistency

Branch `feat/cross-embodiment-mmfit-3f2b` @ `07bf577fa`. Phase 3 only;
Phase 4 not started. No git actions performed.

## 1. Files changed

| File | Change |
|---|---|
| `milestone_3g/milestone_3g4/rowmaps.py` | **new** — deterministic source-row map generation (`3g.4.1/source_row_map_v1`), exact parsed→source mapping, `RowMapError` typed failures, `extract_segment_rows` pure-Python strict-parse extractor |
| `milestone_3g/milestone_3g4/builder.py` | emits `provenance/source_row_maps_v1.json` as hash-pinned manifest artifact #12; contract version `3g.4.1`; counts reconciled against passport `n_rows_valid`/`n_rows_dropped_malformed` (authoritative `pamap2.load_subject` fallback on any disagreement) |
| `milestone_3g/milestone_3g4/consumer.py` | exact schema allowlist (no prefix matching); `_restrictions` → structured policy objects from `gating_dimensions`; `_enforce_verdict` shared gate with literal-`True` ack; new `retrieve_segment` + `_subject_row_map`; stale "NOT verified" note removed on `AVAILABLE_VERIFIED` |
| `milestone_3g/milestone_3g5/client.py` | same contract mirrored with **zero S2S imports**: version allowlist, exact schema allowlist, structured restrictions, literal-`True` ack, self-contained `retrieve_segment` + row-map/extraction logic; `physical_evidence`/`temporal_evidence` output shapes aligned to consumer |
| `milestone_3g/milestone_3g4/PACKAGE_CONTRACT.md | rewritten for `3g.4.1`: ack rule, restriction schema, allowlists, `retrieve_segment` spec, typed error codes |
| `milestone_3g/milestone_3g5/validate.py` | parity comparison extended to **all** published operations (77 ops, semantic equality); new negatives: ack variants, bad schema, unverified retrieve, unavailable/hash-mismatched source, exact retrieval |
| `tests/test_3g_hardening_p3.py` | **new** — 49 tests |
| `tests/test_3g_hardening_p1.py`, `tests/test_3g4_package.py`, `tests/test_3g5_independent.py` | artifact count 11→12, contract version `3g.4.0`→`3g.4.1` assertions |
| `milestone_3g/milestone_3g4/s2s_foundation_package/` | rebuilt: 12 artifacts, `package_contract_version 3g.4.1` |

## 2. Normative acknowledgement rule

`acknowledge_conditional` must be **literal `True`** (`is not True`
rejection — identical semantics in both consumers). Rejected:
`False`, `"true"`, `"True"`, `1`, `0`, `"yes"`, `None`, `{"ack": true}`,
`[true]`, `1.0`, missing. Verified by 20 parametrized tests + validate
negatives.

## 3. Policy-driven restrictions

Restrictions now derive from the **declared use-case policy** — the
mandatory dimension set recorded in each verdict's
`gating_dimensions` — not from every WARNING dimension:

- Mandatory WARNING → structured restriction object under CONDITIONAL.
- Optional WARNING → visible in the evidence record, **no** restriction,
  verdict unaffected (tested: ADMISSIBLE segment with optional-dim
  WARNING returns `restrictions == []`).
- Mandatory NOT_ASSESSED → `BLOCKED_NOT_ESTABLISHED` (denied).
- Mandatory REJECTED → `INADMISSIBLE` (denied).

Restriction object: `{use_case, dimension, status:"WARNING",
scope:"mandatory", reason_codes:[DIM:/REASON: codes], restriction:
<contract text>}` — machine-readable, never prose-only. Both
consumers emit identical objects (parity-verified).

## 4. Version compatibility matrix

| Interface | Allowlist | Behavior |
|---|---|---|
| `package_contract_version` | `3g.4.0`, `3g.4.1` | recognized → proceed; other → `UNSUPPORTED_PACKAGE_VERSION` |
| Artifact schemas (exact match) | `3g.2.0`, `3g.2.selection.v1`, `3g.3.0/{temporal_nodes,temporal_edges,action_transition_candidates,action_transition_graph}_v1`, `report_v1`, `manifest_v2`, `manifest_v3`, `3g.4.0/source_pointers_v1`, `3g.4.1/source_row_map_v1` | prefix matching removed; unknown → `UNSUPPORTED_SCHEMA_VERSION` |

`3g.4.0` packages remain readable; `retrieve_segment` on them returns
`ROW_MAP_MISSING` (tested) — old evidence is never reinterpreted.

## 5. Full parity report

`validate.py` now compares **77 operations** across both consumers —
`use_case_verdict`, `inclusion_status`, `permitted_data`,
`retrieve_segment`, `passport`, `physical_evidence`,
`temporal_evidence`, `observed_neighbors`, `action_transitions`,
`source_pointer`/`resolve_source_pointer`, plus 5 ack variants and
error semantics — by canonicalized semantic equality (excluding only
location-dependent paths and human-readable `note` annotations).
Result: **0 mismatches**. `CONTRACT_COMPARISON.json` and
`PORTABILITY_REPORT.json` regenerated. The client's zero-S2S-import
property is preserved (stdlib only; row-map constants duplicated per
contract).

## 6. Source-row mapping availability (preflight result)

Packaged v2 passports contain only parsed-row bounds
(`row_start`/`row_end_exclusive`, `row_index_basis` absent in the
historical records). Reconstruction is exact and deterministic:
PAMAP2 drops are fully enumerated — only subject101 has one dropped
row (`source_row_index` 223187, `wrong_field_count`, the file's last
line, outside every window). The builder regenerates the mapping from
the raw files and **reconciles counts against the passports'**
`n_rows_valid`/`n_rows_dropped_malformed`; any disagreement triggers
the authoritative `pamap2.load_subject` parser, and unreconcilable
subjects abort the build. Method + per-subject source sha256 are
recorded in the artifact. Original 3G.1/3G.2 outputs untouched.

## 7. Exact segment retrieval

`retrieve_segment(segment_id, use_case, ...)`:

1. `PACKAGE_UNVERIFIED` gate → verdict gate (literal-`True` ack for
   CONDITIONAL; BLOCKED/INADMISSIBLE denied).
2. `row_index_basis` must be `parsed_row_index`; absent basis on
   legacy v2 records is treated as parsed positions **and flagged**
   `row_index_basis_inferred: true` — never silent.
3. Source pointer resolution → full-file sha256 must match
   (`SOURCE_HASH_MISMATCH`/`SOURCE_UNAVAILABLE` otherwise).
4. Parsed bounds → exact `source_row_index` list via the row map
   (no range approximation); strict 54-field parse per needed row.
5. Result: segment/source/dataset/session/participant/device ids,
   `source_row_ids`, `parsed_row_indices`, `sample_count`,
   timestamps, units, passport id, verdict, restrictions,
   `source_sha256`, `package_integrity: VERIFIED`,
   `completeness: COMPLETE` — only when every referenced row was
   recovered, ordered, and count-verified.

Typed `RETRIEVAL_ERROR`s (never partial success): `ROW_BOUNDS`,
`ROW_MAP_MISSING`, `ROW_MAP_MISMATCH`, `SOURCE_ROW_MISSING`,
`SOURCE_ROW_MALFORMED`, `SOURCE_ROW_ORDER_INVALID`,
`SAMPLE_COUNT_MISMATCH`, `TIMESTAMP_ORDER_INVALID`,
`ROW_INDEX_BASIS_UNSUPPORTED`, `SOURCE_UNAVAILABLE` (with
`detail.pointer_status` distinguishing missing vs hash-mismatch vs
unresolvable), `SOURCE_PARSE_ERROR`.

Verified live: `pamap2:subject101:hand:w00009` → 256 samples,
source rows 2304–2559, first timestamp 31.42 s matches raw file line
2304 exactly.

## 8. Negative-test results

- Ack: 10 invalid values × 2 consumers × 2 ops — all `RESTRICTION_REQUIRED`.
- Versions: 7 invalid package versions, 6 invalid schemas — all typed rejects; allowlisted set verified identical across consumers.
- Retrieval: unverified package, unavailable source, hash-mismatched source, out-of-bounds window, truncated source (`SOURCE_ROW_MISSING`), malformed needed row (`SOURCE_ROW_MALFORMED`), non-injective map (`ROW_MAP_MISMATCH`) — all typed errors, zero partial results.
- Cross-subject isolation: retrieval returns only the passport's own participant rows.
- validate.py: 21 negatives all correctly classified.

## 9. Artifact preservation

- 3G.1/3G.2 source outputs byte-identical (hash re-verified in p1/p3 tests).
- 3G.3 v3 graph artifacts unchanged — package copies them; hashes pinned in manifest.
- The package itself was rebuilt in place per Phase-1 builder semantics (verified temp build → atomic publish, `.replaced-N` backup); contract bumped to `3g.4.1` with the row-map artifact added. `3g.4.0` packages remain readable per the allowlist.
- `git status --short`: 88 entries at phase start → 89 at end (new test file, rowmaps.py, report, regenerated reports); only tracked modification remains the pre-existing readiness matrix. No staging/commits.

## 10. Known limitations

- `samples[].values` carries all 54 columns per row (exact but verbose); consumers needing only acc16g/gyro can slice by the published column map.
- `row_index_basis_inferred` flags legacy records; future passports (Phase-2 schema) carry explicit `source_row_*` fields and would not need inference.
- Row-map coverage is PAMAP2-specific; other datasets would need their own map schema version.
- Retrieval streams the needed source rows but still scans the file up to the last wanted row — O(file prefix), not O(segment).
- `permitted_data` still resolves pointers rather than returning data — by design; `retrieve_segment` is the data operation.

**Stopping — Phase 3 complete, awaiting review before Phase 4.**
