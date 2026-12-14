# Milestone 3E.3 — DROID and ALOHA Cross-Dataset Validation

Cross-dataset validation milestone. No adapter, engine, schema, or threshold changes. No downloads. No staging or commits.

## Frozen infrastructure (verified, not assumed)

| Module | SHA-256 (prefix) |
|---|---|
| `evidence_contract.py` (contract **1.3.0**) | `cbc0e93e…` |
| `generic_checks.py` | `9cc909e1…` |
| `assessment.py` | `8663def2…` |
| `quality_schema.py` | `2374fd94…` |
| `droid_adapter.py` | `351cf2ef…` |
| `aloha_adapter.py` | `ca1e48ad…` |

Both datasets use the identical generic engine (`milestone_3d/assessment.py` + `generic_checks.py`) and contract v1.3.0. The 3E.2.1 fixes were verified in current code and tests (strict input validation, camera acquisition separation, explicit NOT_ASSESSED camera finding, portable provenance), not assumed from reports.

## Populations reproduced

- **DROID**: 100 episodes — PASS=76, WARNING=4, RAW_UNAVAILABLE=20, FAIL=0; 80 valid HDF5, 20 RAW_UNAVAILABLE, 80 verified pairs, 20 unresolved; all 8 warning findings retained.
- **ALOHA**: 85 episodes, 127,500 rows, 14-dim state/effort/action; PASS=85 (supported checks only — see qualification below).

## Diagnostic applicability matrix

See `milestone_3e3/cross_dataset_diagnostic_matrix.json`. Summary:

| Diagnostic | DROID | ALOHA | Class |
|---|---|---|---|
| CONTAINER_INTEGRITY | assessed (80P/20NA) | assessed (85P) | shared |
| NUMERIC_FINITE | assessed | assessed | shared |
| SCHEMA_DIMENSIONS | assessed | assessed | shared (descriptor-driven, topology-independent) |
| STATE_AVAILABILITY | assessed | assessed | shared |
| TIMESTAMP_DOMAIN_INTEGRITY | assessed (560 findings) | assessed (85) | shared, per-domain |
| SEQUENCE_LENGTH_COMPATIBILITY | assessed (DROID 0/+1 policy) | NOT_APPLICABLE | dataset-specific policy |
| CAMERA_TIMESTAMP_INTEGRITY | assessed (958P/2W) | explicit NOT_ASSESSED ×85 | DROID has camera clocks; ALOHA has none mapped |
| SAMPLING_INTERVAL | descriptive NOT_ASSESSED | descriptive NOT_ASSESSED | shared, no threshold |
| JOINT_CARTESIAN_CONTINUITY | NOT_ASSESSED | NOT_APPLICABLE | needs Cartesian field |
| JOINT_STATE_SEGMENT_PLATEAU | assessed (77P/5W) | NOT_APPLICABLE | needs joint_positions semantics |

Genuinely comparable diagnostics: container, numeric-finite, schema-dimensions, state-availability, timestamp-domain integrity, sampling-interval description. Dataset-specific: sequence compatibility (DROID correspondence pairs), camera timestamps (DROID camera clocks vs ALOHA unmapped video), plateau (DROID field naming). No policy was forced identical.

## Topology independence

- DROID: 7-dim single arm, HDF5+RLDS dual modality, verified correspondence.
- ALOHA: 14-dim dual arm, single parquet modality, no correspondence.
- Synthetic third fixture (5-dim `arm_state`/`arm_goal`, `joint_bus/monotonic` clock, `synthetic_bus` modality): validates and assesses PASS through the same engine; a (30,6) array fails schema dimensions against the declared tail=5 — proving descriptor-driven, not hardcoded, dimensionality. No physical thresholds introduced.

## Report semantics verified

- DROID counts and all 8 warning findings preserved exactly.
- ALOHA: camera modalities `RAW_UNAVAILABLE` episode-level (dataset coverage `PARTIAL`/`UNMAPPED` in field semantics); camera timestamp finding explicitly `NOT_ASSESSED`/`ROBOT`/`EPISODE`/no clock_domain; units and action/effort semantics remain `UNKNOWN`.
- **PASS qualification**: ALOHA PASS = supported checks that ran passed; it is not all possible quality dimensions and not certification.
- Round-trip `AssessmentReport.from_json(to_json())` verified for both datasets; evidence refs carry dataset-relative paths + revision-pinned URIs + sha256.

## Consistency experiments (same logical conditions)

Numeric finiteness, descriptor dimensionality, timestamp monotonicity, clock-domain separation, missing-modality handling (ALOHA episode 999 → RAW_UNAVAILABLE), acquisition-state handling, and deterministic serialization all behave identically through the shared engine. Raw diagnostic counts are not compared across differing populations.

## Determinism

Canonical SHA-256 hashes of all 185 serialized reports stored in `cross_dataset_comparison.json` (`canonical_report_sha256`). Reports contain no wall-clock fields; identical inputs produce byte-identical `to_json()`. Re-assessment of the same ALOHA episode produces identical output (tested).

## Architecture independence verified

- `generic_checks.py`, `assessment.py`, `evidence_contract.py` import only `quality_schema`/`numpy`/stdlib — no dataset adapters, no PhysicsEngine.
- Both adapters call the same `assessment.assess_evidence` interface.
- No dataset-specific identifiers in generic check implementations; no score/tier keys (schema forbids them).

## Verification

- Focused suites + cross-dataset tests: **144 passed, 1 warning**
- Full S2S suite: **525 passed, 14 warnings in 140.80s** (`milestone_3e3/test_log.txt`)
- DROID + ALOHA reproductions re-run successfully with identical counts.

## Decision

**CONDITIONAL GO — shared infrastructure works with documented limitations.**

The same unmodified contract v1.3.0 and engine assessed two genuinely different robots (single-arm 7-dim HDF5/RLDS vs dual-arm 14-dim parquet) plus a synthetic third topology. Limitations: ALOHA camera modalities are unassessed (no episode-mapped timestamps), several diagnostics remain dataset-specific or NOT_APPLICABLE by honest semantics, and units/action-effort meaning remain UNKNOWN. This demonstrates cross-dataset *compatibility of the generic interface*, not universal robot support or certification.
