# Milestone 2A — Human Engine Integration Audit (Read-Only)

Scope: inspect the existing S2S human certification implementation and determine whether its results can be represented in `experiments/cross_embodiment/quality_schema.py` without changing their meaning. No adapter was implemented and no existing file was modified except this report.

## 1. Actual v1.8 result contract

Canonical public producer: `PhysicsEngine.certify()` in `s2s_standard_v1_3/s2s_physics_v1_3.py` (class docstring example at lines 1585-1599; `certify()` at lines 1608-1809). It returns a plain `dict`; there is no dataclass result object.

Secondary human-facing producers:
- `PhysicsEngine.certify_session()` / `PhysicsEngine.session_report()` aggregate per-window timeline state (`s2s_physics_v1_3.py` lines 1812-2105). These are session summaries, not the same contract as one `certify()` result.
- CLI `s2s-standard_v1_3/cli.py` loads CSV, calls `PhysicsEngine().certify(imu)` (line 193), prints tier/score/law lists, and writes a reduced JSON report (lines 198-216).
- REST/streaming APIs (`s2s_api_v1_3.py`, `s2s_stream_certify_v1_3.py`) expose different certificate schemas; they are not the physics-law `certify()` contract and are out of scope for this mapping except as callers.

`certify()` signature inputs: `imu_raw`, `emg_raw`, `ppg_cert`, `emg_cert`, `thermal_cert`, `segment`, `device_id`, `session_id`, `source_type` (default `HIL_BIOLOGICAL`).

Returned fields observed in code:
- Verdict/summary: `status`, `tier`, `tier_scope`, `assessment_status`, `sensor_type`.
- Score: `physical_law_score`, `score_basis`, `scoring_version`.
- Coverage: `laws_checked`, `n_laws_checked`, `laws_assessed`, `n_laws_assessed`, `laws_not_assessed`, `n_laws_not_assessed`, `law_statuses`, `laws_passed`, `laws_failed`.
- Context: `body_segment`, `source_type`, `device_id`, `session_id`, `tool` (`"s2s_physics_v1_9"` in current code), `numpy_enabled`, `issued_at_ns`.
- Detail/provenance: `law_details` (per-law dict plus `status`), `flags`, `physical_constants`.

Per-law semantics are tri-state: `True`→`PASS`, `False`→`FAIL`, `None`/skip/error→`NOT_ASSESSED`; skipped or missing inputs never become `PASS` (lines 1718-1732). `tier` is human-engine-specific (`UNVERIFIED`, `REJECTED`, `GOLD`, `SILVER`, `BRONZE`) and `physical_law_score` is a 0-100 human-law score; neither is a cross-embodiment score.

Law keys actually inserted into `results` (lines 1654-1707): `inter_window_continuity`, `newton_second_law`, `resonance_frequency`, `rigid_body_kinematics`, `jerk_bounds`, `imu_internal_consistency`, `cross_axis_cohesion`, `pointwise_jerk`, `spectral_flatness`, `temporal_autocorrelation`, `sensor_freeze`, `powerline_interference`, `intra_window_splice`, `innovation_kurtosis`, `ballistocardiography`, `joule_heating` — 16 entries when all branches are evaluated.

## 2. Field-mapping specification

Legend: **Loss** = information not representable in shared schema fields; **Preserved** = carried without semantic change.

| v1.8 output | Shared-schema destination | Conversion required | Information loss |
|---|---|---|---|
| `status` (`PASS`/`FAIL`) | `AssessmentReport.acquisition_availability` is **not** equivalent; keep native `status` in `metadata.native_human_certification.status`. Optionally add a `COMMON` check `human_engine_status` only if explicitly requested later. | Do not map to acquisition state. | None if stored verbatim in metadata. |
| `tier` (`GOLD`/`SILVER`/`BRONZE`/`REJECTED`/`UNVERIFIED`) | `AssessmentReport.metadata.native_human_certification.tier` and `metadata.human_engine.tier`. Schema forbids top-level `tier`/`quality_tier`; do not create a shared tier. | Store verbatim; mark as human-engine-specific. | None if metadata retains exact value. |
| `physical_law_score` | `metadata.native_human_certification.physical_law_score`; also `metadata.human_engine.physical_law_score`. | Store verbatim; never feed `summary` or any universal score. | None if stored verbatim. |
| `score_basis`, `scoring_version` | `metadata.native_human_certification.*` | Store verbatim. | None. |
| `assessment_status`, `tier_scope`, `n_laws_checked`, `n_laws_assessed`, `n_laws_not_assessed` | `metadata.native_human_certification.*`; coverage also derivable from `checks` statuses but native counts must be preserved verbatim. | Store verbatim; do not recompute as schema truth. | None. |
| `laws_checked`, `laws_passed`, `laws_failed`, `laws_assessed`, `laws_not_assessed` | Derived cross-check against `checks`; preserve original lists in metadata. | Adapter must assert set equality with `law_details.keys()`; store lists verbatim. | None if assertion passes. |
| `law_statuses` | `CheckResult.status` per law (`PASS`/`FAIL`/`NOT_ASSESSED`) and `metadata.native_human_certification.law_statuses`. | Direct map; `NOT_ASSESSED` requires `not_assessed_reason`. | None. |
| `law_details[k]` | `CheckResult` for law `k`: `observed_value` = detail minus `status`; `reason_code` = `result`/`skip`/`violation`/`status`; `explanation` = `interpretation`/`physical_meaning`/`note`/law; `limitations` = `required`/skip reason when `NOT_ASSESSED`; `evidence_refs` = engine/provenance refs. | JSON-safe conversion only; reject non-JSON-native values rather than silently stringify. | Possible loss only if `law_details` contains non-JSON types or engine-private objects; current inspected details are dicts of scalars/lists/strings. |
| `flags` (`PHYSICS_VIOLATION:*`) | `metadata.native_human_certification.flags`; optionally a `COMMON` report-level check is **not** recommended because flags are derived and redundant. | Store verbatim. | None. |
| `physical_constants` | `metadata.native_human_certification.physical_constants`; `DatasetRecord.provenance` may reference engine version/constants source. | Store verbatim. | None. |
| `body_segment` | `DatasetRecord.provenance.body_segment`, `CheckResult.subject.body_segment`, and/or `metadata.native_human_certification.body_segment`. | Store verbatim. | None. |
| `source_type` (`HIL_BIOLOGICAL` default) | `DatasetRecord.source_type`; also metadata. | Store verbatim. | None for human path; see gap for `ROBOT_SENSOR_MEASURED`. |
| `device_id`, `session_id` | `DatasetRecord.session_id`/`provenance.device_id`; `CheckResult.subject.device_id`/`session_id`. | Store verbatim; if `DatasetRecord.episode_id` is set, check `episode_id` must match (schema rule). | None. |
| `issued_at_ns`, `tool`, `numpy_enabled` | `AssessmentReport.metadata.native_human_certification.*`; `evidence_refs` engine provenance. | Store verbatim. `issued_at_ns` is engine emission wall/monotonic timestamp, not a named sensor clock unless caller declares one. | Clock-domain semantics are not defined by engine; do not invent a clock domain. |
| Input modality presence (`imu_raw`, `emg_raw`, `ppg_cert`, `emg_cert`, `thermal_cert`) | `DatasetRecord.modalities_present/expected`, `AssessmentReport.modality_availability`. | Adapter must receive explicit modality availability from caller or the original certify inputs; result alone does not list raw modalities. | Cannot be recovered from `certify()` result alone; caller must supply. |
| Timestamp/sample references | `CheckResult.subject`/`evidence_refs` only if caller supplies `episode_id`, `session_id`, window/sample locators, and declares clock domains. | No implicit timestamps are copied from `issued_at_ns` into sensor clock domains. | Engine result lacks explicit input window bounds for plain `certify()`; adapters like `lerobot` add `_window_start_frame` but that is adapter-specific. |

### Per-law mapping (all 16)

For every law key `k` in `laws_checked`/`law_details`, create one `CheckResult` with `domain="HUMAN"`, `check_id=k`, native status from `law_statuses[k]`, and the conversion rules above. No law is dropped, merged, or re-scored.

| Law key | Typical detail content | NOT_ASSESSED trigger examples | Mapping note |
|---|---|---|---|
| `inter_window_continuity` | continuity pass/conf/detail | insufficient prior terminal state | Preserve skip/conf fields in `observed_value`/`limitations`. |
| `newton_second_law` | lagged Pearson, delay, dominant EMG channel | `MISSING_IMU_OR_EMG`, insufficient raw data | Requires `imu_raw`+`emg_raw`; modality availability must reflect that. |
| `resonance_frequency` | segment resonance metrics | unsupported/insufficient IMU | `body_segment` must be preserved in subject/provenance. |
| `rigid_body_kinematics` | accel/gyro coupling metrics | missing gyro or insufficient data | Gyro availability affects assessment; keep NOT_ASSESSED. |
| `jerk_bounds` | jerk RMS/P95 metrics | insufficient IMU/segment | Preserve numeric metrics in `observed_value`. |
| `imu_internal_consistency` | accel/gyro variance coupling | missing gyro | Do not infer gyro availability from PASS alone. |
| `cross_axis_cohesion` | axis coherence metrics | insufficient data | Preserve detail metrics. |
| `pointwise_jerk` | pointwise jerk metrics | insufficient data | Preserve detail metrics. |
| `spectral_flatness` | spectral metrics | insufficient data | Preserve detail metrics. |
| `temporal_autocorrelation` | autocorrelation metrics | insufficient data | Preserve detail metrics; used in REJECTED coherence rule. |
| `sensor_freeze` | freeze metrics/flags | insufficient data | Preserve detail metrics. |
| `powerline_interference` | powerline metrics | unsupported sample rate/insufficient data | Preserve skip reason for NOT_ASSESSED. |
| `intra_window_splice` | splice metrics | insufficient data | Preserve detail metrics. |
| `innovation_kurtosis` | kurtosis/innovation metrics | insufficient data | Soft signal; preserve status exactly, do not force schema FAIL semantics. |
| `ballistocardiography` | BCG/PPG coupling metrics | `MISSING_IMU_OR_PPG_CERT` | Optional modality; NOT_ASSESSED must remain NOT_ASSESSED. |
| `joule_heating` | EMG/thermal heating metrics | `MISSING_EMG_OR_THERMAL_CERT` | Optional modality; NOT_ASSESSED must remain NOT_ASSESSED. |

## 3. Mapping gaps and information-loss assessment

1. **Native tier/score have no schema fields.** They can be preserved verbatim in `AssessmentReport.metadata.native_human_certification`, but they are not queryable as first-class schema fields. This is acceptable for Milestone 2A if consumers treat them as opaque native payload. Smallest compatible extension if later needed: an optional `native_result`/`engine_specific` object on `AssessmentReport` — do **not** add a universal score/tier.
2. **Modality availability is not explicit in `certify()` output.** The result exposes assessed/not-assessed laws and skip reasons, but not a clean input-modality inventory. The adapter must accept caller-supplied modality availability or the original input-presence flags; otherwise PARTIAL/RAW_UNAVAILABLE states cannot be assigned faithfully.
3. **Window/episode/sample locators are caller context, not engine output.** Plain `certify()` does not emit dataset/episode/window IDs or sensor clock-domain names. The adapter must require a `DatasetRecord`/locator context and must not fabricate IDs. LeRobot adapter results add `_window_start_frame`, but that is a different wrapper contract.
4. **`source_type=ROBOT_SENSOR_MEASURED` conflict.** `PhysicsEngine` can be reused by robot adapters (e.g., `adapters/lerobot.py` sets `SOURCE_TYPE="ROBOT_SENSOR_MEASURED"`). The shared schema enforces `HUMAN` embodiment → `COMMON|HUMAN` domains only. Mapping such results as `HUMAN` would be misleading; mapping as `ROBOT` would reject `HUMAN` domain checks. Recommendation: restrict this adapter to human certification (`HIL_BIOLOGICAL` or explicitly human-labelled source types) and treat robot-sensor reuse as a separate domain-policy decision.
5. **Non-JSON-native values.** If any `law_details` value is not JSON-serializable (e.g., NumPy scalar/object), strict schema serialization would fail. Adapter should validate JSON-safety and raise rather than silently stringify; no evidence of such values in inspected fixtures, but it must be tested.
6. **Session aggregates are a different contract.** `certify_session()`/`session_report()` produce timeline/session summaries, not per-law `CheckResult`s. This audit maps only single `certify()` results; session reports need a later milestone if required.

## 4. Proposed adapter interface (recommendation only)

Location: `experiments/cross_embodiment/human_certification_adapter.py` (isolated research namespace; avoids production package changes). It must be read-only with respect to the engine: accept an already-produced `certify()` dict and never call `PhysicsEngine`.

Recommended signature:

```python
def human_certify_result_to_assessment(
    result: Dict[str, Any],
    *,
    record: DatasetRecord,
    report_id: str,
    profile_name: str = "s2s_human_physics_v1_9",
    profile_version: str = "1.9",
    adapter_name: str = "human_certification_adapter",
    adapter_version: str = "0.1.0",
    modality_availability: Optional[Dict[str, str]] = None,
    subject: Optional[Dict[str, Any]] = None,
    scope: str = "EPISODE",
    evidence_refs: Optional[List[Dict[str, Any]]] = None,
) -> AssessmentReport:
```

Behavior:
- Require `isinstance(result, dict)` and `record.embodiment == "HUMAN"`; reject `source_type == "ROBOT_SENSOR_MEASURED"` unless a later domain policy is approved.
- Require `set(result["law_details"].keys()) == set(result["laws_checked"])` and `set(result["law_statuses"].keys()) == set(result["laws_checked"])`; fail on mismatch.
- For each law key, build `CheckResult(domain="HUMAN", scope=scope, status=result["law_statuses"][k], not_assessed_reason=...)`.
- For `NOT_ASSESSED`, derive reason from `law_details[k]["skip"]` or `"required"` list; never emit `PASS`.
- Store the complete native result under `metadata["native_human_certification"]` after JSON-safety validation, plus a small `metadata["human_engine"]` summary containing `tier`, `physical_law_score`, `assessment_status`, `tier_scope`, `scoring_version`, `source_type`, `tool`, `issued_at_ns`.
- Use caller-supplied `modality_availability`/`modalities` to populate `DatasetRecord.modalities_present/expected` and `AssessmentReport.modality_availability`; do not infer missing modalities as AVAILABLE.
- Use `subject`/`record` locators for `episode_id`/`session_id`/`device_id`/`body_segment`; if `scope` is `WINDOW`/`SEGMENT`/`SAMPLE`, require complete identifiers through schema validation.
- Do not compute, recompute, or reinterpret tier/score; do not add thresholds; do not call any physics function.

## 5. Parity-test plan

New tests should live in `tests/test_cross_embodiment_human_adapter.py` and reuse existing fixtures rather than inventing engine outputs:

- `tests/test_physics_laws.py` `make_imu()` / `PhysicsEngine().certify(...)` for a normal human IMU result.
- `tests/test_not_assessed.py` `_accel_only()` / empty `certify()` for NOT_ASSESSED coverage.
- `tests/test_sensor_freeze.py`, `tests/test_powerline.py`, `tests/test_law16_innovation_kurtosis.py`, `tests/test_autocorrelation.py` for FAIL/NOT_ASSESSED law statuses.
- `s2s_standard_v1_3/adapters/lerobot.py` results only as negative tests proving `ROBOT_SENSOR_MEASURED` is rejected by the human adapter.

Assertions:
1. `len(report.checks) == result["n_laws_checked"] == len(result["laws_checked"])`.
2. `{c.check_id for c in report.checks} == set(result["laws_checked"]) == set(result["law_details"])`.
3. For every law: `report.checks[i].status == result["law_statuses"][law]` exactly, including `NOT_ASSESSED`.
4. `report.metadata["native_human_certification"]["tier"] == result["tier"]`; same for `physical_law_score`, `assessment_status`, `tier_scope`, `scoring_version`, `flags`, `physical_constants`, `law_details`.
5. `report.summary` status counts equal native `laws_passed`/`laws_failed`/`laws_not_assessed` counts after mapping; no `NOT_ASSESSED` becomes `PASS`.
6. Missing modalities: accel-only/empty-certify fixtures keep gyro/EMG/PPG/thermal-dependent laws `NOT_ASSESSED`; `modality_availability` marks absent inputs `RAW_UNAVAILABLE` or `PARTIAL` as supplied by caller.
7. `AssessmentReport.from_json(report.to_json()).to_dict() == report.to_dict()`; native metadata survives round-trip byte-for-byte after JSON normalization.
8. Forged/stale summary and mutated nested subject/evidence still rejected by existing schema tests.

## 6. Files that would need modification in the subsequent implementation

- New: `experiments/cross_embodiment/human_certification_adapter.py`
- New: `tests/test_cross_embodiment_human_adapter.py`
- Update after implementation: `experiments/cross_embodiment/test_results.log`, `experiments/cross_embodiment/IMPLEMENTATION_REPORT.md` or a new Milestone 2A implementation note.

No production files, `PhysicsEngine`, human certification rules/thresholds, CLI/API, robot adapters, or `quality_schema.py` should need modification for the recommended design.

## 7. GO / NO-GO recommendation

**GO — conditional.** A thin read-only adapter can represent single `PhysicsEngine.certify()` human results in the shared schema while preserving native tier/score in metadata and per-law PASS/FAIL/NOT_ASSESSED exactly, provided the caller supplies record context and modality availability.

**NO-GO** for: `StreamCertifier`/REST certificate schemas (different contract), `certify_session()`/`session_report()` aggregates (different granularity), `source_type="ROBOT_SENSOR_MEASURED"` reuse (embodiment/domain conflict), and any result containing non-JSON-native values (must reject rather than convert).

Compatibility is not claimed until the parity tests above are implemented and pass against real existing fixtures.
