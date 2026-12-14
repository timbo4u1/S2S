# Milestone 2C — Human Adapter Parity and Integration Audit

READ-ONLY audit of `experiments/cross_embodiment/human_adapter.py` against real `PhysicsEngine.certify()` output. No implementation, schema, engine, adapter, or existing test file was modified. Only this report was created.

## Decision

**NO-GO — specific corrections required.**

The adapter is architecturally isolated and preserves the native artifact when it accepts a result, but it rejects common real first-window `certify()` results because `inter_window_continuity` can be `NOT_ASSESSED` with an engine explanation (`info="FIRST_WINDOW_INITIALIZED"`) that the adapter does not recognize as an explicit reason. Until that conversion rule is corrected and regression-tested against real engine output, Milestone 2B parity is not demonstrated for non-empty IMU inputs.

## Actual engine fixtures used

Real results were produced by `PhysicsEngine().certify()` from `s2s_standard_v1_3/s2s_physics_v1_3.py`; no manually constructed certification dictionary was used for the integration checks.

Fixtures:
- `empty`: `PhysicsEngine().certify(segment="forearm", device_id="audit-dev", session_id="audit-session")` — no `imu_raw`.
- `accel_only`: real engine call with `imu_raw={"timestamps_ns": ..., "accel": ...}` only, 256 samples @ 100 Hz, no gyro/EMG/PPG/thermal.
- `make_imu`: real engine call with coupled accel+gyro IMU, 300 samples @ 100 Hz, tremor/BCG-like components, no EMG/PPG/thermal.
- `synthetic_bad`: real engine call with high-jerk, decoupled accel+gyro IMU, 100 samples @ 100 Hz.

Caller context supplied to the adapter: `DatasetRecord(embodiment="HUMAN", source_type="HIL_BIOLOGICAL", episode_id="episode-audit", session_id="audit-session", modalities_present=[...], modalities_expected=["imu","emg","ppg","thermal"], clock_domains={"imu_timestamps_ns": {"unit":"ns"}})`, `acquisition_availability`, `modality_availability`, `scope="EPISODE"`, and subject locators.

## Real-engine outcomes

| Fixture | Native tier | Native score | Native status | Assessment status | Adapter result |
|---|---:|---:|---|---|---|
| `empty` | `UNVERIFIED` | `0` | `FAIL` | `UNVERIFIED` | **Accepted** — 16/16 checks, all `NOT_ASSESSED`, JSON round-trip equal |
| `accel_only` | `GOLD` | `80` | `PASS` | `PARTIAL` | **Rejected** — `SchemaValidationError: law 'inter_window_continuity' is NOT_ASSESSED without an explicit reason` |
| `make_imu` | `SILVER` | `68` | `PASS` | `PARTIAL` | **Rejected** — same `inter_window_continuity` reason error |
| `synthetic_bad` | `REJECTED` | `30` | `FAIL` | `PARTIAL` | **Rejected** — same `inter_window_continuity` reason error |

## Complete law comparison

For the only accepted real conversion (`empty`), every expected law appeared exactly once, all statuses were `NOT_ASSESSED`, and each `CheckResult.status` equaled `law_statuses[law]`; `observed_value` equaled `law_details[law]`.

| Law key | Native status (`empty`) | CheckResult status | Parity |
|---|---|---|---|
| `newton_second_law` | `NOT_ASSESSED` | `NOT_ASSESSED` | yes |
| `inter_window_continuity` | `NOT_ASSESSED` | `NOT_ASSESSED` | yes |
| `resonance_frequency` | `NOT_ASSESSED` | `NOT_ASSESSED` | yes |
| `rigid_body_kinematics` | `NOT_ASSESSED` | `NOT_ASSESSED` | yes |
| `jerk_bounds` | `NOT_ASSESSED` | `NOT_ASSESSED` | yes |
| `imu_internal_consistency` | `NOT_ASSESSED` | `NOT_ASSESSED` | yes |
| `cross_axis_cohesion` | `NOT_ASSESSED` | `NOT_ASSESSED` | yes |
| `pointwise_jerk` | `NOT_ASSESSED` | `NOT_ASSESSED` | yes |
| `spectral_flatness` | `NOT_ASSESSED` | `NOT_ASSESSED` | yes |
| `temporal_autocorrelation` | `NOT_ASSESSED` | `NOT_ASSESSED` | yes |
| `sensor_freeze` | `NOT_ASSESSED` | `NOT_ASSESSED` | yes |
| `powerline_interference` | `NOT_ASSESSED` | `NOT_ASSESSED` | yes |
| `intra_window_splice` | `NOT_ASSESSED` | `NOT_ASSESSED` | yes |
| `innovation_kurtosis` | `NOT_ASSESSED` | `NOT_ASSESSED` | yes |
| `ballistocardiography` | `NOT_ASSESSED` | `NOT_ASSESSED` | yes |
| `joule_heating` | `NOT_ASSESSED` | `NOT_ASSESSED` | yes |

For `accel_only`, `make_imu`, and `synthetic_bad`, no `AssessmentReport` was produced, so per-law `CheckResult` parity could not be established. Native statuses for `make_imu` were: PASS = `cross_axis_cohesion`, `imu_internal_consistency`, `intra_window_splice`, `jerk_bounds`, `pointwise_jerk`, `resonance_frequency`, `rigid_body_kinematics`, `sensor_freeze`, `spectral_flatness`; FAIL = `innovation_kurtosis`; NOT_ASSESSED = `ballistocardiography`, `inter_window_continuity`, `joule_heating`, `newton_second_law`, `powerline_interference`. The adapter blocked before conversion because `inter_window_continuity` is `NOT_ASSESSED` with `law_details.inter_window_continuity = {"law":"Inter_Window_Continuity", "equation":"|accel_delta| <= V_max * dt * scale", "physical_meaning":"Human limb cannot teleport between consecutive windows", "info":"FIRST_WINDOW_INITIALIZED", "status":"NOT_ASSESSED"}` — an explicit engine explanation, but not one of the adapter-recognized reason fields.

## Defect detail

`human_adapter.py` validates `NOT_ASSESSED` reasons only from `law_details[...].skip`, `reason`, or `required` (validation at lines 125-130 and `_not_assessed_reason` at lines 147-156). Real `PhysicsEngine.certify()` first-window `inter_window_continuity` uses `info="FIRST_WINDOW_INITIALIZED"` instead. The adapter therefore raises `SchemaValidationError` for valid engine output. This is an adapter conversion defect, not a schema defect and not an engine defect.

Required correction before GO: accept engine-native `NOT_ASSESSED` explanations such as `info` (and audit any other detail fields the engine uses for skipped laws) as the explicit `not_assessed_reason`, without inventing thresholds or changing statuses; add regression coverage using a real first-window `PhysicsEngine.certify(imu_raw=...)` result, not only handcrafted dictionaries.

## Native certification parity

For the accepted `empty` case, `report.metadata["native_human_certification"] == result` for all required native fields: `tier`, `physical_law_score`, `score_basis`, `scoring_version`, `assessment_status`, `tier_scope`, `laws_checked`, `n_laws_checked`, `laws_assessed`, `n_laws_assessed`, `laws_not_assessed`, `n_laws_not_assessed`, `law_statuses`, `laws_passed`, `laws_failed`, `body_segment`, `source_type`, `law_details`, `flags`, `physical_constants`, `device_id`, `session_id`, `tool`, `numpy_enabled`, `issued_at_ns`, `sensor_type`, and `status`.

JSON round-trip: `AssessmentReport.from_json(report.to_json()).to_dict() == report.to_dict()` and `restored.metadata["native_human_certification"] == result` for the accepted case. For rejected cases no report exists, so round-trip parity is moot until the defect is fixed.

## Input and context integrity

- Input dictionaries were compared by deep copy before conversion; the accepted `empty` case left `result` unchanged. Rejected cases fail during validation before report construction and do not mutate the input; the adapter contains no code path that writes to `result`.
- Caller-supplied `DatasetRecord`, `acquisition_availability`, `modality_availability`, `scope`, `subject`, and `evidence_refs` are required inputs; the adapter does not infer modality or acquisition state.
- For the accepted case, checks used `domain="HUMAN"`, `scope="EPISODE"`, subject locators from the caller record/result, and schema validation enforced parent/child episode consistency. Existing schema tests cover invalid/contradictory context rejection; adapter negative tests cover robot source type, non-HUMAN embodiment, session/source mismatch, invalid acquisition/modality states, missing/unknown laws, and invalid statuses.

## Architectural isolation findings

Confirmed from `experiments/cross_embodiment/human_adapter.py`:
- Imports only `copy`, typing, and `quality_schema`; it does not import or instantiate `PhysicsEngine` and contains no certification calculations.
- It does not duplicate human thresholds; it validates enums/keys and copies native details/metadata.
- It restricts `source_type` to `HIL_BIOLOGICAL`, rejects non-`HUMAN` record embodiment, and does not classify `ROBOT_SENSOR_MEASURED` as human.
- It stores `copy.deepcopy(result)` under `metadata.native_human_certification`; it does not modify the schema or engine.
- No production engine, API, CLI, robot adapter, schema, or existing test file required changes.

## Regression verification

- Human adapter + schema tests: `python3 -m pytest tests/test_cross_embodiment_human_adapter.py tests/test_cross_embodiment_schema.py -q` → **27 passed, 1 warning** in 3.64s.
- Complete suite: `python3 -m pytest -q` → **408 passed, 14 warnings** in 125.42s.

Warnings were existing environment/numeric warnings (`NotOpenSSLWarning`, numpy `RuntimeWarning`); no adapter/schema test failed. The passing tests did not cover the real first-window `inter_window_continuity` reason shape that caused the audit failure.

## Unresolved defects

1. **Blocking:** adapter rejects real first-window `certify()` results when `inter_window_continuity` is `NOT_ASSESSED` with `info="FIRST_WINDOW_INITIALIZED"` but no `skip`/`reason`/`required`. Correction required in `human_adapter.py` reason extraction plus regression tests using real engine fixtures.
2. **Coverage gap:** Milestone 2B tests used a real empty `certify()` result and handcrafted mixed-status dictionaries; they did not exercise a real non-empty first-window result with PASS/FAIL/NOT_ASSESSED mix. Add such a test after fixing the reason extraction.

No staging or commits were performed.
