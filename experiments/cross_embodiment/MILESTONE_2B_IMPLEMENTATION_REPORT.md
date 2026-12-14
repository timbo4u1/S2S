# Milestone 2B — Thin Human Certification Adapter Implementation Report

## Scope

Connected the existing S2S human certification engine to the accepted cross-embodiment assessment schema through a thin, read-only conversion layer. The adapter consumes an existing `PhysicsEngine.certify()` result and represents it as an `AssessmentReport`; it does not implement certification, call `PhysicsEngine`, rerun laws, or modify the native result.

## Files created

- `experiments/cross_embodiment/human_adapter.py`
- `tests/test_cross_embodiment_human_adapter.py`
- `experiments/cross_embodiment/MILESTONE_2B_IMPLEMENTATION_REPORT.md`

No existing files were modified. `experiments/cross_embodiment/quality_schema.py`, `s2s_standard_v1_3/s2s_physics_v1_3.py`, production APIs/CLI, physics-law definitions/thresholds, robot adapters, and unrelated tests were untouched.

## Actual adapter interface

```python
human_certify_result_to_assessment(
    result: Dict[str, Any],
    *,
    record: quality_schema.DatasetRecord,
    report_id: str,
    profile_name: str = "s2s_human_physics",
    profile_version: str = "1.9",
    adapter_name: str = "human_certification_adapter",
    adapter_version: str = "0.1.0",
    acquisition_availability: str,
    modality_availability: Dict[str, str],
    scope: str = "EPISODE",
    subject: Optional[Dict[str, Any]] = None,
    evidence_refs: Optional[List[Dict[str, Any]]] = None,
) -> quality_schema.AssessmentReport
```

Caller-supplied context is required for information `certify()` does not emit: `record` (`DatasetRecord` with embodiment `HUMAN`, modalities, provenance, clock domains), `acquisition_availability`, `modality_availability`, `report_id`, and optional `scope`/`subject`/`evidence_refs`.

## Conversion contract

- Validates the result is a complete `PhysicsEngine.certify()` contract: required top-level fields, exactly the 16 supported law keys, matching `laws_checked`/`law_statuses`/`law_details`, consistent PASS/FAIL/NOT_ASSESSED coverage lists and counts, valid human tier/status/assessment enums, integer `physical_law_score` in `[0, 100]`, and `source_type == "HIL_BIOLOGICAL"`.
- Rejects malformed results, missing/unknown law keys, invalid law statuses, non-`HUMAN` record embodiment, `ROBOT_SENSOR_MEASURED`/non-biological source types, and inconsistent caller provenance (`record.source_type`, `record.session_id`, subject conflicts).
- Converts each law to `CheckResult(domain="HUMAN", check_id=<law key>, status=<native status>)`.
- Preserves `PASS`/`FAIL`/`NOT_ASSESSED` exactly; `NOT_ASSESSED` requires an explicit reason derived from `law_details[...].skip`/`reason`/`required` and is never converted to `PASS`.
- Stores the complete native certification under `metadata.native_human_certification` via deep copy; also stores adapter/schema provenance under `metadata.human_adapter`.
- Does not create a universal score or tier; native `tier` and `physical_law_score` remain only inside native metadata.

## 16-law mapping

Every `CheckResult.check_id` is the native law key; `observed_value` preserves the corresponding `law_details[law]` object; `status` is copied from `law_statuses[law]`; `evidence_refs` include caller refs plus an engine provenance ref (`engine`, `tool`, `law`, `native_status`, `device_id`, `session_id`, `body_segment`, `source_type`, `issued_at_ns`).

| Law key | Schema destination | Status handling |
|---|---|---|
| `inter_window_continuity` | `CheckResult` | native status preserved |
| `newton_second_law` | `CheckResult` | native status preserved |
| `resonance_frequency` | `CheckResult` | native status preserved |
| `rigid_body_kinematics` | `CheckResult` | native status preserved |
| `jerk_bounds` | `CheckResult` | native status preserved |
| `imu_internal_consistency` | `CheckResult` | native status preserved |
| `cross_axis_cohesion` | `CheckResult` | native status preserved |
| `pointwise_jerk` | `CheckResult` | native status preserved |
| `spectral_flatness` | `CheckResult` | native status preserved |
| `temporal_autocorrelation` | `CheckResult` | native status preserved |
| `sensor_freeze` | `CheckResult` | native status preserved |
| `powerline_interference` | `CheckResult` | native status preserved |
| `intra_window_splice` | `CheckResult` | native status preserved |
| `innovation_kurtosis` | `CheckResult` | native status preserved |
| `ballistocardiography` | `CheckResult` | native status preserved |
| `joule_heating` | `CheckResult` | native status preserved |

## Native result preservation evidence

Tests demonstrate:
- Real `PhysicsEngine().certify()` result maps all 16 laws to `CheckResult`s, all `NOT_ASSESSED` with explicit reasons, and `metadata.native_human_certification == result`.
- A contract-complete mixed-status result preserves `PASS`/`FAIL`/`NOT_ASSESSED` per law, identical `tier`, `physical_law_score`, coverage lists/counts, `law_statuses`, `law_details`, `flags`, `physical_constants`, `tool`, and `issued_at_ns`.
- `AssessmentReport.from_json(report.to_json()).to_dict() == report.to_dict()` and the native artifact survives JSON round-trip.
- Input result dictionaries are unchanged after conversion.

## Test results

- Focused adapter + schema tests: `python3 -m pytest tests/test_cross_embodiment_human_adapter.py tests/test_cross_embodiment_schema.py -q` → **27 passed, 1 warning** in 4.93s.
- Complete suite: `python3 -m pytest -q` → **408 passed, 14 warnings** in 126.29s.

Warnings were existing environment/numeric warnings (including `NotOpenSSLWarning` and numpy RuntimeWarnings); no adapter/schema test failed.

## Limitations / unresolved mapping issues

- Supports only a single `PhysicsEngine.certify()` result. Streaming, `certify_session()`, `session_report()`, REST/stream certificate schemas, and robot-sensor reuse are out of scope.
- Requires caller-supplied `DatasetRecord`, acquisition availability, modality availability, and locator context; the adapter does not infer missing information.
- Requires exactly the current 16 human law keys; future engine law additions will be rejected until the adapter contract is updated.
- `threshold_source` is `NOT_APPLICABLE` for mapped checks because `certify()` does not expose per-law threshold provenance in a schema-compatible form; native constants/details remain preserved in metadata and `observed_value`.
- `source_type` is restricted to `HIL_BIOLOGICAL`; `ROBOT_SENSOR_MEASURED` and other non-human source types are rejected.
