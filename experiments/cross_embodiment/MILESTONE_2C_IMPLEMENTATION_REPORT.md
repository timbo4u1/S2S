# Milestone 2C — NOT_ASSESSED Reason Mapping Implementation Report

## Scope

Corrected the Milestone 2B human adapter so legitimate `NOT_ASSESSED` explanations emitted by `PhysicsEngine.certify()` are accepted without changing native certification semantics. The confirmed case was `inter_window_continuity` = `NOT_ASSESSED` with `info="FIRST_WINDOW_INITIALIZED"`.

## Files modified

- `experiments/cross_embodiment/human_adapter.py`
- `tests/test_cross_embodiment_human_adapter.py`
- `experiments/cross_embodiment/MILESTONE_2C_IMPLEMENTATION_REPORT.md`

No changes were made to `s2s_standard_v1_3/s2s_physics_v1_3.py`, `experiments/cross_embodiment/quality_schema.py`, production APIs/CLI, other tests, or unrelated experiments.

## Adapter correction

Added a shared extraction helper, `_explicit_not_assessed_reason(detail)`, used by both `_validate_certification_result()` and `_not_assessed_reason()` so validation and conversion cannot disagree.

Reason precedence is preserved and extended:

1. `detail["skip"]` — non-empty string
2. `detail["reason"]` — non-empty string
3. `detail["required"]` — non-empty list becomes `"missing required inputs: ..."`; non-empty string is accepted
4. `detail["info"]` — fallback only for `NOT_ASSESSED`, must be a non-empty string after stripping

Empty strings, whitespace-only strings, and non-string `info` values are not accepted as explanations. `info` is only consulted for native `NOT_ASSESSED` laws; PASS/FAIL results are not reclassified from `info` fields.

For `NOT_ASSESSED` checks, `info` is also used as `CheckResult.reason_code` when no more specific `result`/`violation`/`skip`/`reason` code exists. For the confirmed fixture this yields `reason_code="FIRST_WINDOW_INITIALIZED"` while `status` remains `NOT_ASSESSED`.

## Real-engine regression evidence

`tests/test_cross_embodiment_human_adapter.py::test_real_first_window_info_reason` loads `experiments/cross_embodiment/fixtures/real_first_window_certify_input.json`, calls the actual `PhysicsEngine.certify(imu_raw=...)`, and verifies:

- `inter_window_continuity` native status is `NOT_ASSESSED`.
- Native detail contains `info="FIRST_WINDOW_INITIALIZED"`.
- The adapter accepts the real result.
- All 16 laws map exactly once with identical statuses.
- `inter_window_continuity.not_assessed_reason == "FIRST_WINDOW_INITIALIZED"`.
- `inter_window_continuity.reason_code == "FIRST_WINDOW_INITIALIZED"`.
- The input result dictionary is unchanged.
- `metadata.native_human_certification` equals the original engine result.
- `AssessmentReport.from_json(report.to_json()).to_dict() == report.to_dict()`.

## Negative regression coverage

`test_not_assessed_info_edge_cases` verifies rejection for `NOT_ASSESSED` details with no `skip`/`reason`/`required`/`info`, empty `info`, whitespace-only `info`, and non-string `info`. It also verifies PASS/FAIL laws with `info` fields remain PASS/FAIL and do not acquire `not_assessed_reason`.

Existing negative tests still cover missing/unknown laws, invalid statuses, robot source types, non-HUMAN embodiment, inconsistent session provenance, invalid acquisition availability, and invalid modality availability.

## Verification results

- Human adapter + schema tests: `python3 -m pytest tests/test_cross_embodiment_human_adapter.py tests/test_cross_embodiment_schema.py -q` → **29 passed, 1 warning** in 5.80s.
- Complete suite: `python3 -m pytest -q` → **410 passed, 14 warnings** in 141.24s.

Warnings were existing environment/numeric warnings (`NotOpenSSLWarning`, numpy `RuntimeWarning`); no adapter/schema test failed.

## Preservation confirmation

- Human physics laws and thresholds were not changed.
- Native `tier`, `physical_law_score`, coverage fields, `law_statuses`, `law_details`, flags, constants, and provenance remain preserved under `metadata.native_human_certification`.
- Native PASS/FAIL/NOT_ASSESSED statuses are unchanged; `NOT_ASSESSED` is never converted to PASS.
- The shared schema, embodiment boundaries, and production engine were not modified.
- The adapter still does not instantiate or call `PhysicsEngine`.

## Decision

**GO — Milestone 2C human adapter accepted.**

The previously blocking real first-window `inter_window_continuity` case is now accepted with the correct `NOT_ASSESSED` reason preserved, and regression coverage demonstrates no status reclassification or loss of native certification data.

Nothing was staged or committed.
