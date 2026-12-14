# Milestone 3C.2 — Robot Data Provenance and Acquisition Semantics

Research diagnostic implementation only. No production robot certification, universal score, tier, human-engine change, shared-schema change, production adapter change, historical-experiment change, or original-data modification was made. Nothing was staged or committed.

## Corrections resolved

- Mixed-source provenance: `DatasetRecord.source_type` is now `ROBOT_MIXED_OBSERVATION_COMMAND`. `record.provenance.field_semantics` distinguishes `observation/robot_state/*` as reported/estimated robot state (direct sensor measurement not assumed; units UNKNOWN), `action/*` as command-derived, `observation/timestamp/*` as clock metadata, and `cameras/*` as camera metadata.
- Corroboration-source evidence: Milestone 3B `robot_probes.py` was changed only to report evidence sources for `ROBOT_JOINT_STATE_SEGMENT_PLATEAU`. Each segment now records `assessed_field`, `command_field`, `command_changes_field`, and all contributing `independent_fields` paths in addition to booleans.
- Acquisition vs correspondence: `assess_episode()` accepts `rlds_available` and `rlds_correspondence_verified`. HDF5 modality state comes from actual HDF5 availability/readability; RLDS modality state comes from actual RLDS availability; unresolved correspondence is preserved in `metadata.correspondence` and is not collapsed into `RAW_UNAVAILABLE`.
- Population summary: `run_droid_assessment.py` now reports total RLDS episodes, valid HDF5 containers, HDF5 `RAW_UNAVAILABLE`, verified pairs, unresolved correspondence, and valid HDF5 without verified RLDS independently.
- Segment evidence isolation: segment-scoped `CheckResult.observed_value` now contains only that segment's locator evidence (`segment_locator`), not the full episode-level segment inventory.
- Warning-count wording corrected: real-data output has **eight WARNING `CheckResult`s**, of which **seven are SEGMENT** and **one is EPISODE**, affecting **four episodes** (38, 55, 61, 78).

## Architecture and interfaces

Package remains `experiments/cross_embodiment/milestone_3c/`.

- `robot_evidence.load_episode_evidence(h5_path, expected_rlds_steps=None, episode_id=None)`
- `robot_checks.run_robot_checks(ev)` — Milestone 3B probes plus empty/insufficient-input guards.
- `robot_assessment.assess_episode(ev, *, episode_id, h5_path, sha256="", expected_rlds_steps=None, dataset_id="droid_raw_pilot", rlds_available=None, rlds_correspondence_verified=None, report_id=None)`
- `robot_assessment.episode_report_status(report)` — reproduction bookkeeping only, not a score.
- `run_droid_assessment.main()` — reproduces population and writes per-episode reports.

## Supported diagnostic checks

Same supported set as Milestone 3C.1: container integrity, numeric finiteness, schema dimensions, sequence-length compatibility, state availability, per-clock-domain timestamp integrity, camera timestamp integrity, sampling interval (`NOT_ASSESSED` descriptive), joint/Cartesian continuity (`NOT_ASSESSED` descriptive), and narrow `ROBOT_JOINT_STATE_SEGMENT_PLATEAU`.

## Status semantics

- Missing/unsupported/insufficient evidence → `NOT_ASSESSED`.
- Confirmed anomaly requiring review → `WARNING`.
- Confirmed integrity failure → `FAIL` only where supported.
- `PASS` only for checks that ran with sufficient input and satisfied their documented criterion; container readability `PASS` is not substantive quality `PASS`.
- No unsupported physical thresholds, human thresholds, universal score, or tier.

## Real DROID reproduction

Command: `python3 experiments/cross_embodiment/milestone_3c/run_droid_assessment.py`

Outputs: `milestone_3c/outputs/robot_assessment_summary.json` and `milestone_3c/outputs/reports/ep_000.json` … `ep_099.json`.

Population summary now independently reports:

- total RLDS episodes: **100**
- valid HDF5 containers: **80**
- HDF5 `RAW_UNAVAILABLE`: **20**
- verified RLDS/HDF5 pairs: **80**
- unresolved correspondence: **20**
- valid HDF5 without verified RLDS: **0**

Episode report status counts remain:

- **PASS=76, WARNING=4, RAW_UNAVAILABLE=20, FAIL=0**

WARNING `CheckResult`s:

- Episode 38 — SEGMENT `ROBOT_JOINT_STATE_SEGMENT_PLATEAU`, `steps_185_203`
- Episode 55 — SEGMENT `ROBOT_JOINT_STATE_SEGMENT_PLATEAU`, `steps_158_182`
- Episode 55 — SEGMENT `ROBOT_JOINT_STATE_SEGMENT_PLATEAU`, `steps_194_205`
- Episode 61 — SEGMENT `ROBOT_JOINT_STATE_SEGMENT_PLATEAU`, `steps_19_34`
- Episode 61 — SEGMENT `ROBOT_JOINT_STATE_SEGMENT_PLATEAU`, `steps_36_50`
- Episode 78 — EPISODE `ROBOT_SEQUENCE_LENGTH_COMPATIBILITY`, delta +2
- Episode 78 — SEGMENT `ROBOT_CAMERA_TIMESTAMP_INTEGRITY`, `cameras/28834630_estimated_capture`, `steps_202_203`
- Episode 78 — SEGMENT `ROBOT_CAMERA_TIMESTAMP_INTEGRITY`, `cameras/28834630_frame_received`, `steps_202_203`

For the 20 `RAW_UNAVAILABLE` HDF5 acquisition records, RLDS availability is represented independently when RLDS data is available; HDF5 `RAW_UNAVAILABLE` is not treated as a robot-quality failure.

## Regression coverage

`tests/test_robot_assessment.py` — 22 tests covering prior 3C/3C.1 cases plus:

- Mixed-source `source_type` and field-level `field_semantics` provenance.
- Plateau segment evidence sources (`assessed_field`, `command_field`, `independent_fields`) and per-segment evidence isolation.
- Distinct modality states for HDF5 unavailable + RLDS available, HDF5 available + unresolved correspondence, and HDF5 available + verified correspondence.
- Two corroborated plateau segments, corroborated/uncorroborated plateau segments, two camera timestamp plateau segments, missing segment locator, empty/zero-sample/insufficient inputs, serialization round-trip, provenance/evidence refs, and HUMAN-domain rejection.

## Unsupported checks and limitations

Unchanged: unit scaling, abrupt discontinuity, sampling-interval distortion, camera offset without sync mapping, individual-channel freezes, cross-modal synchronization, absolute units, sample-level RLDS/HDF5 correspondence, and physical thresholds remain unsupported/`NOT_ASSESSED`. This is not a certification engine.

## Modified files

- `experiments/cross_embodiment/milestone_3c/robot_assessment.py`
- `experiments/cross_embodiment/milestone_3c/robot_checks.py` (unchanged in 3C.2; retains 3C.1 guards)
- `experiments/cross_embodiment/milestone_3c/run_droid_assessment.py`
- `experiments/cross_embodiment/milestone_3b/robot_probes.py` — evidence-source reporting only for plateau corroboration
- `tests/test_robot_assessment.py`
- `experiments/cross_embodiment/MILESTONE_3C_IMPLEMENTATION_REPORT.md`
- Regenerated `experiments/cross_embodiment/milestone_3c/outputs/*`

Not modified: shared `quality_schema.py`, PhysicsEngine, Human adapter, production robot adapters, production APIs/CLI, historical experiments, or original DROID files.

## Verification

- `python3 -m pytest tests/test_robot_assessment.py tests/test_robot_data_testbench.py tests/test_cross_embodiment_schema.py tests/test_cross_embodiment_human_adapter.py -q` → **69 passed, 1 warning** in 4.82s
- `python3 experiments/cross_embodiment/milestone_3c/run_droid_assessment.py` → reproduced **PASS=76, WARNING=4, RAW_UNAVAILABLE=20, FAIL=0** with corrected population summary and persisted per-episode reports
- `python3 -m pytest -q` → **450 passed, 14 warnings in 188.54s**
- Warnings: urllib3 LibreSSL notice plus pre-existing NumPy invalid-value/divide warnings in unrelated tests.

## Decision

**GO — Milestone 3C.2 corrects provenance, corroboration evidence, acquisition/correspondence semantics, segment evidence isolation, and warning-count reporting for the supported robot diagnostic layer.** This is not robot certification readiness; unsupported checks remain `NOT_ASSESSED` and require additional evidence.
