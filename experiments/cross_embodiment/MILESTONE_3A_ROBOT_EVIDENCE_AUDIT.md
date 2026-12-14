# Milestone 3A — Robot Real-Data Evidence and Assessment Architecture Audit

READ-ONLY audit. No production human engine, human adapter, shared schema, production robot adapters, original DROID data, or historical experiment files were modified. No robot assessment engine was implemented. New analysis outputs are limited to this report and `experiments/cross_embodiment/milestone_3a/reproducibility_manifest.json`.

## 1. Previous DROID work inspected

Verified present:

- `experiments/cross_embodiment/quality_schema.py`, `human_adapter.py`, schema/adapter tests, Milestone 1/2A/2B/2C reports, and `fixtures/real_first_window_certify_*`.
- `/tmp/s2s_droid_robot_profile_v042/` — corrected diagnostic profile, specification, CSV/JSON outputs, tests, and final recommendation.
- `/tmp/s2s_droid_robot_profile_v04_independent_audit/` — independent population reconciliation, alignment, timestamp-domain, image-alignment, claim/threshold/test-coverage audits, recomputed fault metrics, and final decision.
- `/tmp/s2s_droid_robot_profile_v04_evidence_closure/` — independent baseline reproduction, image-decode/HDF5-dimension regression evidence, camera timestamp fault matrix, trailing-step reconciliation, and closure decision.
- `/tmp/s2s_droid_robot_profile_v04/` — original v0.4 profile, outputs, specification, and recommendation.
- `/Users/timbo/droid_data/droid_100/1.0.0/` — RLDS TFRecord shards plus `dataset_info.json` and `features.json`.
- `/Users/timbo/droid_raw_pilot/` — local HDF5 acquisition pilot.

Missing/unavailable artifact explicitly noted: `/tmp/droid_bc_streaming_v09_1/bc_eligible_manifest.csv`, referenced by `minimal_profile_v042.py`, was not present during this audit. The older `/tmp/droid_bc_eligibility_v04/` and `/tmp/droid_bc_dataset_v092/` manifests were present and were used instead.

## 2. Real dataset population reconciliation

| Quantity | Verified value | Evidence |
|---|---:|---|
| RLDS episodes | 100 | `dataset_info.json` shardLengths sum = 100; `features.json` defines `steps` sequence |
| HDF5 acquisition files | 100 | `episode_id=0` is root `trajectory.h5`; `episode_id=1..99` are `episode_NNN/trajectory.h5` |
| Valid HDF5 containers | 80 | `population_raw.csv` `h5_status=VALID_HDF5` count = 80; v0.4.2 agrees |
| Acquisition-unavailable/XML-error containers | 20 | `h5_signature=3c3f786d6c207665` (`<?xml`) and HDF5 open failure; v0.4.2 `RAW_UNAVAILABLE` count = 20 |
| Verified RLDS/HDF5 pairs | 80 | v0.4.2 `episode_quality_distribution.csv` has 80 rows with `rlds_status=OK` and `h5_status=VALID_HDF5` |
| Unresolved correspondence | 20 | RLDS acquisition paths exist, but local HDF5 is invalid/unavailable, so sample-level RLDS/HDF5 correspondence cannot be verified |
| RLDS steps, valid pairs | 24,173 | sum of `rlds_steps` over 80 valid pairs |
| HDF5 steps, valid pairs | 24,252 | sum of `h5_steps` over 80 valid pairs |
| HDF5−RLDS step delta | +79 total | 77 episodes `+1`, 2 episodes `+0`, 1 episode `+2` (episode 78) |
| Trailing HDF5 rows | 79 | `trailing_sample_reconciliation.csv` rows = 79 |
| Trailing `skip_action=True` | 72 | same CSV |
| Trailing `skip_action=False` | 7 | episodes 5, 12, 20, 37, 47, 54, 98; finite action/observation but no RLDS step/image correspondence |
| Camera/image availability | 3 RLDS image fields per step | `features.json`: `wrist_image_left`, `exterior_image_1_left`, `exterior_image_2_left`, JPEG `uint8` `(180,320,3)` |
| Image integrity on valid pairs | 0 missing frames, 0 decode exceptions, 0 wrong dimensions, 0 wrong dtype, 0 repeated hashes, 0 max consecutive identical | aggregate of `image_integrity_results.csv` for `VALID_HDF5` rows |
| Timestamp findings | 7 segment findings | `segment_quality_findings.csv`; v0.4.2 episode statuses: 76 PASS, 4 WARNING, 20 RAW_UNAVAILABLE, 0 FAIL |

Important correction to earlier shorthand: the local pilot has 99 `episode_NNN` directories plus the root `trajectory.h5`; together they are the 100 HDF5 acquisition files for RLDS episode IDs 0–99. `RAW_UNAVAILABLE` is an acquisition state, not a robot-quality rejection.

Eligible-sample context: `/tmp/droid_bc_eligibility_v04/eligibility_manifest.csv` has 24,085 rows and 21,692 `same_step_bc_eligible=True`; `/tmp/droid_bc_dataset_v092/condition_B_manifest.csv` has 8,572 selected `B_S2S_SELECTED` rows. The historical 21,692→21,685 difference is consistent with the seven `skip_action=False` HDF5-only trailing rows documented by v0.4.2, but the referenced `/tmp/droid_bc_streaming_v09_1/bc_eligible_manifest.csv` was absent, so that specific manifest comparison could not be re-run.

## 3. Robot data semantics audit

### A. Robot measured/reported observations

RLDS `features.json` exposes only a reduced observation set:

| Field | Source | Shape/dtype | Meaning | Units | Clock domain | Classification |
|---|---|---|---|---|---|---|
| `steps.observation.joint_position` | RLDS `observation` | `(7,) float64` | "Joint position state" | UNKNOWN | RLDS step order only; no explicit timestamp in `features.json` | measured/estimated robot state; exact estimator UNKNOWN |
| `steps.observation.cartesian_position` | RLDS `observation` | `(6,) float64` | "Robot Cartesian state" | UNKNOWN | RLDS step order only | measured/estimated robot state; likely end-effector pose but convention UNKNOWN |
| `steps.observation.gripper_position` | RLDS `observation` | `(1,) float64` | "Gripper position state" | normalized `[0,1]` per prior DROID audit | RLDS step order only | measured/estimated gripper state |
| `steps.observation.*_image_*` | RLDS `observation` | `(180,320,3) uint8` JPEG | camera RGB frames | pixels | RLDS step order only; HDF5 has separate camera timestamps | measured video payload |

HDF5 `trajectory.h5` is richer. Inspected schema for episode 38 shows:

- `observation/robot_state/joint_positions` `(n,7) float64`, `joint_velocities` `(n,7)`, `cartesian_position` `(n,6)`, `gripper_position` `(n,)`, `joint_torques_computed` `(n,7)`, `motor_torques_measured` `(n,7)`, `prev_joint_torques_computed` `(n,7)`, `prev_joint_torques_computed_safened` `(n,7)`, `prev_command_successful` `(n,) bool`, `prev_controller_latency_ms` `(n,) float64`.
- `action/robot_state/*` mirrors the same state/torque/latency fields under the action group.
- `observation/controller_info/{controller_on,failure,movement_enabled,success}` `(n,) bool`.
- `observation/camera_extrinsics/<camera_id>[_gripper_offset]` `(n,6) float64`; `observation/camera_type/<camera_id>` `(n,) int64`.
- `observation/timestamp/skip_action` `(n,) bool`.

Classification cautions:

- `joint_torques_computed` and `prev_joint_torques_computed_safened` are computed/derived, not raw sensor measurements.
- `motor_torques_measured` is the clearest measured dynamic signal, but units and sign convention were not documented in inspected metadata → UNKNOWN pending robot/controller docs.
- `prev_controller_latency_ms` has explicit `_ms` in the name, but no further calibration/provenance was inspected.
- `cartesian_position`/`joint_position` units and frame conventions are UNKNOWN; do not assume meters/radians without documentation.
- HDF5 timestamp datasets are `int64`; `robot_timestamp_seconds`/`robot_timestamp_nanos` are explicitly named, while camera/control timestamp domains are named but their absolute units/synchronization are not documented in inspected files → treat as named clock domains, NOT_ASSESSED for cross-domain comparison unless a mapping is established.

### B. Command-derived information

RLDS `action_dict` fields are explicitly described as commanded in `features.json`:

- `action_dict.cartesian_position` — "Commanded Cartesian position" `(6,) float64`
- `action_dict.cartesian_velocity` — "Commanded Cartesian velocity" `(6,) float64`
- `action_dict.gripper_position` — "Commanded gripper position" `(1,) float64`
- `action_dict.gripper_velocity` — "Commanded gripper velocity" `(1,) float64`
- `action_dict.joint_position` — "Commanded joint position" `(7,) float64`
- `action_dict.joint_velocity` — "Commanded joint velocity" `(7,) float64`
- `action` — `(7,) float64`, described as `[6x joint velocities, 1x gripper position]`; v0.4.2 verified RLDS `action` reconstructs from `action_dict.cartesian_position` + `gripper_position` within `1e-6` and HDF5/RLDS action parity within `1e-5`.

HDF5 `action/*` and `action/target_*` are command/action-side fields; `action/robot_state/*` appears to snapshot state at action time. These must not be described as measured physical sensor observations.

### C. Video

RLDS carries decoded image tensors; HDF5 carries camera metadata/timestamps/extrinsics but not the image payloads used by RLDS. Camera timestamp domains observed include per-camera `estimated_capture`, `frame_received`, `read_start`, `read_end`, plus control domains (`control_start`, `policy_start`, `sleep_start`, `step_start`, `step_end`) and robot-state domains (`robot_timestamp_seconds`, `robot_timestamp_nanos`, `read_start`, `read_end`). Camera IDs vary by episode (e.g., episode 38 has `19553404`, `28451778`, `28813166`). RLDS has no explicit timestamp field in `features.json`; RLDS temporal order is step index only.

## 4. Re-evaluation of existing DROID quality findings

Reproducible findings:

- Episodes 38, 55, 61: sustained `robot_state_combined_ns` timestamp plateaus with `payload_changed=True`; actions, read timestamps, and images continued changing. v0.4.2 correctly downgraded these to WARNING segment findings, not episode FAIL.
- Episode 78: single duplicate in camera timestamp domains (`cameras_28834630_estimated_capture`, `cameras_28834630_frame_received`) at steps 202–203 with `payload_changed=True`; not sufficient for rejection.
- HDF5/RLDS sequence-length differences: offset-0 prefix alignment; deltas +1 for 77 valid episodes, +0 for two, +2 for episode 78; seven `skip_action=False` trailing rows lack RLDS/image correspondence.
- Missing/malformed acquisition files: 20 XML-error `trajectory.h5` files are `RAW_UNAVAILABLE`, not quality failures.
- v0.4.2 baseline reproduces as 76 PASS / 4 WARNING / 20 RAW_UNAVAILABLE / 0 FAIL.

Not supported as defects:

- Stationary robot states repeating joint/Cartesian values are not sensor freezes without corroboration.
- A single camera timestamp duplicate with changing payloads is not episode-level corruption.
- `RAW_UNAVAILABLE` must not be counted as detected quality failure.

## 5. Candidate robot-specific quality dimensions

Thresholds below are `NOT_ESTABLISHED` unless tied to schema/format invariants or explicitly documented contracts. No human biomechanical thresholds are proposed.

| Check ID | Physical/data property | Evidence source | Scope | Required units | Method | Threshold | Evidence | Limitations | Status |
|---|---|---|---|---|---|---|---|---|---|
| `ROBOT_CONTAINER_INTEGRITY` | HDF5/RLDS acquisition container validity and required groups | `trajectory.h5`, RLDS `episode_metadata.file_path`, `population_raw.csv` | DATASET/EPISODE | n/a | HDF5 open, signature, required groups; RLDS path match | container format invariant | 80 valid / 20 XML invalid reproduced | Does not assess motion quality | READY_FOR_TEST |
| `ROBOT_NUMERIC_FINITE` | NaN/Inf in numeric fields | HDF5 numeric datasets; RLDS numeric tensors | SAMPLE/SEGMENT/EPISODE | field-dependent/UNKNOWN | finite scan per dataset/tensor | IEEE-754 invariant | v0.4.2 `NUMERIC_FINITE` PASS on valid pairs | Does not detect wrong-but-finite values | READY_FOR_TEST |
| `ROBOT_SCHEMA_DIMENSIONS` | Exact per-step shapes and required datasets | HDF5 `visititems`; RLDS `features.json` | EPISODE/SAMPLE | shape/dtype | exact shape checker; no extra trailing dims; consistent first axis | schema-defined shapes | v0.4.2 `EXPECTED_DIMENSIONS`; episode 38 schema inspected | Schema presence ≠ semantic correctness | READY_FOR_TEST |
| `ROBOT_ACTION_REPRESENTATION` | RLDS `action` reconstructs from `action_dict`; HDF5/RLDS action parity | RLDS `action`, `action_dict`; HDF5 `action/*` | EPISODE/SAMPLE | mixed/UNKNOWN | max-abs reconstruction and cross-source alignment on offset-0 prefix | engineering tolerances `1e-6`/`1e-5` already used; not robot specs | v0.4.2 `ACTION_REPRESENTATION` PASS | Tolerance provenance is engineering, not physical | READY_FOR_TEST |
| `ROBOT_GRIPPER_RANGE` | Normalized gripper within `[0,1]` | RLDS `action_dict.gripper_position`, `observation.gripper_position`, `action`; HDF5 gripper fields | SAMPLE/EPISODE | normalized | range check with atol `1e-9` | `[0,1]` DROID normalized contract | v0.4.2 `GRIPPER_RANGE` PASS | Does not establish gripper mechanics or units beyond normalization | READY_FOR_TEST |
| `ROBOT_IMAGE_PRESENCE_DECODE` | RLDS image fields present, decodable, correct shape/dtype | RLDS `observation.*_image_*` | SAMPLE/EPISODE | pixels/`uint8` | presence mask, decode exception capture, shape/dtype check | `(180,320,3) uint8` JPEG contract | `features.json`; v0.4.2 image integrity all-zero defects on valid pairs | JPEG bytes identical may not imply visual freeze | READY_FOR_TEST |
| `ROBOT_IMAGE_DUPLICATE_HASH` | Exact repeated image payload hashes / frozen runs | RLDS image SHA256 payloads | SEGMENT/EPISODE | hash/frames | per-camera duplicate and max-run analysis | engineering warning; no auto-reject | v0.4.2/v0.4 image rules; legitimate static scenes caveat | Static scene can produce identical payloads only if encoding identical; needs adjudication | NEEDS_EVIDENCE |
| `ROBOT_TIMESTAMP_DOMAIN_INTEGRITY` | Monotonicity, duplicates, gaps within each named clock domain | HDF5 `observation/timestamp/**` | SEGMENT/SAMPLE | ns after conversion; absolute units UNKNOWN for some domains | per-domain first-difference classification; scope findings to affected intervals | exact non-decrease invariant; gap/plateau thresholds engineering | v0.4.2 `TIMESTAMP_INTEGRITY`; episodes 38/55/61/78 findings | No cross-domain comparison without sync mapping | READY_FOR_TEST |
| `ROBOT_SEQUENCE_ALIGNMENT` | RLDS/HDF5 prefix alignment and trailing-row reconciliation | RLDS steps vs HDF5 first axis; `skip_action`; manifests | EPISODE/SAMPLE | steps | offset-0 prefix compare; trailing row accounting | observed deltas +0/+1/+2; contract unresolved | `rlds_hdf5_alignment.csv`, `trailing_sample_reconciliation.csv` | Does not prove trailing rows are corruption or expected trim | NEEDS_EVIDENCE |
| `ROBOT_STATE_COMMAND_CONSISTENCY` | Commanded action vs measured state latency/tracking/error | HDF5 `action/*`, `action/robot_state/*`, `observation/robot_state/*`, `prev_controller_latency_ms`, `controller_info` | SEGMENT/EPISODE | UNKNOWN/mixed | compare command targets to next/prev measured state within controller semantics | NOT_ESTABLISHED | fields exist in HDF5 schema | Requires controller documentation and clock alignment | NEEDS_EVIDENCE |
| `ROBOT_JOINT_CARTESIAN_CONSISTENCY` | Joint positions/velocities vs Cartesian pose/velocity via FK | HDF5 `observation/robot_state/joint_*`, `cartesian_position` | SEGMENT/EPISODE | UNKNOWN | forward kinematics with robot model/calibration; compare pose/velocity | NOT_ESTABLISHED | both field families present | Needs URDF/calibration/units; cannot infer from data alone | NEEDS_EVIDENCE |
| `ROBOT_FREEZE_SATURATION` | Measured channels frozen or saturated while commands/timestamps/payloads evolve | `motor_torques_measured`, joint velocities, gripper, camera hashes, timestamps | SEGMENT/EPISODE | field-dependent/UNKNOWN | detect constant measured channel with changing command/timestamp/camera evidence; saturation needs specs | NOT_ESTABLISHED | timestamp plateaus had payload_changed=True; stationary states are legal | Stationary robot can legitimately hold state; freeze requires corroboration | NEEDS_EVIDENCE |
| `ROBOT_TRAJECTORY_DISCONTINUITY` | Abrupt joint/Cartesian jumps beyond physical/controller limits | HDF5 joint/cartesian state and action | SEGMENT/SAMPLE | UNKNOWN | consecutive deltas/jerk with robot-specific limits | NOT_ESTABLISHED; v0.4.2 `0.25 rad` is empirical only | threshold audit shows empirical clean max ~0.162 rad | Population quantiles are not safety limits | NEEDS_EVIDENCE |
| `ROBOT_CROSS_MODAL_TIME_ALIGNMENT` | Robot/control/camera/RLDS step correspondence | HDF5 timestamp domains + RLDS step order + camera hashes | EPISODE/SEGMENT | ns/UNKNOWN | require explicit sync mapping; else NOT_ASSESSED | NOT_ESTABLISHED | RLDS has no timestamps; HDF5 domains named but unsynchronized | Cannot compare clocks without documented offset/drift | NOT_ASSESSED |
| `ROBOT_CONTROLLER_STATUS` | Controller success/failure/movement flags consistency | `observation/controller_info/*`, `prev_command_successful` | SAMPLE/EPISODE | bool | flag consistency and correlation with state/action gaps | NOT_ESTABLISHED | fields present in HDF5 | Semantics of failure/success need documentation | NEEDS_EVIDENCE |
| `ROBOT_PROVENANCE_ACQUISITION` | Source hashes, acquisition paths, episode identity, manifests | `population_raw.csv`, `dataset_info.json`, `features.json`, HDF5/RLDS paths | DATASET/EPISODE | n/a | hash/signature/path reconciliation | acquisition manifest invariant | `h5_sha256`, `acq_rlds_file_path`, `v04_rlds_file_path` | Does not validate physical correctness | READY_FOR_TEST |

## 6. Real-data experiment requirements

### A. Natural real-data evidence

- Use the complete available population: 100 RLDS episodes, 100 local HDF5 acquisition files, 80 valid pairs, 20 `RAW_UNAVAILABLE`.
- Preserve original files; do not modify `~/droid_raw_pilot` or RLDS shards.
- Record source hashes from `population_raw.csv` (`h5_sha256`) and dataset identifiers (`episode_id`, `acq_rlds_file_path`, `v04_rlds_file_path`).
- Record episode/segment/sample locations for anomalies; do not label unusual data defective without justification.

### B. Independently adjudicated test cases

Required adjudicated sets before threshold claims:

- Valid stationary behavior: episodes/segments where joint/Cartesian state is constant while commands/timestamps/images evolve; must be labeled valid, not frozen.
- Confirmed timestamp anomalies: episodes 38/55/61 robot-state plateaus and episode 78 camera duplicate, with payload-change evidence.
- Confirmed acquisition failures: the 20 XML-error containers as `RAW_UNAVAILABLE`, not quality rejects.
- Trailing-row cases: the seven `skip_action=False` HDF5-only rows and representative `skip_action=True` tail rows; adjudicate expected trim vs contract defect.
- Uncertain cases kept separate from confirmed failures.

### C. Controlled corruption experiments

Run only on disposable copies. Required fault types: missing samples, non-finite values, timestamp reorder, duplicate timestamps, frozen sensor channels, unit scaling errors, abrupt discontinuities, sequence truncation, cross-modal timestamp offsets.

For each experiment report fault type/severity, independent case count, detected/missed, false positives on valid controls, precision/recall where meaningful, confusion matrix, Wilson intervals, and limitations. Never mix synthetic corruption with natural population metrics. Current v0.4/v0.4.2 corruption evidence is small-n (eight episode copies per cell) and demonstrates sensitivity to large injected faults only.

## 7. Temporal and cross-modal requirements

Treat `robot_state`, `control`, each camera ID, and RLDS step order as separate clock domains until synchronization is documented. Investigate offset, drift, monotonicity, sample-to-frame alignment, missing frames, and duplicate timestamps within each domain. Where synchronization cannot be established, emit `NOT_ASSESSED`, not `PASS`. RLDS has no explicit timestamps in `features.json`, so RLDS↔HDF5/camera alignment must be established through step correspondence and payload evidence, not assumed clock equality.

## 8. Human/robot separation risks

Accepted architecture is preserved: shared schema/provenance, independent human/robot assessment, independent thresholds, no universal score/tier, no human biomechanics thresholds on robots.

Observed coupling risks in existing adapters:

- `s2s_standard_v1_3/adapters/lerobot.py` imports `PhysicsEngine`, sets `SOURCE_TYPE="ROBOT_SENSOR_MEASURED"`, and calls `_engine.certify(...)` on accel/gyro windows with human `segment` parameters.
- `s2s_standard_v1_3/adapters/vla_wrapper.py` imports `PhysicsEngine`, sets `SOURCE_TYPE="ROBOT_COMMAND_DERIVED"`, finite-differences position/acceleration commands, and maps human tier/score/strikes to EXECUTE/HOLD decisions.

These are conceptual coupling risks: robot command/state data is being passed through human biomechanical laws and human tier semantics. The human adapter correctly rejects non-`HIL_BIOLOGICAL` source types, but production adapters still instantiate/call the human engine directly. No adapter was modified in this milestone.

## 9. Shared schema mapping proposal

Use `experiments/cross_embodiment/quality_schema.py` without modification:

- `DatasetRecord.embodiment="ROBOT"`, `source_type` from acquisition provenance (e.g., DROID/HDF5/RLDS identifiers), `modality_availability` for robot_state/camera/control fields, `clock_domains` named per HDF5 timestamp group/camera ID and RLDS step order.
- `AssessmentReport.acquisition_availability="RAW_UNAVAILABLE"` for the 20 invalid/XML containers; `PARTIAL` where HDF5 valid but camera timestamp domains or RLDS timestamps are absent; `AVAILABLE` only when required evidence for the check exists.
- `CheckResult.domain`: `COMMON` for container/numeric/schema/provenance checks; `ROBOT` for robot-state/command/camera/timestamp/kinematic checks. Schema policy allows ROBOT embodiment only `COMMON`/`ROBOT` domains.
- Statuses: `PASS`/`WARNING`/`FAIL`/`NOT_ASSESSED` exactly; timestamp findings should be `WARNING` segment/sample findings unless corroborated; `RAW_UNAVAILABLE` is acquisition state, not `FAIL`.
- Scopes: `DATASET` for population/provenance, `EPISODE` for container/alignment, `SEGMENT`/`SAMPLE` for timestamp/image/state findings with complete locators.
- Evidence refs: HDF5 path, RLDS file path, episode_id, timestep/sample index, dataset names, `h5_sha256`, prior artifact CSV paths.
- `TransformationRecord` where RLDS↔HDF5 alignment or derived fields are used; preserve original indices and do not infer missing RLDS timestamps.

## 10. Files and deliverables

Created:

- `experiments/cross_embodiment/MILESTONE_3A_ROBOT_EVIDENCE_AUDIT.md` (this report)
- `experiments/cross_embodiment/milestone_3a/reproducibility_manifest.json`

No other files were created or modified. No staging or commits.

## 11. Final recommendation

Supported by actual evidence now:

- Container/acquisition integrity and `RAW_UNAVAILABLE` separation.
- Numeric finiteness, exact schema dimensions, gripper range, RLDS action representation, RLDS/HDF5 action parity.
- RLDS image presence/decode/shape/dtype and exact-hash duplicate measurement.
- Per-domain timestamp monotonicity/duplicate/gap detection scoped to documented clock domains.
- RLDS/HDF5 offset-0 prefix alignment and trailing-row accounting as diagnostic evidence.

Requires additional real-data experiments before implementation claims:

- Commanded-vs-measured state consistency, joint↔Cartesian kinematics, freeze/saturation, trajectory discontinuity thresholds, camera intrinsics/extrinsics consistency, controller status semantics.
- Cross-modal robot/control/camera/RLDS synchronization; remains `NOT_ASSESSED` where undocumented.
- Larger controlled-corruption populations with Wilson intervals and adjudicated stationary/anomaly controls.

Cannot yet be assessed:

- Absolute units/frame conventions for many Cartesian/joint/torque fields.
- Physical safety limits, controller tracking bounds, camera-robot extrinsic calibration correctness, and RLDS timestamp semantics.

Decision: **CONDITIONAL GO — sufficient for Milestone 3B testbench development, not for robot assessment engine implementation.** The existing DROID evidence supports a conservative integrity/alignment testbench and the READY_FOR_TEST checks above, but robot-specific physical quality claims require the adjudicated real-data experiments and documentation listed above.
