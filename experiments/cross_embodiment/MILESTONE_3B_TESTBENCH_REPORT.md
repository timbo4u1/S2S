# Milestone 3B.2.1 — Final Timestamp and Assessment-Scope Integrity

Research testbench correction only. No production robot engine, human engine, shared schema, Human adapter, original DROID data, or historical profiles were modified. Nothing was staged or committed.

## Corrections resolved

- Timestamp integer arithmetic is exact: `uint64`/`int64` boundary regressions cover max-1→max, max→max-1, int64 min→min+1, and min+1→min with delta ±1 and no wrap/rounding.
- Timestamp probes return `NOT_ASSESSED` for empty domains, multidimensional/Nx1 domains, and unsupported dtypes; sampling-interval calculations use the same guards.
- `probe_freeze_suspect()` returns `NOT_ASSESSED` for missing, empty, unsupported-shape, or non-finite joint positions; it no longer returns PASS when no usable joint-position data was assessed.
- Diagnostic renamed to `ROBOT_JOINT_STATE_SEGMENT_PLATEAU`, limited to exact repeated full joint-position vectors with corroborating command/independent-channel evidence.
- Natural-anomaly records preserve explicit finding `scope`; level is derived from scope while `clock_domain` remains independent.
- Regenerated `natural_anomalies.json` verifies episodes 38/55/61 as SEGMENT plateaus and episode 78 as EPISODE sequence-length discrepancy plus SEGMENT camera timestamp duplicates.

## Population and selection

- RLDS episodes: 100; HDF5 files: 100; valid HDF5: 80; RAW_UNAVAILABLE: 20; verified pairs: 80; unresolved correspondences: 20.
- Valid-pair steps: RLDS 24,173 vs HDF5 24,252; aggregate delta +79.
- Corruption sampling uses all 76 verified non-anomalous episodes (`all_verified_non_anomalous`), the complete selected pilot subset, not a random sample. Complete IDs are in `outputs/testbench_summary.json.selected_episode_ids`.

## Real-data diagnostic findings

Fresh probes over 80 verified pairs: PASS 1,994; NOT_ASSESSED 640; WARNING 6; FAIL 0.

The six warnings are:

1. Episode 38 — SEGMENT `ROBOT_JOINT_STATE_SEGMENT_PLATEAU`.
2. Episode 55 — SEGMENT `ROBOT_JOINT_STATE_SEGMENT_PLATEAU`.
3. Episode 61 — SEGMENT `ROBOT_JOINT_STATE_SEGMENT_PLATEAU`.
4. Episode 78 — EPISODE `ROBOT_SEQUENCE_LENGTH_COMPATIBILITY` delta +2.
5. Episode 78 — SEGMENT `cameras/28834630_estimated_capture` duplicate timestamp transition.
6. Episode 78 — SEGMENT `cameras/28834630_frame_received` duplicate timestamp transition.

Evidence counts: quality anomaly records 13 / distinct episodes 4; acquisition-unavailable records 20; descriptive observations 1; inconclusive findings 0.

## Adjudicated controls

16 records: KNOWN_TIMESTAMP_ANOMALY 4; CANDIDATE_PLAUSIBLE_COMMAND_CHANGE_STATIONARY 1; CANDIDATE_PLAUSIBLE_GRIPPER_LIMITED_ARM 6; RAW_UNAVAILABLE_ACQUISITION 5. Candidate labels are algorithmically selected plausible controls, not independent ground truth.

## Controlled corruption results

2,508 rows = 76 episodes × 11 faults × 3 severities. Full matrices/Wilson intervals: `outputs/corruption_summary.json`; complete row evidence: `outputs/corruption_results.csv`.

Detected at all severities, clean specificity 1.0: `nan_inf`, `duplicate_timestamp`, `timestamp_reorder`, `camera_timestamp_duplicate` — TP=76, FP=0, TN=76, FN=0 per cell.

Severity-dependent: `joint_state_segment_plateau` medium/high recall 75/76 ≈ 0.9868, low recall 0/76; `missing_samples` and `sequence_truncation` low recall 2/76 ≈ 0.0263, medium/high recall 75/76 or 76/76; specificity 1.0.

UNSCORABLE/excluded: `camera_timestamp_offset`, `unit_scaling`, `abrupt_discontinuity`, `sampling_interval_distortion`.

Statistical caveats: complete pilot subset not random; Wilson intervals exploratory; corrupted/clean pairs dependent; no validated real-world sensitivity/specificity claimed.

## Checks ready for Milestone 3C diagnostics

Container/acquisition integrity, numeric finiteness including timestamps, schema dimensions, sequence-length compatibility, exact per-clock-domain timestamp integrity, corroborated joint-state segment plateaus, state availability, and NOT_ASSESSED descriptive continuity/interval statistics.

## Checks requiring additional evidence / NOT_ASSESSED

Unit scaling, abrupt discontinuity, sampling-interval distortion, camera offset without sync mapping, kinematics, calibration, state-command consistency, absolute units, cross-modal synchronization, physical thresholds, individual sensor-channel freezes.

## Verification

Commands:

```bash
python3 -m pytest tests/test_robot_data_testbench.py -q
python3 experiments/cross_embodiment/milestone_3b/run_testbench.py
python3 -m pytest -q
```

Results:
- Robot testbench tests: **18 passed**
- Testbench reproduction: **exit 0** on available DROID data
- Complete S2S suite: **428 passed, 14 warnings in 325.46s**
- Warnings are pre-existing NumPy invalid-value/runtime warnings in unrelated tests plus urllib3 LibreSSL notice; no testbench NumPy invalid-value warnings remained.

## Decision

**CONDITIONAL GO — corrected testbench evidence supports selected robot diagnostics entering Milestone 3C.** This is not robot certification readiness.
