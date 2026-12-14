# 3F.3A.1 — Planned Configuration E Correction (IMU + Derived HR)

**Status:** completed. Separate artifacts; all prior outputs preserved.
**Scope:** exploratory, within-participant, single w19 session.

## 1. What was wrong and what this corrects

The frozen plan (`MILESTONE_3F3_TECHNICAL_PLAN.md` §4.2) defines:

- A = IMU, B = RGB, C = IMU + RGB, D = IMU + RGB + magnetometer,
  **E = IMU + derived HR** (no video, no magnetometer).

The 3F.3A.1 implementation ran `E` as IMU + RGB + HR per a conflicting task
instruction. The audit (`MILESTONE_3F3A1_AUDIT.md` §6) confirmed the
deviation. That result remains in `outputs/experiment_results.json`
unchanged and is labeled **exploratory / non-conformant** — it must not be
cited as the pre-registered E experiment.

This correction registers `E_IMU_HR_PLANNED` = `{imu: True, video: False,
mag: False, hr: True}` → feature blocks `["imu", "hr"]`.
Sensor provenance: IMU block = eight accelerometer/gyroscope streams —
`acc`+`gyr` on each of the four physical devices `sw_l`, `sw_r`, `sp_r`,
`eb_l` (per-device, never merged); HR block = the separate sw_l
`heart_rate_derived_bpm` stream (**derived** BPM, not raw PPG). No
video/RGB and no magnetometer features.

## 2. Matched population (verified before any model run)

- Population: **1,009 windows** — exactly the windows where derived HR is
  available (82 windows excluded, all `missing_hr_samples`; every excluded
  window verified to have imu+video present and hr absent).
- Configs evaluated on **identical windows**: `A` (IMU), `C` (IMU+RGB),
  `E_IMU_HR_PLANNED` (IMU+HR). Train **and** test restricted to the matched
  set for a fully paired comparison.
- `config_window_id_equality: true`; per-config usable = 1,009 each;
  window-ID set sha256 recorded in `matched_population`.
- Frozen folds unchanged (set-level `validate_frozen_allocation` passes;
  allocation not regenerated). Per-fold held-out class coverage after
  filtering: **all 8 classes present in every fold** (`fold_coverage`
  all true) — no rebalancing was needed or performed.

## 3. Results (OOF, macro-averaged; set-level bootstrap CI95)

| Config | Estimator | Macro-F1 | Bal-Acc | Accuracy |
|---|---|---|---|---|
| A matched (IMU) | logreg | 0.9984 | 0.9983 | 0.9980 |
| A matched | hgb | 0.9948 | 0.9951 | 0.9941 |
| C matched (IMU+RGB) | logreg | 1.0000 | 1.0000 | 1.0000 |
| C matched | hgb | 0.9502 | 0.9457 | 0.9554 |
| **E planned (IMU+HR)** | logreg | **0.9972** | 0.9975 | 0.9970 |
| E planned | hgb | 0.9940 | 0.9943 | 0.9931 |

Majority baseline identical across configs (same windows): macro-F1 0.0614.

### Paired comparisons (set-level, identical held-out windows)

Primary comparison = **E planned vs A matched** (isolated HR contribution
relative to the shared IMU base). E vs C is contextual only — different
modality compositions, not an isolated HR effect.

| Estimator | Comparison | Mean Δ accuracy | CI95 |
|---|---|---|---|
| logreg | E vs A | −0.0010 | [−0.0031, 0.0] |
| hgb | E vs A | −0.0009 | [−0.0028, 0.0] |
| logreg | E vs C (contextual) | −0.0031 | [−0.0092, 0.0] |
| hgb | E vs C (contextual) | +0.0455 | [−0.0009, +0.1234] |

## 4. Interpretation (cautious, per protocol)

- E planned does **not** outperform matched A; point deltas are slightly
  negative with CIs touching zero. At this ceiling (A ≈ 0.998), HR's
  incremental benefit is **inconclusive** — equal performance near the
  ceiling cannot demonstrate added value, and the small negative deltas do
  not establish HR is harmful (single acquisition, weak supervision).
- The original non-conformant E (IMU+RGB+HR, macro-F1 1.000) cannot be
  compared to this result as "the same E"; its saturation was driven by the
  IMU+RGB combination, not HR.
- No raw-PPG, synchronization, or certification claims. Derived BPM
  provenance preserved (`heart_rate_derived_bpm`, NOT raw PPG).

## 5. Artifacts

- `outputs/experiment_results_E_imu_hr_matched.json` — full per-fold
  metrics, confusion matrices, per-class recall, bootstrap CIs, paired
  comparisons.
- `outputs/reproducibility_manifest_E_imu_hr_matched.json` — spec version,
  seeds, matched-population hash, model params, results sha256.
- Code: `spec.E_PLANNED_ID`/`MATCHED_CONFIGS`, `metrics.
  paired_set_level_delta`, `runner.run_matched_e`, `runner._matched_population`.
- Tests: `tests/test_mmfit_3f3_e_correction.py` (10 tests) + existing
  `test_mmfit_3f3.py` (18) — all pass.

## 6. Limitations

- Single session, single participant; session-position confound from the
  audit still applies (unchanged by this correction).
- 82/1,091 windows excluded for missing HR — exclusions counted, not
  imputed; matched train+test restriction means the comparison is valid
  only on this subset.
- E vs C remains a different-modality comparison; only E vs A isolates the
  HR increment over the shared IMU base.
- Participant/session generalization, transfer, and certification utility
  remain untested.
