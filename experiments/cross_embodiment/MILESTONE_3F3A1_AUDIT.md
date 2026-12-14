# Milestone 3F.3A.1 — Independent Audit and Protocol-Conformance Review

**Mode:** read-only audit. No implementation, plan, or working-tree changes.
**Date basis:** branch `feat/cross-embodiment-mmfit-3f2b` @ `07bf577fa`;
working tree = 74 status entries (1 modified readiness matrix + untracked
milestone trees incl. new `milestone_3f3/` and `tests/test_mmfit_3f3.py`).

## 1. Files inspected

`MILESTONE_3F3_TECHNICAL_PLAN.md`; `milestone_3f3/{spec,folds,features,
video_features,models,metrics,runner}.py`; `outputs/experiment_results.json`;
`outputs/reproducibility_manifest.json`; `IMPLEMENTATION_REPORT.md`;
`tests/test_mmfit_3f3.py`; plus `milestone_3f2b/mmfit_adapter.py` (loader
reuse), `milestone_3f2a/verification/{frame_index_mapping,
frame_correspondence,label_audit}.csv/json`, and the raw w19 label/NPY
structures (direct inspection).

## 2. Fold and window integrity — VERIFIED

- Population: 26 sets / 25 eligible / 8 retained activities; excluded set
  `lateral_shoulder_raises` [52134,52560] produces zero windows.
- `validate_frozen_allocation` asserts computed assignment == `spec.FROZEN_FOLDS`
  (Appendix B verbatim); independent tamper test rejects perturbation.
- Windows: 1,091 total; unique IDs; per-fold held-out windows 396/355/340;
  sets atomic (train∩test = ∅ per fold); window ranges ordered and contained
  within set bounds; no cross-set overlap (sets are non-overlapping).
- Each eligible window receives exactly one OOF prediction per config
  (fold masks partition the matrix; verified by recomputation).

## 3. Feature-leakage findings — NO LEAKAGE FOUND

- `_stream_features`/`_hr_features`/`_video_window_features` accept signal
  arrays only; structural test enforces no frame/time/index/ordinal params.
- `Frame` (col 0) is used solely by `_select_range` for window *membership*
  (target/scoring-side use, permitted by plan §4.2 prohibition list).
- Video descriptors are pure RGB statistics (64-dim 4×4×4 histogram +
  channel/luma stats + gradient); frame index used only to slice the
  descriptor array — the declared acquisition association, not a feature.
- StandardScaler is inside a per-fold pipeline fit on train rows only;
  HGB unscaled; no fitted transform sees held-out data.
- Minor disclosure: wearable `Frame` max = 52561 vs video max index 52560 —
  a possible +1 (1-based) offset between IMU and video window membership.
  Within the declared ±1-frame (~33 ms) association tolerance; negligible
  for 30-frame windows; not leakage.

## 4. Metric and bootstrap verification — VERIFIED

- Independent recomputation of config A logreg **and** hgb, all 3 folds:
  every saved per-fold macro-F1 and n matches to <1e-9.
- `classification_metrics`: deterministic; absent classes yield support=0 /
  P=R=F1=0 consistently (cannot occur here — all 8 classes present in every
  fold's train and test, verified).
- Aggregate = pooled OOF predictions (each window predicted exactly once);
  fold spread = mean/std over 3 folds; majority baseline = modal train class.
- `set_level_bootstrap` resamples the 25 **sets** (not windows) with
  replacement, percentile CI95, fixed seed — verified deterministic on
  repeat; all 25 sets retain ≥1 usable window even in config E, so the
  bootstrap denominator is consistent across configs.

## 5. Video association and session-confound assessment

- Video path is sound: ffmpeg rawvideo decode → per-frame descriptors →
  window mean+std; cache keyed by video sha256 (`8f387910…`, matches plan).
- Confounds **not excludable** from current outputs: (a) session-position/
  chronological effects — activities occupy distinct time ranges and video
  global appearance (color histogram of the whole scene) could partially
  encode session phase; (b) static-camera background is constant so it
  cannot alone discriminate, but posture/scene changes are genuine signal
  entangled with activity; (c) 50 % window overlap makes window-level
  predictions correlated — mitigated by set-level bootstrap but window-level
  metrics still overweight large sets; (d) set-label weak supervision
  (rests/transitions inside set ranges inherit the label).
- Per-set diagnostic (recomputed OOF, config A logreg): **24/25 sets at
  100 % window accuracy; worst set21 (bicep_curls) 95.5 %** — errors are
  rare and set-localized, consistent with genuine within-session
  separability rather than a pipeline artifact.
- The near-ceiling scores remain **plausible** for gross exercise
  classification (kinesically distinct activities, 100–210 Hz IMU), but the
  session-position confound cannot be ruled out without additional
  diagnostics. Proposed follow-ups (not run): temporal-block holdout
  (train early sets → test late sets per activity), video-descriptor
  ablation removing global histogram, label-shuffle negative control,
  per-repetition consistency check.

## 6. Configuration E deviation — CONFIRMED NON-CONFORMANT

- **Plan (frozen):** E = IMU + derived HR — sources "All of A +
  `w19_sw_l_hr.npy`"; no video (plan §4.2 table row E, §9.1 gate E).
- **Implemented:** E = IMU + RGB video + derived HR (spec.CONFIGS["E"]
  `{imu,video,hr}`), following the 3F.3A.1 task instruction which listed
  "E. IMU + RGB + derived HR" — a conflict between task text and frozen plan.
- **Determination:** the run does **not** conform to the frozen plan; the
  reported E result (macro-F1 1.000 on 1,009 windows) is **not** the
  pre-registered E experiment and must not be cited as such. The plan was
  correctly not retro-edited; `spec.py` documents the deviation.
- **Corrected E (prepared, NOT executed — audit is read-only):**
  config `{imu: True, video: False, mag: False, hr: True}` → blocks
  `[imu, hr]`; usable windows = IMU∩HR = the same **1,009** HR-eligible
  windows (imu present everywhere; 82 HR-missing excluded, already counted).
  Required comparison: corrected-E vs **C restricted to the same 1,009
  windows** (C's full-population 1,091 result preserved separately).
  Source data confirmed available (`w19_sw_l_hr.npy` sha256 `5e236b0b…`).
  Minimal patch: add a spec entry (e.g., `E_plan`) + a restricted-subset
  comparison path writing to a **new** output file — original E outputs
  must not be overwritten.

## 7. Regression tests

`python3 -m pytest tests/ -q` → **586 collected, 585 passed, 1 failed,
14 warnings, 205.83 s** (python 3.9.6, pytest 8.4.2).

- Sole failure: `tests/test_sensor_freeze.py::test_latency_budget` —
  5.18 ms vs strict <5 ms. **Unrelated, timing-sensitive**; identical
  failure mode documented historically in 3F.2B (5.12 ms then; five isolated
  rechecks passed). Not caused by 3F.3; no threshold weakened.
- Focused 3F.3 tests: 18/18 pass; real-data integration tests ran against
  the actual w19 acquisition.

## 8. Recommended minimal corrections

1. **Config E:** add corrected `{imu,hr}` run + C-on-1,009 comparison to a
   separate output; relabel existing E result "E′ = IMU+RGB+HR (task-spec
   variant, non-plan)". Do not overwrite `experiment_results.json`.
2. **Cosmetic:** `test_classification_metrics_deterministic` contains a
   tautological `pytest.approx(... if False else ...)` assertion — replace
   with a hand-computed expected value.
3. **Optional follow-up diagnostics** (separate task, not corrections):
   temporal-block holdout, video-ablation, shuffle negative control.

No other defects found.

## 9. Scientific conclusions and limitations

- **Established:** within this single w19 session, per-device IMU features
  alone give near-ceiling set-level activity classification (logreg macro-F1
  0.998, set-level bootstrap CI95 [0.87, 1.0]); video-only 0.970; every
  modality far exceeds the majority baseline (0.04–0.06).
- **Not established:** added-modality benefit — C/D/E saturate at 1.000, so
  fusion utility is ceiling-limited/inconclusive; the E result additionally
  does not correspond to the planned configuration.
- **Plausibility:** scores are consistent with genuine within-session
  exercise separability, but session-position/appearance confounds cannot
  be excluded; confidence intervals are wide at the low end ([0.87,1.0])
  reflecting only 3 folds / 25 sets.
- **Untested:** participant/session generalization (LOSO NOT_FEASIBLE),
  other datasets, downstream policy or certification utility — classification
  accuracy here says nothing about S2S certification effectiveness.

## 10. Working-tree preservation

Confirmed: branch unchanged (`feat/cross-embodiment-mmfit-3f2b` @
`07bf577fa`); readiness-matrix modification intact; all untracked 3B–3E
trees, the 3F.3 plan, and all 3F.3A.1 outputs preserved byte-for-byte; the
only new file is this audit report. No staging, commits, pushes, or PRs.
