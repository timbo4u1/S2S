# Four-Arm CPU ML Experiment Protocol v1 (DESIGN — not executed)

Prepared under Milestone 6A. **Do not execute** until the detector
preregistration is approved and the detector-validity baseline is
complete. This protocol tests the downstream half of the central
hypothesis: does S2S-filtered training data beat all-data and
matched-random controls?

## 1. Research question

Does removing detector-flagged corrupted windows improve downstream
classification relative to (a) training on everything and (b) a
random-drop control of equal size — and does it approach the clean
oracle?

## 2. Dataset and window representation

- Primary: PAMAP2 hand IMU windows (the dataset with the deepest
  existing certification coverage; 9-subject LOSO precedent exists).
- Window: 256 samples @100 Hz, 6-channel IMU (accel+gyro), matching
  the passport/selection pipeline.
- Features: per-window summary vector (per-axis mean/std/min/max,
  spectral band energies, jerk stats) — fixed BEFORE the experiment;
  no feature selection on held-out subjects.
- Label: activity ID (12-class protocol, matching prior LOSO work).

## 3. Arms

| arm | training set |
|---|---|
| A all-data | every training window, corrupted included |
| B S2S-filtered | windows retained by the locked detector/selection pipeline |
| C random-drop | random subset of A, stratified by subject×class, matched to B's retained count AND composition budget |
| D clean oracle | windows minus injected-corruption ground truth (only defined where injection ground truth exists) |

Budget rule: B, C, D train on the SAME number of windows as the
smallest retained set; A trains on the full set (reported separately
since its budget differs by design — the comparison of interest is
B vs C vs D at equal budget, plus A as the unfiltered reference).

## 4. Splits and injection timing

- Subject-level train/validation/test split (e.g. 6/2/1 or LOSO).
  Subjects are the independent unit — never split windows of one
  subject across train/test.
- Fault injection occurs ONLY in the training partition, AFTER
  splitting, using `FAULT_INJECTION_PROTOCOL_V1.md`.
- The test set contains ZERO injected corruption (clean oracle
  test). A secondary corrupted-test evaluation may be reported but
  is not the primary endpoint.

## 5. Model, training, seeds

- Model: fixed small 1-D CNN or gradient-boosted baseline chosen
  BEFORE the run (proposal: the same architecture family as the
  existing PAMAP2 LOSO classifier for comparability).
- CPU-only. Fixed epochs/steps, fixed optimizer, fixed preprocessing.
- Seeds: ≥3 seeds per arm; report mean±sd and subject-bootstrap CI.
- No hyperparameter search on held-out subjects — parameters frozen
  from the pilot.

## 6. Metrics

- Primary: macro-F1 on the clean held-out-subject test set.
- Secondary: per-class F1, accuracy, calibration.
- Effect size: Δmacro-F1 (B−C) and (B−D); 95% subject-bootstrap CI.
- Target effect size: ≥2 pp macro-F1 for B over C (practical
  significance threshold proposed; rationale: prior fusion effect was
  +4.79 pp, filtering effects in literature are typically 1–5 pp).

## 7. Pilot gate (mandatory before full run)

Verify injected corruption actually degrades the classifier:
train A vs D at matched budget on ONE fold. If A ≈ D
(statistically indistinguishable), STOP — the corruption is not
harmful at this scale and the experiment cannot test the hypothesis.
Do not proceed to the four-arm run.

## 8. Compute/memory estimates

- ~10k windows × 256×6 floats ≈ 60 MB/features — trivial.
- CPU training: minutes per arm per seed; total pilot <1 h,
  full four-arm ×3 seeds ≈ half a day on one CPU.
- Memory <4 GB.

## 9. Prohibitions

- No model/threshold selection using held-out subject results.
- No claiming downstream benefit until B>C AND B approaches D with
  non-overlapping or clearly separated CIs.
- Manifest (§10 deliverable) supplies arm memberships; the 694 MB
  views artifact is never re-parsed per run.
