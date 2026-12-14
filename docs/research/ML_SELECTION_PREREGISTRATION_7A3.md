# ML Selection Preregistration — Milestone 7A.3

**Status: LOCKED before any model outcomes on RealWorld HAR were
generated.** This document freezes the replication design. It may
not be changed after outcomes are observed; amendments require a
new dated section appended below the lock line.

## 1. Purpose

Independent replication of the Milestone 7A.2 exploratory finding
that S2S selection (arm D) outperforms a randomized,
composition-matched control (BstratR, renamed **E** here) on
PAMAP2. The PAMAP2 results are frozen reference only:

- Primary (7A): D vs B = −0.010 macro-F1, p = 0.768 (null).
- Exploratory (7A.2): D vs BstratR = +0.059, CI [−0.099, −0.025]→
  D better, p = 0.014, 7/8 folds.

This milestone asks whether that secondary signal replicates on a
second, previously unexposed dataset.

## 2. Dataset

**RealWorld HAR 2016** (University of Mannheim, DWS;
Sztyler & Stuckenschmidt, PerCom 2016). Qualification record:
`DATASET_QUALIFICATION_7A3.md`. Prior S2S exposure: none.

- 15 subjects, leave-one-subject-out → up to 15 folds.
- 8 activity sessions per subject (~10 min each; jumping ~1.7 min),
  video-annotated, activity-dedicated.
- Positions used: **chest, forearm, shin** (pre-registered subset
  of the 7 recorded; bounds compute, mirrors PAMAP2
  arm/torso/leg structure).
- acc + gyro merged per position into deterministic CSV artifacts;
  ~50 Hz; 128-sample non-overlapping windows ≈ 2.56 s
  (matches PAMAP2 256@100 Hz duration).
- Labels = session activity (8 classes). S2S selection never sees
  labels.

Excluded datasets: PAMAP2, WISDM, Opportunity, DSADS, C-MHAD,
NinaPro, MM-Fit (exposed); REALDISP (reserved for 6B.7); UCI HAR
(exposed).

## 3. Training-example definition

- Temporal window = (subject, session, ordinal): 128 consecutive
  parsed merged-CSV rows, non-overlapping, chronological, shared
  across the three position streams. A window is kept only when
  all three streams have that ordinal. The three position records
  are never counted as independent examples.
- Label = session activity; purity 1.0 by construction.
- Features: per device, per axis — acc and gyro mean/std/range →
  18 × 3 = 54 dims (same featurization as 7A).
- Conventional quality flags per window: flatline (any acc-axis
  std < 1e-6), range (|acc| > 120 or |gyro| > 50), gap
  (Δt > 3× median Δt). Same thresholds as 7A.
- S2S verdict per window: worst-of the three position passports'
  `human_activity_learning` verdict under frozen selection policy
  `3g.2.selection.v3.2.2`.

## 4. Arms (per fold)

Training pool = all label-valid windows of the 14 training
subjects. Held-out subject excluded from selection,
normalization, and training.

| arm | definition | runs |
|---|---|---|
| A | all pool windows | 3 seeds |
| B | \|D\| uniform-random windows from pool, 10 independent draws | 10×3 |
| C | conventional-pass pool, natural size | 3 seeds |
| D | windows with HAL verdict CONDITIONAL | 3 seeds |
| E | \|D\| windows, uniform without replacement within each (subject,class) stratum matching D's exact counts; 10 independent draws, child seeds from per-fold master RNG | 10×3 |

E never selects the first N of a sorted list; temporal position
is never a selection feature. Exact (subject,class) composition
match to D is asserted for every draw. The complete
temporal-position distribution (decile CDF) of E draws and of D
is recorded per fold.

## 5. Model and training (frozen, identical to 7A)

- MLP 54→128→8, ReLU, softmax; SGD lr=0.005, batch=1,
  60 epochs, per-arm-subset z-normalization (train-fold stats
  only).
- Model seeds {42, 43, 44}.
- Metrics: macro-F1 (primary), balanced accuracy, per-class F1,
  worst-class F1.
- No arm is selected post hoc; no test outcome is inspected
  before all runs complete.

## 6. Statistical analysis

- Primary comparison: **D vs E** on paired per-fold
  macro-F1_mean differences (subject = statistical unit).
- Report mean diff, bootstrap 95% CI (10,000 resamples, seed
  20261213), sign-flip permutation p (10,000), per-fold diffs,
  effect size.
- Secondary: D vs B, D vs C, D vs A, B vs E (composition effect).
- E draws and model seeds are repeated measures within a fold —
  they do not inflate the subject-level n. n = number of subjects
  with data (≤15); small-n limitation reported explicitly.
- A non-significant result is reported as non-significant; no
  equivalence claim without an equivalence test.

## 7. Interpretation rules

- Replication support: D > E with CI excluding 0 and consistent
  direction across folds.
- Null: CI includes 0 — reported as failure to replicate; the
  7A.2 PAMAP2 signal remains exploratory and dataset-specific.
- D < E: reported honestly; suggests S2S selection may discard
  useful within-stratum examples on this dataset.
- The PAMAP2 7A primary null and 7A.2 exploratory result remain
  frozen and are not revised by this experiment.

## 8. Foundation benchmark (separate from ML utility)

On RealWorld the package must demonstrate: measurable, describable,
continuable, modifiable, traceable, consumer-retrievable — via the
`3g.4.7-realworld` package contract and `RealWorldPackage`
consumer, with exact-row retrieval proof on actual sources.

## 9. Restrictions honoured

Selection policy v3.2.2, package 3G.4.6, consumer 3G.4.7, and all
PAMAP2 7A/7A.1/7A.2 artifacts are unmodified. No activity labels
enter S2S selection. No Git actions. REALDISP untouched.
