# Milestone 3F.3A.1 — Implementation Report

**Status:** IMPLEMENTED AND EXECUTED (bounded, exploratory).
**Scope:** MM-Fit w19 classification + modality ablation, configs A–E, per
`MILESTONE_3F3_TECHNICAL_PLAN.md`. No E2, no 3F.3B, no robot work.

This report distinguishes **implementation verification**, **experiment
execution**, and **scientific interpretation**.

---

## 1. Files created

| File | Purpose |
|---|---|
| `milestone_3f3/__init__.py` | package marker |
| `milestone_3f3/spec.py` | frozen spec: population counts, `FROZEN_FOLDS` (plan Appendix B verbatim), window geometry, device/stream layout, config→block map, pre-registered estimators, seeds |
| `milestone_3f3/folds.py` | label loading, deterministic fold assignment, frozen-allocation validation, fold membership, leakage checks |
| `milestone_3f3/features.py` | window iteration, per-stream/per-video/per-HR feature blocks, config matrix assembly, comparable-subset accounting |
| `milestone_3f3/video_features.py` | ffmpeg rawvideo decode → per-frame RGB descriptors, cached **outside** git (`~/S2S_data/mmfit_3f2/features/`) |
| `milestone_3f3/models.py` | estimator factory + majority baseline |
| `milestone_3f3/metrics.py` | confusion matrix, macro-F1/balanced-acc/accuracy, per-class P/R/F1, set-level bootstrap CI, fold spread |
| `milestone_3f3/runner.py` | experiment runner + manifest writer |
| `milestone_3f3/outputs/experiment_results.json` | all metrics (small, machine-readable) |
| `milestone_3f3/outputs/reproducibility_manifest.json` | hashes, spec version, seeds, scope |
| `tests/test_mmfit_3f3.py` | 18 tests (fold integrity, leakage, coverage, features, metrics, real-data integration) |

No existing files were modified. No raw NPY/MP4/labels committed; video
descriptors and any intermediates live under `~/S2S_data/mmfit_3f2/`.

## 2. Pre-implementation verification (plan compliance)

- 26 acquired label sets, **25 classification-eligible**, 8 retained
  activities — verified against `w19_labels.csv` (no header; 26 data rows).
- `lateral_shoulder_raises` (1 set) excluded from classification; retained
  for descriptive/E2 use only.
- Frozen Appendix-B allocation reproduced deterministically (per-activity
  sort by `start_frame`, round-robin F0/F1/F2) **and** hard-verified against
  `spec.FROZEN_FOLDS`; tamper test confirms rejection.
- Fold sizes: F0=9 held-out/16 train, F1=8/17, F2=8/17; every retained
  activity has ≥1 held-out set per fold and ≥2 train sets per fold.

## 3. Implementation verification (tests)

`python3 -m pytest -q tests/test_mmfit_3f3.py tests/test_mmfit_adapter.py
tests/test_cross_embodiment_schema.py
tests/test_cross_embodiment_human_adapter.py`
→ **90 passed, 1 warning (urllib3/OpenSSL notice), 20.80 s**
(python 3.9.6, pytest 8.4.2, sklearn 1.6.1, numpy 1.26.4, scipy 1.13.1)

New tests cover: population counts, frozen-allocation match, deterministic
loading, no set leakage, 8-class coverage every fold, excluded-activity
isolation, tamper rejection, window containment/stride, feature dims +
determinism, structural leakage prohibition (feature functions accept only
signal arrays), config→block membership (mag/hr never in A/B/C), derived-HR
provenance, deterministic metrics, set-level (not window-level) bootstrap,
majority baseline, and real-data integration (skipped without acquisition).

## 4. Experiment execution

**Windows:** 30 frame-index units (~1 s @30 fps), stride 15, fully inside
label sets → **1,091 windows** across 25 eligible sets. Excluded: 1 set
(`lateral_shoulder_raises`). Missing data: 0 stream-sample deficits, 0 video
frame gaps, **82 windows lacking ≥1 HR sample** (config E only).

**Feature definitions (pre-registered, fixed):**

- IMU/mag stream block (20 dims/stream): per axis (X,Y,Z) mean, std, RMS,
  min, max, mean|Δ|; plus vector-magnitude mean/std. Per device acc+gyr
  blocks concatenated in fixed device order `eb_l, sp_r, sw_l, sw_r` —
  devices never merged. IMU block = 8 streams × 20 = **160 dims**.
- Mag block (config D): sp_r mag only, 20 dims.
- Video block: per-frame 73-dim RGB descriptor (64-dim 4×4×4 RGB histogram
  + 6 channel mean/std + luma mean/std/gradient) on 160×90 decode;
  window = mean+std over 30 frames → **146 dims**.
- HR block (config E): sw_l derived BPM window mean/std/min/max → **4 dims**,
  tagged derived-not-raw-PPG.
- Config dims: A=160, B=146, C=306, D=326, E=310.

**Leakage audit:** feature functions accept signal arrays only — no `Frame`,
timestamp, video index, ordinal, within-set position, or set-boundary values
enter any feature. `Frame` is used solely for window membership (±1-frame
association tolerance, per plan). Grouping/split/target/scoring uses label
metadata only. Train-only StandardScaler (logreg) per fold; HGB unscaled;
fixed hyperparameters; no tuning after results.

**Estimators (pre-registered):** majority-class; LogisticRegression
(C=1.0, lbfgs, StandardScaler); HistGradientBoostingClassifier
(200 iters, lr=0.1, 15 leaves, seed=42). Primary metric macro-F1.

**Spec deviation (documented):** task spec defines config E = IMU+RGB+HR;
the plan table listed E = IMU+HR. Implemented per task spec (E = C + HR).

## 5. Results (out-of-fold, 3-fold macro-average; set-level bootstrap CI95)

| Config | Majority macro-F1 | LogReg macro-F1 | HGB macro-F1 | LogReg bal-acc | LogReg acc |
|---|---|---|---|---|---|
| A IMU | 0.042 | **0.998** [0.87,1.0] | 0.992 [0.86,0.997] | 0.998 | 0.998 |
| B Video | 0.042 | **0.970** [0.81,0.997] | 0.765 [0.55,0.87] | 0.968 | 0.971 |
| C IMU+Video | 0.042 | **1.000** [0.88,1.0] | 0.942 [0.74,0.99] | 1.000 | 1.000 |
| D C+Mag | 0.042 | **1.000** [0.88,1.0] | 0.925 [0.73,0.98] | 1.000 | 1.000 |
| E C+HR | 0.061 | **1.000** [0.88,1.0] | 0.954 [0.77,0.99] | 1.000 | 1.000 |

Per-fold logreg macro-F1: A [0.997, 1.000, 1.000]; B [0.911, 0.994, 1.000];
C/D/E [1.000, 1.000, 1.000]. Worst per-class recall (A): bicep_curls
0.988; (B): tricep_extensions 0.836, lunges 0.942, squats 0.968.

**Comparable subsets:** A/B/C/D usable on all 1,091 windows; E on 1,009
(82 HR-missing excluded). Pairwise intersections: A–C, B–C, C–D = 1,091;
C–E, A–E = 1,009.

## 6. Interpretation (scientific — exploratory, within-participant)

- All modalities contain strong activity-classification signal on w19:
  majority baseline macro-F1 0.04–0.06 vs ≥0.97 for every real modality.
- **Modality ranking is ceiling-limited:** IMU-only already reaches 0.998;
  adding video/mag/HR saturates at 1.000 — the experiment cannot resolve
  whether multimodal fusion adds utility *beyond* IMU alone at this metric
  ceiling. Video-only is weakest (0.970) but still far above chance.
- Bounded conclusion supported: *on this single session, per-device IMU
  features alone are sufficient for near-ceiling set-level activity
  classification; RGB video adds no measurable headroom; sparse mag and
  derived HR add none measurable.* No claim about other participants,
  sessions, datasets, or downstream policy training.
- Caveats: single session/collector; set-level weak supervision; possible
  session-position-correlated appearance in video features (activities
  occur at distinct times — a known single-session confound, not correctable
  without more sessions); UNKNOWN units; HR coverage gaps; ±1-frame
  association tolerance.

## 7. Limitations and blockers

- No pretrained models/weights used (per spec); classical features only.
- Video decode via ffmpeg rawvideo pipe (no cv2/av in env) — worked;
  descriptors cached outside repo.
- Config E deviation from plan table documented above.
- Full S2S suite not rerun end-to-end for this milestone; focused relevant
  tests pass (90). Unrelated timing-sensitive tests were not exercised.
