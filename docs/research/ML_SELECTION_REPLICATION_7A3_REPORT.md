# ML Selection Replication — Milestone 7A.3 Report

Independent replication of the Milestone 7A.2 exploratory finding
on **RealWorld HAR 2016** — a second, previously unexposed dataset.
Preregistration: `ML_SELECTION_PREREGISTRATION_7A3.md` (locked
before any model outcome). PAMAP2 7A/7A.1/7A.2 results are frozen
reference and are unchanged.

## 1. Design (as preregistered)

- Dataset: RealWorld HAR 2016, 15 subjects, 8 activity sessions,
  chest/forearm/shin merged acc+gyro streams, 128-sample
  non-overlapping temporal windows (~2.56 s @ ~50 Hz).
- Example unit: (subject, session, ordinal) window shared across
  the three positions → **54-dim** features (18/device).
- 15 LOSO folds; pool ≈ 21.1k–21.9k windows/fold; D ≈ 5.4k–5.9k.
- Arms: A (all), B (|D| uniform random, 10 draws × 3 seeds),
  C (conventional-pass pool, natural size, 3 seeds),
  D (HAL-CONDITIONAL, 3 seeds), E (|D| composition-matched random,
  10 draws × 3 seeds). Model identical to 7A
  (MLP 54→128→8, SGD lr .005, batch 1, 60 epochs, seeds 42/43/44).
- **1,035 model runs** total (45 each for A/C/D; 450 each for B/E).

## 2. Primary result — D vs E (preregistered)

| metric | value |
|---|---|
| mean paired Δ macro-F1 (D − E) | **+0.0381** |
| bootstrap 95% CI | **[+0.0063, +0.0702]** |
| sign-flip permutation p | **0.0408** |
| effect size (Cohen's d_z) | 0.58 |
| folds with D > E | **12 / 15** |
| balanced-accuracy Δ | see `experiment_results_7a3.json` |

**The 7A.2 exploratory signal replicates.** S2S-selected windows
outperform random windows drawn from exactly the same
subject×class strata, at equal budget, on an independent dataset
and independent subjects. The earlier +0.059 (PAMAP2) and +0.038
(RealWorld) are consistent in direction and magnitude.

Per-fold D−E diffs range −0.069 (s14) to +0.150 (s6); negative in
3 folds (s1, s5, s14). Effect is modest and not uniform — with
n = 15 subjects the CI is wide; this is evidence of a real but
small average advantage, not a large one.

## 3. Secondary comparisons (preregistered)

| contrast | Δ macro-F1 | 95% CI | p |
|---|---|---|---|
| D vs B (uniform random, equal n) | −0.0119 | [−0.056, +0.029] | 0.608 |
| D vs C (conventional filter) | +0.0032 | [−0.061, +0.065] | 0.930 |
| D vs A (full data) | −0.0266 | [−0.070, +0.015] | 0.267 |
| **B vs E (composition effect)** | **+0.0501** | **[+0.023, +0.080]** | **0.0023** |

Interpretation:

- **D vs B null** replicates the 7A primary null on a second
  dataset: at equal budget, S2S selection is not distinguishable
  from uniform random when composition is unconstrained.
- **B vs E positive**: uniform-random composition *beats* D's
  subject×class composition by ~0.05. S2S selection concentrates
  on strata that are, on average, slightly less informative than
  the uniform mix — yet *within* those strata its chosen windows
  are better than random draws (the D−E effect). The two effects
  partially offset, which is why D≈B overall.
- **D vs A negative-leaning null**: full data still trends better;
  selection's value is budget-constrained efficiency, not
  maximum accuracy.
- **D vs C**: not informative — the conventional filter retained
  only ~145–220 windows/fold (≪ |D| ≈ 5.5k) because the preregistered
  gap rule (Δt > 3× median) rejects nearly all RealWorld windows
  (ms-timestamp jitter + session-boundary gaps). Same rule as 7A;
  budget mismatch reported, not repaired post hoc.

## 4. Control validity checks

- E composition match: asserted exact (subject,class) equality to
  D for all 150 draws (10 × 15 folds); unique windows verified.
- Temporal position: D and E temporal-position distributions are
  essentially identical — per-fold mean fracpos ≈ 0.51 for both,
  decile CDFs match within noise (`temporal_position_stats.json`).
  The D advantage is therefore **not** a temporal-selection
  artifact (unlike the defective 7A Bstrat).
- Labels never entered S2S selection; E strata use labels only for
  the control's own matching, exactly as preregistered.
- Held-out subject excluded from pool, selection, and
  normalization in every fold.

## 5. Statistical caveats

- n = 15 subject folds; repeated draws/seeds are averaged within
  fold and do not inflate n. Bootstrap CI and permutation p treat
  folds as the unit.
- p = 0.041 is marginal; the result would not survive a strict
  multiple-comparison correction across all contrasts. Classified
  as **preregistered primary, modest evidence** — direction
  consistent with 7A.2 but each dataset alone is underpowered.
- Per-activity (per-class) F1 is in `experiment_results_7a3.json`
  → `folds[].arms.*.per_class_f1_mean`.

## 6. What this establishes

1. The S2S foundation **portability** claim now has a second,
   independent dataset instance (see
   `S2S_CROSS_DATASET_FOUNDATION_7A3.md`).
2. The selection-utility hypothesis — S2S picks windows carrying
   information beyond subject×class composition — now has
   **two-dataset convergent evidence** (PAMAP2 exploratory
   +0.059; RealWorld preregistered-primary +0.038, p=0.041).
   Combined evidence is stronger than either alone, though both
   remain modest-n results.
3. The primary "S2S vs unconstrained random" question remains a
   **null on both datasets** — selection does not beat uniform
   random at equal budget when composition is free.
4. The B-vs-E composition penalty is a new, dataset-consistent
   observation worth a dedicated look (does S2S systematically
   over-concentrate in hard strata?).

## 7. Files

- `experiments/ml_selection_7a3/run_experiment_7a3.py`
- `experiments/ml_selection_7a3/experiment_results_7a3.json`
  (1,035 runs, fold summaries, contrasts, per-class F1)
- `experiments/ml_selection_7a3/selection_manifests_7a3.jsonl`
  (every selected window per arm/draw/fold with segment_ids)
- `experiments/ml_selection_7a3/temporal_position_stats.json`
- `experiments/ml_selection_7a3/windows_index.jsonl`,
  `features_s*.npz`, `dataset_summary.json`
- `experiments/ml_selection_7a3/retrieval_proof_7a3.py/.json`
- `experiments/ml_selection_7a3/DATASET_EXPOSURE_INVENTORY_7A3.json`
- `experiments/cross_embodiment/milestone_realworld/` (adapter,
  runners, builders, consumer, package)
