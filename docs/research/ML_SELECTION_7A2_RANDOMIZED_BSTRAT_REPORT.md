# Milestone 7A.2 — Randomized Bstrat Control Audit

**Classification: EXPLORATORY.** This is a follow-up
investigation of the secondary D-vs-Bstrat result observed in
7A/7A.1. It is not a preregistered confirmatory hypothesis and
does not alter the 7A primary result.

## 1. The defect being corrected

7A's `stratified_draw` (`run_experiment_7a.py`) took
`avail[:need]` — the first `need` candidates of a
subject×class stratum in pool order — deterministically. The
RNG only ran on a never-triggered deficit path. All 10 nominal
"draws" per fold were the **identical subset**, and because
pool order follows window index, the subset was the
**earliest ~15% of each stratum's timeline** (mean temporal
fraction 0.149 vs ~0.48–0.50 for arms B and D). The +0.167
D-vs-Bstrat contrast was therefore confounded by temporal
coverage, not a valid composition-controlled comparison.

## 2. Corrected implementation

`experiments/ml_selection_7a2/run_bstrat_random_7a2.py`:

- For each of the same 8 LOSO folds, uses **exactly D's
  subject×class counts** (verified per draw: `Counter` equality
  asserted for all 80 draws).
- Samples **uniformly without replacement within each stratum**
  via `rng.permutation`; never takes sorted prefixes; temporal
  position is not a selection feature.
- **10 independent subset draws per fold** (child seeds drawn
  from a per-fold master RNG, recorded per draw) × **3 model
  seeds** {42,43,44} = **30 runs/fold, 240 runs total** —
  identical structure to Arm B and the defective Bstrat.
- Same frozen model (MLP 54→128→8, SGD lr=0.005, batch=1,
  60 epochs), same normalization-inside-fold, same evaluation
  windows, same budget |D|.
- Arms A, B, C1, C2, D **not rerun**; 7A results are the fixed
  comparator.

## 3. Design adequacy

- Independent subset draws: **80** (10/fold) — same count as
  Arm B's 80.
- Within-fold subset-draw dispersion of draw-mean macro-F1:
  BstratR **0.047** vs Arm B **0.057** — comparable; the design
  separates subset randomness from model-seed randomness
  (mean within-draw seed sd 0.044 vs B's 0.032).
- Statistical unit remains the **held-out subject fold** (8
  clusters); 240 runs are not 240 independent observations.

## 4. Results

### 4.1 Temporal coverage — bias eliminated

| arm | mean temporal fracpos |
|---|---|
| defective Bstrat (7A) | **0.149** (temporal prefix) |
| BstratR draws (7A.2) | **0.693** (range 0.681–0.703 across draw means) |
| D itself | 0.686 |
| full pool | 0.500 |

BstratR's elevated fracpos is **expected, not bias**: matching
D's subject×class composition reproduces D's own temporal
distribution (HAL-CONDITIONAL windows cluster late in each
subject's timeline). Uniform sampling within strata was
verified; the residual 0.693 vs 0.686 is within-stratum noise.
All 80 draw subsets are unique.

### 4.2 Primary contrast — BstratR vs D (paired per fold)

`BstratR − D` macro-F1 (positive = BstratR better):

- **mean Δ = −0.0586**, 95% CI **[−0.0986, −0.0246]**,
  sign-flip permutation **p = 0.0142**
- per-fold diffs: −0.060, −0.053, **−0.173**, +0.023, −0.094,
  −0.046, −0.029, −0.035 → **D better in 7/8 folds**

Equivalently **D − BstratR = +0.059**: the S2S-selected set
outperforms a properly randomized, exactly composition-matched
control by ~+0.06 macro-F1, with the CI excluding zero.

### 4.3 Secondary — BstratR vs B (uniform random)

`BstratR − B` = **−0.0685**, CI [−0.116, −0.024], p = 0.028.
Matching D's (worse-than-average) composition costs ~0.07
macro-F1 relative to uniform random — consistent with the 7A.1
diagnosis that D's composition is intrinsically disadvantaged,
yet D still beats the composition-matched control.

### 4.4 Distribution summaries

- 80 draw-mean F1 values: mean 0.589, sd 0.149, range
  0.324–0.876 (fold-level variation dominates, as expected).
- Within-fold draw sd 0.019–0.073; the D-vs-BstratR gap
  (−0.059 mean) exceeds typical within-fold draw dispersion in
  most folds but the inferential unit is the fold.

## 5. Interpretation — outcome A (exploratory)

Under the milestone's outcome taxonomy:

- **A.** D consistently outperforms correctly randomized,
  exactly composition-matched Bstrat — **observed** (7/8 folds,
  p=0.014 exploratory).
- This supports the hypothesis that S2S-selected windows carry
  information **beyond subject×class composition** — within the
  exploratory, development-exposed, WARNING-grade evidence
  limits of this experiment.
- The earlier +0.167 defective-control result is now explained:
  it mixed a real composition cost with a severe temporal-prefix
  bias. The corrected effect (+0.059) is ~2.8× smaller.
- **The 7A primary null is unchanged**: D vs B remains
  Δ=−0.010, p=0.768. This secondary result does not overturn it
  — BstratR is a *matched-composition* control, not the
  equal-budget uniform-random primary comparator, and the
  analysis is exploratory with n=8 folds.

## 6. Caveats

- Exploratory, post-hoc; no multiplicity correction across the
  contrast family; n=8 subject clusters.
- BstratR matches D's composition *including* its temporal
  skew; it does not isolate temporal-position effects beyond
  composition (by design — it is the strictest available
  composition control).
- subject109 remains excluded (0 label-valid windows).
- No claim of robot or cross-dataset generalization.

## 7. Artifacts

- `experiments/ml_selection_7a2/run_bstrat_random_7a2.py`
- `experiments/ml_selection_7a2/bstrat_random_results_7a2.json`
  (fold summaries, draw seeds/stats, all 240 runs, contrasts)
- `experiments/ml_selection_7a2/bstrat_random_manifests.jsonl`
  (per-window selection records incl. temporal_fracpos,
  record keys, device provenance)
