# ML_SELECTION_EXPERIMENT_7A_REPORT

Milestone 7A — S2S data-foundation + downstream selection-utility
experiment on PAMAP2. Preregistered in
`ML_SELECTION_PREREGISTRATION_7A.md` (frozen before any model
outcome; hash in `SHA256_INVENTORY_7A.json`).

**Bottom line: the primary hypothesis is NOT supported.** At an
equal ~13% training budget, S2S-selected windows do not beat
uniformly random windows on held-out-subject macro-F1
(Δ = −0.010, 95% CI [−0.071, +0.047], permutation p = 0.768).
They also do not beat conventional-filter-then-random
(Δ = −0.009, p = 0.795). The one significant positive contrast —
D vs composition-matched stratified random (+0.167, p = 0.008) —
reflects composition cost, not selection quality per se (see §5).
This is a valid, honest null result on development-exposed data.

## 1. What was frozen and verified

- Selection policy `3g.2.selection.v3.2.2`
  (`selection.py` sha256 `f42cd6c9…`), unmodified.
- Foundation package `3G.4.6` (`manifest.json` sha256
  `f724a1dc…`), unmodified; consumer integrity VERIFIED (15
  artifacts) at benchmark time.
- Passports `passports_v2.jsonl.gz` sha256 `afcf50c3…`
  (31,851 records, assessment engine `s2s_physics_v1_3`,
  passport_version 3g.2.0 — the engine actually represented in
  the frozen artifacts; no 6B.7 detector is integrated).
- Views `corpus_views_v3_2_2.json` sha256 `f63dc2b1…`.
- Source row maps sha256 `42d2a047…`; source pointers sha256
  `a8da38a1…`; record index sha256 `fd54cca0…`.
- Prior experiment artifacts hashed and preserved:
  `pamap2_s2s_training_utility_v180_independent.py` (`6c31f550…`),
  results JSON (`a3b9b70e…`).

## 2. Prior-experiment audit (Phase 1 conclusion)

The historical "p = .93" result
(`results_pamap2_s2s_training_utility_v180_independent.json`)
used: engine `s2s_physics_v1_3` **tier labels** (not the v3.2.2
use-case selection, not package 3G.4.6); a keep-vs-drop filter
at ~84% retention (not equal-budget selection); a **stratified**
random control matched to the filtered set's composition; a
hand-only 18-feature MLP; LOSO over 8 subjects. It answered a
different, easier question. This experiment is therefore not a
rerun: different selection semantics (CONDITIONAL bucket under
`human_activity_learning`), different granularity (temporal
windows bundling 3 devices), different budget (~13%), different
controls (uniform + stratified + conventional), 54-feature
input, full manifest traceability, and a foundation
reproducibility benchmark. Neither result substitutes for the
other.

## 3. Dataset and split integrity

- Training example = temporal window `(subject, window_index)`:
  256 consecutive parsed rows, non-overlapping; the hand/chest/
  ankle device records are never counted independently.
- Label-valid windows (mid-label mapped + ≥80% purity, v180
  rule): **2,681** across 8 subjects (subject101–108).
  **subject109: 26 temporal windows, 0 label-valid** — reported,
  not silently excluded (cannot form a test fold).
- HAL verdicts (worst-of 3 device passports, recomputed from
  passports): INADMISSIBLE 2,290 / CONDITIONAL 391 /
  ADMISSIBLE 0 / BLOCKED 0 among label-valid windows. Bucket
  counts match `corpus_views_v3_2_2.json` exactly, and all 391
  CONDITIONAL ids are members of the published 1,021-id
  conditional set (the remainder are non-label-valid windows).
- **Arm D = the 391 CONDITIONAL windows** (~13% of label-valid
  pool; per-fold train n_D = 296–360). All CONDITIONAL evidence
  carries `semantic_observability: WARNING`
  (PROTOCOL_LABEL_UNVERIFIED) and usually
  `physical_validity: WARNING`; results are restricted to
  unverified-label, WARNING-grade-evidence conditions.
- 8-fold LOSO; held-out subject excluded from selection,
  normalization, training, and tuning; identical test windows
  across arms; per-arm-subset z-normalization.

## 4. Arms and frozen training config

A = all label-valid train windows (~2,300/fold); B = |D| uniform
draws (10 draws × seeds {42,43,44}); Bstrat = |D| draws matching
D's (subject×class) counts; C1 = conventional-filtered pool at
natural size (2,254–2,336/fold — the rules pass 98% of windows);
C2 = |D| draws from C1; D = CONDITIONAL set. Model: MLP
54→128→8, SGD lr 0.005, batch 1, 60 epochs, no early stopping —
the audited v180 learner widened to 54 inputs. 792 runs total
(8 folds × 99). Runtime ≈ 24 min CPU. Full config + seeds in
`experiment_results_7a.json → config`.

## 5. Results

### Primary contrasts (per-fold arm means, macro-F1)

| contrast | mean Δ | 95% CI | perm p |
|---|---|---|---|
| **D vs B (uniform random, equal budget)** | **−0.010** | [−0.071, +0.047] | **0.768** |
| D vs Bstrat (composition-matched) | +0.167 | [+0.140, +0.195] | 0.008 |
| D vs C2 (conventional + equal budget) | −0.009 | [−0.070, +0.052] | 0.795 |
| D vs A (full data, ~7× budget) | −0.044 | [−0.107, +0.029] | 0.276 |
| B vs C2 | +0.001 | [−0.015, +0.019] | 0.884 |

Balanced accuracy: D vs B +0.021 [−0.002, +0.044] p=0.145;
D vs Bstrat +0.160 p=0.008; D vs A −0.029 p=0.180.

Per-fold macro-F1 (D vs B mean±sd across 30 vs 3 runs):

| test subj | A | C1 | D | B | Bstrat | C2 |
|---|---|---|---|---|---|---|
| 101 | .438 | .469 | .441 | .571 | .329 | .533 |
| 102 | .576 | .574 | .571 | .625 | .351 | .618 |
| 103 | .547 | .559 | .710 | .613 | .496 | .631 |
| 104 | .823 | .819 | .654 | .786 | .546 | .817 |
| 105 | .792 | .701 | .717 | .675 | .510 | .668 |
| 106 | .884 | .883 | .881 | .805 | .731 | .765 |
| 107 | .862 | .827 | .736 | .770 | .568 | .782 |
| 108 | .610 | .614 | .473 | .418 | .314 | .437 |

### Interpretation

1. **Primary hypothesis rejected (null).** S2S-selected data at
   ~13% budget performs statistically indistinguishably from
   uniform random subsets of the same size (p = 0.77). Per-subject
   diffs are mixed in sign (D wins folds 103/105/106-ish,
   loses 104/107/108) — no consistent subject-level benefit.
2. **Conventional filtering ≈ random here.** C1 retains 98% of
   label-valid windows (PAMAP2 is already clean at window level),
   so C2 is nearly identical to B; D ≈ C2 confirms selection adds
   nothing *measurable* over chance composition at this budget.
3. **D > Bstrat is a composition effect, not selection quality.**
   Bstrat exactly matches D's (subject×class) counts — which are
   skewed toward CYCLING (18% vs 7% pool) and STAIRS (32% vs
   15%) and away from LYING/SITTING. That composition is
   intrinsically costly (Bstrat is the worst arm everywhere),
   yet D still beats it by +0.167 — the only evidence that
   *which* windows within a stratum matters. It does not rescue
   the primary contrast.
4. **D vs A**: full data retains a ~0.04 macro-F1 edge on
   average (n.s.) — consistent with "selection reduces volume
   without improving performance" (a permitted null).
5. **Per-activity** (fold-mean F1, D vs A): D is at/above A on
   STANDING (.69/.66), NORDIC-tracking mixed, but below A on
   SITTING (.56/.73), CYCLING (.65/.74), WALKING (.55/.62).
   RUNNING is the worst class for every arm (.08–.31) — small
   counts (49 pool windows) dominate. No activity shows a
   consistent D advantage.
6. **Coverage**: D retains all 8 classes and all 8 subjects at
   ~13% volume — the "maintain coverage while reducing volume"
   secondary hypothesis is supported as a *property of the
   subset*, though it did not convert to accuracy.

## 6. Statistical limitations (locked disclosure)

n = 8 subject-level folds → subject-cluster inference only;
10k-replicate bootstrap CI and sign-flip permutation on 8 paired
differences have minimal resolution (min attainable p ≈ 0.008).
All windows are development-exposed PAMAP2 data; results do not
generalize to other datasets, to verified labels, or to robot
training. Three training seeds per deterministic subset and 10
random draws per random arm bound but do not eliminate
subset/seed variance (visible in arm SDs).

## 7. Reproducibility

- `build_dataset_7a.py` → `windows_index.jsonl` (2,681 records,
  complete 3-device passport refs), `features_*.npz`,
  `dataset_summary.json`.
- `run_experiment_7a.py` → `experiment_results_7a.json`
  (678 runs, per-run + per-fold metrics, contrasts) and
  `selection_manifests.jsonl` (122,003 per-subset records with
  record_key, passport ordinal, content hash, verdict,
  restrictions, row range, time interval, fold, draw).
  *Integrity note*: an early builder bug dropped device refs for
  non-CONDitional windows; manifests were repaired in place by
  `fix_manifests_devices.py` (33,063 records patched, 0 missing
  keys, membership unchanged). All CONDITIONAL/Arm-D records were
  unaffected.
- `foundation_benchmark_7a.py` → `foundation_benchmark_7a.json`
  (see `S2S_DATA_FOUNDATION_BENCHMARK_7A.md`).
- `SHA256_INVENTORY_7A.json` — full artifact hashes.

## 8. What this experiment teaches

- S2S v3.2.2/3G.4.6 selection is **reproducible and
  traceable** (benchmarked separately) but, on this task and
  budget, its CONDITIONAL subset confers **no measurable
  downstream advantage** over equal-size random data.
- The binding constraint is likely the evidence grade: every
  usable record is CONDITIONAL on unverified protocol labels and
  WARNING physical evidence — the policy correctly refuses to
  claim more, and the experiment shows why that caution matters.
- Conventional defect filtering is a weak baseline on clean
  wearable window data; S2S's value proposition here rests on
  provenance/traceability/selection-contract properties rather
  than accuracy lift.
- Open question for future work: whether selection helps at
  other budgets, other use-case profiles (e.g.
  `inertial_movement_pretraining`, which DOES yield ADMISSIBLE
  records), noisier corpora, or verified-label tasks.
