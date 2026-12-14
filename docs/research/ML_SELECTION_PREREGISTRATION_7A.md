# ML_SELECTION_PREREGISTRATION_7A — frozen before any model outcome

Milestone 7A. This document freezes the research question, data
definition, arms, models, metrics, budgets, seeds and analysis
**before any downstream model is trained or evaluated**. No value
below may be changed after observing results; a deviation requires
a new preregistration and a new experiment.

## 1. Research question

At an **equal training-data budget**, does the S2S-selected subset
of PAMAP2 temporal windows (frozen selection policy
`3g.2.selection.v3.2.2`, foundation package `3G.4.6`) produce better
held-out-subject activity-recognition performance than (a) an
equal-sized uniformly random subset and (b) an equal-sized subset
chosen after conventional non-S2S quality filtering?

Secondary questions: activity/subject coverage retained by S2S
selection; full traceability/reproducibility of the experiment
datasets; performance-vs-volume relationship.

Null outcomes are valid and will be reported as such.

## 2. Prior-art audit conclusion (Phase 1)

The previous PAMAP2 experiment
(`experiments/pamap2_s2s_training_utility_v180.py`,
`results_pamap2_s2s_training_utility_v180_independent.json`):

- Engine: frozen `s2s_physics_v1_3` tier labels — **not** the v3.2.2
  use-case selection and **not** package 3G.4.6.
- "S2S filter" = exclude tier REJECTED (~84% retention), **not** an
  equal-budget selection.
- Random control C was **stratified** by subject×activity to match
  B's retention — not a uniform random subset at equal |D|.
- Model: hand-only 18 features, numpy MLP 18→128→8, lr 0.005,
  60 epochs, per-arm z-normalization.
- LOSO over 8 subjects (subject109 produced 0 windows and was
  silently absent from folds).
- Headline: B-vs-C macro-F1 sign-flip permutation **p = 0.9251**
  (balanced-accuracy p = 0.8406) — a null result under a
  *different, easier* question (keep-vs-drop at ~84% budget).

This experiment is **not** a rerun: it asks whether a ~7%
profile-selected subset beats equal-sized random and
conventionally-filtered subsets under the frozen v3.2.2/3G.4.6
artifacts, with multi-device bundles, manifest traceability and a
foundation reproducibility benchmark. The prior null does not
answer this question; neither does this experiment re-test the old
one.

## 3. Frozen artifacts (hashes in SHA256_INVENTORY_7A.json)

- Selection policy: `3g.2.selection.v3.2.2`
  (`experiments/cross_embodiment/milestone_3g/selection.py`).
- Foundation package: `3G.4.6`
  (`.../milestone_3g4/s2s_foundation_package_3g4_6/`).
- Passports: `passports/passports_v2.jsonl.gz` (31,851 records,
  engine v1.3 per frozen spec `3g.1.0`).
- Views: `views/corpus_views_v3_2_2.json`.
- Row maps: `provenance/source_row_maps_v1.json` (per-subject
  source SHA-256 + exact parsed-row mapping).
- Record index: `passports/passport_record_index_v2.jsonl.gz`.
- Consumer: `milestone_3g4/consumer.py` (read-only; unmodified).
- Source data: `/Users/timbo/S2S_data/pamap2/subject*.dat`
  (hashes recorded in source_row_maps_v1.json).

## 4. Training-example definition

- **Example = temporal window** `(subject, window_index)`: 256
  consecutive parsed rows, non-overlapping, chronological. The
  hand/chest/ankle device streams share the same rows and are
  **never counted as independent examples**.
- Parsed row = line with exactly 54 whitespace-separated numeric
  fields (the passport builder's acceptance rule; row maps verify
  exact correspondence).
- Window validity: finite acc16g+gyro on **all three devices**;
  strictly increasing timestamps.
- Label (data-prep rule, identical to v180): mid-window
  `activityID` ∈ {1,2,3,4,5,6,7,12} mapped to 8 classes, and ≥80%
  of valid in-window activity IDs match the mid label. Raw
  activityID and purity are preserved per window. **Labels are
  never used as S2S selection inputs.**
- Features: per device, per axis of acc16g and gyro:
  mean / std / (max−min) → 6 series × 3 stats × 3 devices =
  **54 features**, computed from raw source rows.

## 5. Subjects, folds, leakage controls

- Subjects: subject101–subject109 as present in source.
- **subject109**: 8,477 parsed rows → 26 temporal windows → **0
  label-valid windows**. It cannot form a test fold and is
  **reported, not silently excluded** (consistent with v180).
- Evaluation: **leave-one-subject-out** over the 8 subjects with
  label-valid data → 8 outer folds.
- Per fold: hold out one subject entirely. Training pool = the
  other 7 subjects' label-valid windows. S2S verdicts are
  segment-local (per-window, computed by the frozen package
  before this experiment); restricting them to training subjects
  cannot leak held-out information. Normalization statistics are
  fit **per arm on that arm's own training subset only** (same
  convention as v180). Hyperparameters are fixed globally; no
  per-fold tuning.
- Test windows are **identical across all arms** within a fold.

## 6. Use-case profile and Arm D definition

Profile: **`human_activity_learning`** (mandatory:
provenance, temporal_integrity, physical_validity,
semantic_observability; embodiment scope human_wearable) — the
only profile matching supervised HAR.

Granularity: **temporal_window** (equivalently
multi_device_bundle; identical membership verified — all 10,617
temporal windows contain all three devices and the bucket counts
match `corpus_views_v3_2_2.json` exactly: 1,021 CONDITIONAL /
3,017 BLOCKED / 6,579 INADMISSIBLE).

**Critical disclosure**: `human_activity_learning` yields **0
ADMISSIBLE** records corpus-wide. Every usable record is
**CONDITIONAL**, gated by `semantic_observability: WARNING`
(labels are unverified experimenter protocol labels →
"label-dependent claims restricted") and usually
`physical_validity: WARNING`. Arm D is therefore defined as the
**CONDITIONAL bucket intersected with label-valid windows** —
using conditional evidence *under its stated restrictions*, not
as universally supported evidence. All claims from this
experiment are restricted accordingly: results characterize
utility under unverified protocol labels and WARNING-grade
physical evidence; they are not claims of verified-label or
clean-physics performance. `BLOCKED_NOT_ESTABLISHED` and
`INADMISSIBLE` records are never used. `NOT_ASSESSED` is never
treated as PASS.

Measured pools (data inspection only, no model outcomes):
label-valid temporal windows total **2,681**; HAL-CONDITIONAL
subset **391** (per-subject 31–95). Per-fold Arm D ≈ 296–360.
Conventional rules pass 2,627/2,681 label-valid windows (98%);
all 391 CONDITIONAL windows pass them.

## 7. Arms (equal budget = |Arm D_fold|)

- **Arm A — full data**: all label-valid training windows of the
  7 training subjects (reference; unequal budget, reported as
  such).
- **Arm B — uniform random**: |D| windows drawn uniformly without
  replacement from the fold's label-valid pool, **K_B = 10
  independent draws** (seeds preregistered below).
- **Arm B-strat — stratified random control**: |D| windows drawn
  to match Arm D's per-(subject × activity-class) counts exactly
  where feasible (K_B = 10 draws), isolating selection quality
  from composition effects.
- **Arm C1 — conventional filtering (natural size)**: label-valid
  pool after non-S2S quality rules: (i) all channels finite
  (already required); (ii) strictly monotonic timestamps;
  (iii) flatline rejection: std < 1e-6 on any acc16g axis;
  (iv) range rejection: |acc16g| > 120 m/s² or |gyro| > 50 rad/s
  on any sample; (v) timestamp-gap rejection: any Δt > 3× the
  window's median Δt. No S2S evidence, no learned filters.
  Reported at natural size (unequal budget) as reference.
- **Arm C2 — conventional + equal budget**: if |C1| > |D|, draw
  |D| windows uniformly from C1 (K_B = 10 draws, same seed
  schedule as Arm B); if |C1| ≤ |D|, use all of C1 and report the
  budget mismatch explicitly.
- **Arm D — S2S selection**: HAL-CONDITIONAL label-valid windows
  of the 7 training subjects (the frozen v3.2.2 verdicts).

## 8. Model and training (frozen)

Reuse the audited v180 learner with widened input:

- Architecture: single-hidden-layer MLP, 54 → 128 (ReLU) → 8,
  He init, numpy implementation identical in structure to
  `pamap2_s2s_training_utility_v180.py` (`MLP`, `softmax`,
  per-sample SGD).
- Optimizer: SGD, lr = 0.005, batch = 1 (per-sample updates),
  epochs = 60 over the arm's training set, no early stopping
  (fixed budget; identical across arms).
- Preprocessing: per-arm z-normalization (mean/std of that arm's
  training features, std floor 1e-8) applied to train and test.
- Training seeds: **{42, 43, 44}** for every arm/run (model init
  + SGD shuffling). Subset-draw seeds are deterministic and
  fold-indexed: Arm B and Arm C2 draws use
  `RandomState(5000 + 100·fold_index + draw_index)`;
  Arm B-strat uses `RandomState(7000 + 100·fold_index +
  draw_index)`; K_B = 10 draws each. Every (arm, draw, seed) is
  a separate run; **no best-run selection** after seeing test
  metrics. Per-fold arm value = mean of that arm's run metrics;
  all run-level metrics are also reported.
- Compute budget: identical update count per run is NOT required
  across arms of different size (that is the point of the budget
  comparison); within an arm, all draws/seeds share the config.

## 9. Outcomes and statistics

Primary (per fold, then across folds):

- Held-out-subject **macro-F1** and **balanced accuracy**.
- Primary contrast: **Arm D vs Arm B** (uniform random, equal
  budget) — paired per-subject differences across the 8 folds,
  mean difference + bootstrap CI (10,000 replicates, seed
  20261213) + sign-flip permutation p-value (10,000 permutations,
  seed 20261213).
- Secondary contrasts: D vs B-strat, D vs C2, D vs A (budget
  reference), B vs C2.

Secondary: per-activity F1, per-subject table, worst-activity F1,
activity coverage of each arm's subset, training-set size,
unique-subject count, performance per training example,
train-time per run.

**Statistical limitation (locked disclosure)**: n = 8 folds →
subject-level inference only; no claim beyond these 8 subjects
and this protocol-label task. Thousands of windows are never
treated as independent observations.

## 10. Reproducibility benchmark (Phase 7, separate deliverable)

For a preregistered sample of windows (all Arm D windows of fold
subject101-held-out + 20 Arm A windows): demonstrate measurable
(metadata/units/fs/missingness/evidence coverage), continuable
(ordering, row continuity, gaps), describable (structured signal
+ annotation description, unknowns explicit), modifiable
(z-normalization transform with recorded params, source hash,
derived hash, deterministic rebuild, lineage), and traceable
(manifest per example: source id+sha, record_key, passport
ordinal+content hash, subject/session, row range, time interval,
verdict+restrictions, selection reason, transformations, fold,
run id). Retrieval/reconstruction demonstrated through the frozen
`consumer.py` without modifying package 3G.4.6.

## 11. Stop conditions (inherited)

Stop and report rather than improvise if: package cannot
reproduce selection membership; no suitable profile (not the
case — documented CONDITIONAL use above); subject separation
cannot be guaranteed; equal-budget arms cannot be constructed;
labels/alignment insufficient; or any result would depend on
post-hoc changes.
