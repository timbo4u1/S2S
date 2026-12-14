# ML_SELECTION_7A1_STATISTICAL_AUDIT

Audit of the Milestone 7A four-arm selection experiment. All
numbers independently recomputed from
`experiments/ml_selection_7a/experiment_results_7a.json` and
`selection_manifests.jsonl`; no model was retrained. Machine-
readable composition tables: `experiments/ml_selection_7a/
bstrat_composition_7a1.json` (per-fold subject×class counts for
pool / D / B / Bstrat / C2).

## 1. Primary contrast reproduction — VERIFIED

Recomputed from per-fold arm means (macro-F1):

- 8 folds, held-out subjects subject101–subject108.
  **subject109: 0 label-valid windows** — correctly absent from
  folds, reported not excluded.
- Per-fold paired differences D−B:
  [−0.130, −0.054, +0.097, −0.131, +0.042, +0.077, −0.033,
  +0.054] → mean **−0.00996**, matching the reported −0.010.
- 10,000-replicate bootstrap (seed 20261213) →
  95% CI **[−0.0708, +0.0468]** — reproduced exactly.
- 10,000 sign-flip permutations → **p = 0.7677** — reproduced.
- Arm sizes per fold: n_D = 296–360; B/C2 draws = n_D exactly;
  A ≈ 2,303–2,386; C1 ≈ 2,254–2,336. Equal-budget arms verified.
- Statistical unit = fold-level subject means of arm run-means
  (D: 3 seeds; B/C2/Bstrat: 10 draws × 3 seeds = 30 runs).
  **792 runs ≠ 792 independent observations** — runs share
  subsets/seeds; inference is over 8 subject clusters only.
- Macro-F1: per-class F1 over classes with tp+fp+fn>0, averaged;
  identical implementation across arms (same code path).

**The primary null stands unchanged**: no evidence S2S selection
beats uniform random at equal budget. The CI does NOT exclude a
benefit up to ≈ +0.047 macro-F1 — it is a wide interval on n=8;
this is *absence of evidence*, **not** evidence of equivalence
(no equivalence margin was preregistered; no TOST was run).

## 2. Bstrat audit — the control is degenerate AND biased

### Construction (from `run_experiment_7a.py` + manifests)

`stratified_draw` iterates D's (subject × class) strata and takes
`avail[:need]` — the **first `need` pool indices** per stratum —
with `rng.shuffle` applied ONLY to the deficit-fill path, which
never triggered (every stratum had ≥ need members).

Verified consequences:

1. **Exact composition match**: fold-0 audit shows 49/49 strata
   with D-count == Bstrat-count, 0 mismatches; `bstrat_
   composition_7a1.json` confirms per-fold. Subject×class
   composition IS controlled — option (A) of the task's
   taxonomy.
2. **All 10 "draws" are the identical subset** in every fold
   (manifest set-equality check, all 8 folds). Bstrat therefore
   contributes only 3 effective experiments (one subset × 3
   seeds), vs B's 10 distinct subsets × 3 seeds.
3. **Deterministic earliest-window bias**: within each stratum,
   Bstrat selects the temporally FIRST windows. Mean fractional
   position within stratum: **Bstrat ≈ 0.149**, D ≈ 0.484,
   B ≈ 0.50. Bstrat sees only the earliest ~15% of each
   subject×class stratum's timeline.

### What the +0.167 (p = 0.008) can and cannot mean

Decomposition of the D−Bstrat gap:

- **Subject composition**: controlled (exact match).
- **Activity-class composition**: controlled (exact match).
- **Training volume**: equal (both n_D).
- **Held-out examples**: identical across arms. ✓
- **Temporal coverage of the recording**: NOT controlled —
  Bstrat is confined to early stratum windows; D and B span the
  full timeline.
- **Within-stratum window identity**: this is the intended
  selection-quality test, but it is confounded with the
  temporal-position bias above.

Corroborating pattern: B (temporally representative, frac≈0.50)
≈ D (frac≈0.48) on every fold, while Bstrat (frac≈0.15) is the
worst arm in 7/8 folds. This is consistent with — but does not
prove — temporal coverage/position driving the gap rather than
S2S window quality. A within-B analysis cannot resolve it
(B draws never sample the low-fracpos regime; draw-level
corr(fracpos, F1) = 0.13, non-monotone quartiles).

**Verdict: UNRESOLVED.** The comparison is genuinely
composition-matched but is NOT a valid random control: it
contrasts S2S windows against a single deterministic
 earliest-window-per-stratum subset. The +0.167 cannot be
cleanly attributed to S2S-selected examples; temporal-position
confounding is a live alternative explanation. A properly
randomized stratified control (shuffle within strata, K draws)
would be required to isolate within-stratum selection quality —
proposed as future work; NOT run here per the no-new-training
restriction. The reported p = 0.008 remains factually correct
for the comparison as executed, but its interpretation as
"selection quality" is withdrawn pending that control.

### Correction record

`ML_SELECTION_EXPERIMENT_7A_REPORT.md` §5.3 described Bstrat as
"|D| draws matching D's per-(subject × activity-class) counts".
Precise characterization: counts match exactly, but draws are
deterministic earliest-window selections, not random draws.
The result values are unchanged; this audit supersedes the
"composition-matched random control" interpretation only.

## 3. Effect decomposition summary

| factor | controlled? | evidence |
|---|---|---|
| total volume | yes (equal n_D) | manifests |
| subject composition (D vs Bstrat) | yes | 0/49+ strata mismatches |
| class composition | yes | same |
| temporal coverage | **no** | fracpos 0.15 vs 0.48 |
| within-stratum window quality | confounded | unresolved |
| vs uniform random (D vs B) | n/a | primary null, unchanged |

## 4. Reproduction commands

```
python3 - <<'PY'   # contrast recomputation (in audit §1)
# see experiment_results_7a.json -> folds[].arms -> contrasts
PY
# composition tables:
python3 experiments/ml_selection_7a/bstrat_composition_7a1.json  # artifact
# Bstrat draw-identity check: group selection_manifests.jsonl by
# (fold,arm,draw) -> set(subject,window_index); all draws equal.
```

Artifacts: `experiments/ml_selection_7a/bstrat_composition_7a1.json`.
