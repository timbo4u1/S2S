# MILESTONE_7A1_DECISION — report for next-milestone review

## Answers to the completion questions

1. **Do the 7A statistical findings have an unambiguous
   interpretation?** Partially. The primary D-vs-B null is
   verified and unambiguous (Δ=−0.010, p=0.768, reproduced
   exactly). The D-vs-Bstrat +0.167 is **not** unambiguous —
   see below.

2. **Is Bstrat correctly characterized?** It is an exact
   (subject × class) count-matched control, but a **degenerate
   one**: all 10 draws are the identical deterministic
   earliest-window-per-stratum subset (mean temporal position
   0.149 vs D/B ≈ 0.48–0.50). The "random" in "stratified
   random control" was never realized — the RNG only ran on a
   never-triggered deficit path. Composition IS controlled;
   temporal coverage and within-stratum randomness are NOT.
   **The +0.167 cannot be attributed to S2S window selection
   quality** — temporal-position confounding is a live
   alternative. Status: UNRESOLVED pending a properly
   randomized stratified control (future work, not run per
   restrictions). The primary null is unaffected.

3. **Is the row-bound failure root-caused?** YES — proven
   producer/consumer enum mismatch: producer emits
   `row_bounds_state ∈ {absent,null,partial,present,invalid}`;
   consumer demanded `"valid"`, which no v3.2.x producer emits.
   Evidence itself is complete and correct (168/168 artifact
   reconstructions + 303/303 consumer reconstructions match
   passport bounds and source hashes). Producer and consumer
   test suites each passed against disjoint assumptions.

4. **Is exact-row retrieval now reproducible through a
   versioned consumer?** YES — `consumer_3g4_7.py`
   (`3g.4.7-rowbounds-fix`), opt-in, all other gates
   unchanged. 303/303 records verified end-to-end; prohibitions
   enforced; original consumer still denies (dispatch
   preserved). Frozen 3G.4.6 untouched.

## Foundation claims status

- measurable / continuable / describable / modifiable /
  traceable: **established** (unchanged from 7A).
- consumer-retrievable: **established via the remediated
  consumer revision**; explicitly NOT established for the
  frozen consumer — that denial is now a documented, explained
  contract defect rather than missing capability.
- model-ready manifest reproduction: established
  (`windows_index.jsonl`, `selection_manifests.jsonl`,
  deterministic feature rebuilds).

## Statistical bottom line for 7A (unchanged)

- Primary: S2S selection ≈ uniform random at equal budget —
  NULL, verified.
- vs conventional filtering: also null (C2≈B≈D).
- vs full data: ~0.04 macro-F1 cost at ~13% budget (n.s.).
- The only "positive" contrast is confounded; do not cite it as
  evidence of selection quality.

## Recommended next-step options (for user decision — 7B not
auto-started)

A. **Fix Bstrat properly**: rerun ONLY the stratified control
   arm with within-stratum shuffling (small campaign: 10 draws
   × 3 seeds × 8 folds ≈ 240 small-subset runs, ~15 min CPU) to
   resolve whether within-stratum window quality matters. This
   is the single most informative missing experiment.
B. **Promote the consumer fix**: cut a successor package
   (3G.4.7) emitting `row_bounds_state="valid"` from the same
   frozen inputs, or ratify `consumer_3g4_7` as the supported
   consumer for 3g.4.3+ packages generally (the defect affects
   ALL v3.2.2-based packages, not just 3G.4.6).
C. **Different use-case profile**: `inertial_movement_
   pretraining` yields ADMISSIBLE records — a cleaner test of
   selection utility where evidence grade is higher.
D. Close 7A-family work and return to detector/holdout track
   (REALDISP still pending acquisition).

## Artifacts

- `docs/research/ML_SELECTION_7A1_STATISTICAL_AUDIT.md`
- `docs/research/CONSUMER_ROW_BOUNDS_AUDIT_7A1.md`
- `docs/research/S2S_DATA_FOUNDATION_BENCHMARK_7A1.md`
- `experiments/ml_selection_7a/bstrat_composition_7a1.json`
- `experiments/cross_embodiment/milestone_3g/milestone_3g4/
  consumer_3g4_7.py` (new, opt-in)
- `tests/test_3g47_row_bounds.py` (29 tests, all pass)
- `experiments/ml_selection_7a1/retrieval_proof_7a1.py` +
  `retrieval_proof_7a1.json` (303/303 verified)
- `experiments/ml_selection_7a1/SHA256_INVENTORY_7A1.json`
