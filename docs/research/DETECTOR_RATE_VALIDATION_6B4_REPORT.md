# DETECTOR_RATE_VALIDATION_6B4 — Milestone 6B.4 report

**Candidate:** detector revision `6b.3`
(`s2s_standard_v1_3/s2s_physics_v1_4_2.py`,
sha-256 `5a750a63…`) + adapter `column_detect_v1_4_2.py`
(`5e650dd3…`) + tests `test_physics_v14_2_6b4.py` (`73ce124a…`).

**Baseline preserved:** frozen 6B.2 (`9f2465e8…`), 6B.1 (`a5dfe6f9…`),
v1.3 (`5f4539de…`), adapters `37c39fe7…`/`f66491b6…` — all hashes
re-verified, byte-identical. Selection policy `3g.2.selection.v3.2.2`
and package `3G.4.6` untouched. No git operations.

**Companion docs:** `POINTWISE_JERK_RATE_AUDIT_6B4.md` (mechanism),
`HOLDOUT_PROTOCOL_6B4.md` (locked pre-eval),
`experiments/detector_validity_6b4/` (all outputs +
`SHA256_INVENTORY_6B4.json`).

---

## 1. What changed (and only what changed)

`pointwise_jerk` law only — `check_pointwise_spike_v3` replaces v2:

1. **Time-capped run**: impulse duration bound expressed in seconds
   (50 ms) via the window's own `timestamps_ns`, capped at the legacy
   4-sample maximum. At ≥80 Hz behaviour is identical to v2; at
   20–50 Hz real multi-sample transients no longer qualify.
2. **Isolation requirement**: flanking-sample residuals must be
   < 0.15·threshold — corrupting single samples have clean
   neighbours; real motion excursions do not.
3. **RATE_UNKNOWN → NOT_ASSESSED** when `timestamps_ns` is missing
   or degenerate (CORE law → coverage gate caps GOLD→SILVER, never
   silent PASS/FAIL).

Threshold floor (15 m/s²), MAD-sigma multiplier (3.0), rolling
median (11) all **unchanged** — no threshold was raised to reduce
FRR. All other laws inherited verbatim from frozen 6b.2 (re-export
tested by identity).

## 2. Headline result — honest FAIL

**C8 fails independently and worse than 6B.3 predicted — but for a
new reason.** On the Opportunity UCIDataset holdout (4 subjects,
24 sessions, 2,749 valid windows, ~30 Hz, never touched by
PhysicsEngine):

| metric | 6b.2 (WISDM 6B.3) | **6b.3 (Opportunity 6B.4)** |
|---|---|---|
| subject-mean FRR | 17.1% [15.0, 19.4] | **37.3% [33.6, 39.9]** |
| dominant law | pointwise_jerk | **intra_window_splice (822 windows)** |
| pointwise_jerk FP | ~16% of windows | **0 windows** |

Per-subject FRR: S1 40.3%, S2 31.9%, S3 38.4%, S4 38.6%.
Per-activity: stand 46.6%, sit 30.7%, walk 31.1%, lie 7.0%.

**The pointwise_jerk remediation worked exactly as designed** —
zero false positives on genuinely independent data — but the holdout
exposed a *second*, previously invisible rate/domain sensitivity in
the inherited 6b.2 `intra_window_splice` v3 law: on 30 Hz, 4.2 s
windows of real ADL locomotion, block-level regime statistics shift
enough across the window midpoint to trigger splice FAILs on
posture changes that carry no local break evidence strongly enough
to suppress them (822/2749 = 30% of windows; splice law was added in
6b.1/changed in 6b.2 and had only ever been validated at ~100 Hz on
C-MHAD/PAMAP2).

**C8 acceptance (≤5% mean, ≤10% upper CI): FAIL.** The candidate is
implementation-complete and regression-tested but **not eligible
for Milestone 7** — a further detector revision targeting
`intra_window_splice` rate robustness is required, and this
holdout is now consumed for revision 6b.3.

## 3. Evaluation-harness disclosure (protocol deviation, documented)

The first execution of `opportunity_holdout_eval.py` completed but
contained an aggregation bug: per-subject counters were overwritten
per session instead of accumulated, producing a wrong subject-mean
(50.1% over only the last session per subject, 588 windows). The
script was corrected (accumulation + per-window rows persisted) and
the **identical frozen detector and locked protocol** were
re-executed once. No detector, threshold, seed, or protocol element
changed between runs; the correction is purely result accounting.
Both runs' logs are preserved (`opportunity_holdout_run.log`,
`opportunity_holdout_run2.log`); the reported numbers are from the
corrected run. This is disclosed because it is a deviation from a
strictly literal "execute exactly once" reading — the intent (no
outcome-informed detector iteration) was preserved.

## 4. C1–C11 acceptance matrix (6b.2 → 6b.3)

Independent = Opportunity holdout, one-time, frozen detector.
Dev = WISDM (dev-exposed) / synthetic battery. "prov." = provisional.

| criterion | locked threshold | 6b.2 status | **6b.3 result** | basis |
|---|---|---|---|---|
| C1 spike ≥+20 recall | ≥0.80, lo-CI ≥0.60 | PASS (WISDM inj.) | **PASS 0.974** (698/717, independent) | holdout injection |
| C1 spike +50 | — | — | 0.974 (698/717) | holdout injection |
| C2 freeze k32 | ≥0.90 | PASS | not separately run (k16=1.000) | holdout inj. |
| C3 freeze k16 | ≥0.60, lo-CI ≥0.40 | PASS | **PASS 1.000** (717/717) | holdout inj. |
| C4a step +5 | ≥0.70 | PASS (WISDM 0.957) | **FAIL — law NOT_ASSESSED 717/717** | holdout inj. |
| C4b step +2 | ≥0.40 prov. | FAIL 0.007 (6B.3) | **NOT_ASSESSED** (law NA) — remains failed/prov. | holdout inj. |
| C4c splice | ≥0.40 prov. | PASS 0.542 (6B.3) | **PASS 0.902** (647/717 detected, 40 NA) | holdout inj. |
| C6a session gap m≥3 | recall ≥0.60 | PASS 1.000 | **PASS 1.000** (32/32 m=10 FAIL; clean 32/32 pass) | holdout |
| C6b/C7 jitter/gap-isolated | NA allowed | PASS | jitter σ=3 ms: 0 detected / 43 NA — documented NA | holdout inj. |
| C8 valid FRR | ≤5%, CI≤10% | FAIL 17.1% (WISDM) | **FAIL 37.3% [33.6, 39.9]** (Opportunity) | holdout natural |
| C9 noisy rest | not rejected | PASS | not re-run (unchanged laws) | dev carry-over |
| C10 NA explicitness | required | PASS | PASS — RATE_UNKNOWN + coverage gate tested | tests |
| C11 determinism | 100% | PASS 200/200 | **PASS 200/200** | holdout |
| C5 units | locked | verified 6B.2/6B.3 | unchanged (adapter v1.4.2 inherits unit path; conflict fail-closed tested) | tests |

### Notable sub-findings

- **pointwise_jerk on holdout: 0 false-positive windows** across
  2,749 valid windows at ~30 Hz — the rate-aware fix generalizes.
- **Severe-spike recall improved to 0.974** (vs 0.842 on WISDM) —
  isolation rarely blocks true faults on this dataset.
- **step_discontinuity returns NOT_ASSESSED on all Opportunity
  windows** (717/717 injection cases NA) — the law's high-dynamics
  gate suppresses assessment at this signal regime; C4a therefore
  cannot be established here (honest NA, not hidden).
- Splice injection recall 0.902 — the *injected* splice is detected;
  the *natural* splice FP is the C8 problem. The law detects
  artificial boundary breaks but cannot distinguish natural
  within-activity posture shifts at 30 Hz.

## 5. Development evidence (WISDM, dev-exposed — diagnostic only)

- Subject-mean deterioration vs v1.3: **5.8%** CI [4.0, 7.5]
  (stride-3 subset, 5,636 windows, 17 subjects) vs 6b.2's 17.1% —
  the fix removes ~2/3 of dev false rejections; residual driven by
  isolated real excursions (documented irreducible ambiguity).
- Engine-level injected recall (eligible windows): +20 → 82.5%,
  +50 → 83.9% at frac=0.15.
- Isolation-fraction selection curve (dev only): 0.25→FP 6.3%/rec
  94.7%; **0.15→FP 4.0%/rec 88.9%**; 0.10→FP 2.7%/rec 82.7%;
  0.05→FP 1.3%/rec 74.1% (below C1). 0.15 chosen as the least
  restrictive level preserving recall margin — a single
  physically-motivated parameter, not per-activity tuning.

## 6. Rate battery (synthetic, `rate_battery_6b4.json`)

Same continuous-time signals sampled at 20/25/30/50/100/200 Hz,
fresh engine per case:

- spike +20/+50, step +5, freeze-16: **detected at every rate**
  20–200 Hz (pointwise_jerk FAIL, step_discontinuity FAIL,
  sensor_freeze FAIL respectively).
- valid_smooth / valid_impact (damped 150 ms transient): pointwise
  PASS at all rates — the 6B.3 FP mechanism does not reproduce.
- synthetic splice case: NOT_ASSESSED at all rates (mutation did
  not produce a law-detectable splice — battery limitation,
  documented; splice recall is established by holdout injection
  0.902 instead).

## 7. Tests and regression

- New: `tests/test_physics_v14_2_6b4.py` — **17 tests** covering
  rate-cap scaling, isolation, RATE_UNKNOWN NA, 20 Hz spike
  detection, non-isolated excursion rejection, engine revision,
  law-inheritance identity, fresh-engine semantics, state-
  contamination pinning, permutation invariance, adapter selection
  + coexistence + unit-conflict fail-closed.
- Full suite: **1346 passed / 3 skipped** (baseline 1329+3 → +17).
  No regressions; frozen-baseline tests unchanged and green.

## 8. Limitations and unresolved items

- **C8 FAIL** — dominant residual is `intra_window_splice` v3 on
  ~30 Hz multi-hour ADL locomotion; requires a new bounded revision
  (candidate direction: rate-aware block statistics or activity-
  context gating — must be developed on dev sources only).
- **C4a unassessable on this holdout** — step_discontinuity NA
  dominance; cannot confirm or refute ≥0.70 recall here.
- Opportunity gyro units are documented "unknown" → gyro excluded;
  coverage is accel+timestamp evidence only (documented limitation,
  symmetric for v1.3 baseline).
- Single holdout consumed for 6b.3; any splice-law revision needs
  another untouched holdout (iPhone recordings remain a weak
  single-subject case-study option; new dataset acquisition may be
  required).
- Residual pointwise ambiguity: isolated real single-sample
  excursions at ≤30 Hz can still rarely FP (dev FRR 5.8%);
  irreducible without higher fs or cross-sensor corroboration.
- C9, C5 end-to-end, C6b isolated-window semantics: carried over
  from 6B.2/6B.3 unchanged-law evidence; not re-run on this
  holdout (marked accordingly, not claimed as independent).

## 9. Verdict

- Implementation-complete: **yes** (one law changed, versioned,
  documented).
- Regression-tested: **yes** (1346/3).
- Development-validated: **partially** (pointwise fix works; splice
  weakness exposed).
- Acceptance-gate: **C8 FAIL, C4a NA→unestablished, C4b still
  failed/prov., others pass or NA**.
- **Eligible for Milestone 7: NO.** Requires Milestone 6B.5-style
  bounded remediation of `intra_window_splice` rate robustness,
  then a *new* untouched holdout.

## 10. Reproduction

```
# rate battery
python3 experiments/detector_validity_6b4/rate_battery_6b4.py
# WISDM dev diagnostic (dev-exposed)
python3 experiments/detector_validity_6b4/wisdm_dev_eval_6b4.py 3 99
# holdout eval (one-time; already executed — rerun only for audit)
python3 experiments/detector_validity_6b4/opportunity_holdout_eval.py
# tests
python3 -m pytest tests/test_physics_v14_2_6b4.py -q
```

Hashes: `experiments/detector_validity_6b4/SHA256_INVENTORY_6B4.json`.
