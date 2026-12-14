# DETECTOR_FAILURE_AUDIT_6B6 — Milestone 6B.6

Bounded audit of the DSADS (UCI 256) independent evaluation of
detector revision `6b.4` (`s2s_physics_v1_4_3.py`, sha256
`cf1f453fb545bfc5eb6b6586827deb2d174d97861fc7ed990f3fa1cdb18a0bbc`).
No detector, adapter, threshold, preregistration, selection policy
or package code was modified. All hashes re-verified against
`SHA256_INVENTORY_6B5.json` — **all OK**.

Reproduction artifacts: `experiments/detector_validity_6b6/`
(`dsads_window_audit_6b6.py/.jsonl/_summary.json`,
`splice_grid_audit_6b6.py/.json`).

---

## 1. C8 aggregation — reproduced exactly

Independent re-certification of all 10,792 valid windows
(152 sessions = 8 subjects × 19 activities, WIN=105 @ 25 Hz,
torso accel+gyro, synthetic uniform timestamps) under frozen v1.3
and candidate v143, aggregated with the fail-closed
`SubjectAggregator`:

- Deteriorated window-instances: **1,121** (eval Arm A count
  reproduced exactly).
- Subject-mean FRR: **0.103873** — identical to the locked eval.
- Bootstrap (10,000 replicates, seed 20260716):
  **CI95 [0.08238, 0.12602]** — identical.

### Per-subject table (primary evidence)

| subject | valid windows | deteriorated | FRR |
|---|---|---|---|
| p1 | 1,349 | 168 | 12.45% |
| p2 | 1,349 | 162 | 12.01% |
| p3 | 1,349 | 97  | 7.19%  |
| p4 | 1,349 | 74  | 5.49%  |
| p5 | 1,349 | 213 | 15.79% |
| p6 | 1,349 | 119 | 8.82%  |
| p7 | 1,349 | 169 | 12.53% |
| p8 | 1,349 | 119 | 8.82%  |
| **mean** | 10,792 | 1,121 | **10.39%** |

Per-session counts are in `dsads_window_audit_6b6_summary.json`
(`per_session`, 152 rows). Aggregation order-invariance and
fail-closed counters are covered by 11 tests in
`tests/test_physics_v14_3_6b5.py` (all passing; suite 1367/3skip).
The 6B.4 overwritten-counter defect remains documented in
`DETECTOR_RATE_VALIDATION_6B4_REPORT.md` §3; original erroneous
output preserved.

**Disclosure (locked)**: 8 clusters is still a small number for
cluster-bootstrap inference; 10,000 replicates resample subjects,
not windows, and do not create population-level evidence beyond
these 8 people.

---

## 2. Decomposition of the 1,121 deteriorated windows — the 6B.5
report's attribution was incomplete

`deteriorated()` (locked 6B definition) counts a tier-rank drop OR
any new law FAIL vs v1.3. Decomposing the 1,121 rows:

| category | windows | mechanism |
|---|---|---|
| A. `pointwise_jerk` FAIL | **316** | genuine law FAIL (247 exclusively pointwise; rest co-occur) |
| B. coverage-cap tier drop, **no new law FAIL** | **781** | GOLD→SILVER via `GOLD_CAPPED_TO_SILVER: core evidence missing for step_discontinuity` |
| C. other new law FAILs / SILVER→BRONZE | ~24 | e.g. `imu_internal_consistency` (48 instances), `temporal_autocorrelation` (29), `spectral_flatness` (17), `cross_axis_cohesion` (9), `sensor_freeze` (5), `innovation_kurtosis` (2) — counts are law-instances, some rows have several |

### Category B is a coverage-policy artifact, not signal corruption

On every 105-sample DSADS window, `step_discontinuity` returns
NOT_ASSESSED with `skip=INSUFFICIENT_DATA` — the law needs more
samples than a 4.2 s @ 25 Hz window provides. It is a CORE law in
the v14x evidence-coverage gate, so `certify()` caps the tier at
SILVER (`coverage_ratio 0.9167`, `core_missing:
[step_discontinuity]`). v1.3 has no equivalent coverage gate and
awards GOLD on the same windows (identical `physical_law_score`
75 in the inspected case).

Of the 781 category-B windows, 189 additionally had
`intra_window_splice` NOT_ASSESSED (single-axis/ambiguous paths).

**Consequence**: ~70% of the reported C8 FRR is driven by an
applicability/coverage difference between engine generations,
not by false physical-law rejections. The locked deterioration
definition counts it (correctly, as defined), but the scientifically
meaningful "false rejection of valid data" subset is category A
(316 windows = 2.9% of valid windows) plus category C. Both facts
must be reported; neither changes the locked FAIL verdict.

---

## 3. The 316 `pointwise_jerk` false positives — full attribution

Per-window records: `dsads_window_audit_6b6.jsonl` (subject,
activity, window index, tier pair, failed laws, `law_details`,
raw-window features).

### 3.1 Activity attribution

| activity | FP windows | rate within activity |
|---|---|---|
| a12 running (treadmill 8 km/h) | 136 | 23.9% |
| a18 jumping | 92 | 16.2% |
| a14 cross-trainer | 39 | 6.9% |
| a19 basketball | 34 | 6.0% |
| a17 rowing | 8 | 1.4% |
| a13 stepper | 4 | 0.7% |
| a11/a15/a16 | 3 | ≤0.2% |

**99% of pointwise FPs occur in vigorous whole-body activities.**
Subject spread is broad (p7 133, p3 43, p1 42, p6 38, p2 27,
p5 13, p8 11, p4 9) — not a single-subject artifact.

### 3.2 Event characteristics

- `worst_deviation_ms2` p10/50/90 = 16.1 / **21.4** / 35.3 m/s² —
  excursions just above the 15 m/s² physical floor.
- `n_excursions` median **13** per window (dense excursion
  environment); `n_isolated_excursions` = 1 (the flagged sample).
- `max_diff_val` median 39.5 vs `jerk_p99` median 35.8 — the
  flagged "spike" is essentially the window's p99 jerk: i.e. the
  detector's worst excursion coincides with the natural impact
  peak of the activity.
- Timestamps are the synthesized uniform 25 Hz grid
  (dt = 40.0 ms exactly, verified `dt_min=dt_max=40 ms`).
  `implied_hz` = 25.0; `max_spike_run_samples` = 1 (50 ms cap /
  40 ms dt → 1 sample allowed).
- Accel units verified m/s² (|mean| ≈ 9.79); torso placement;
  gyro present (±1.2 rad/s typical, max 7.07 in FP windows).

### 3.3 Mechanism — why Opportunity had 0 and DSADS has 316

The pointwise_jerk function is **byte-identical** in both
evaluations (same function object; alias test in
`test_physics_v14_3_6b5.py`). The difference is entirely the
signal regime:

- Opportunity valid labels are stand/walk/sit/lie only — no
  running, jumping or court sports; ~30 Hz; back IMU.
- DSADS includes running, jumping, basketball, cross-trainer at
  25 Hz. At 40 ms sampling, a genuine heel-strike/landing impact
  can deposit its peak in a single sample: a ~20–35 m/s²
  sample-to-sample excursion lasting ≤40 ms satisfies every
  current criterion (duration ≤50 ms cap → 1 sample allowed;
  flanking samples below 0.15·thr → "isolated").

A single-sample acceleration excursion of ~20 m/s² over 40 ms is
**physically plausible human impact dynamics** at this sampling
rate — not sensor corruption. Under the current evidence model
(accel-only, single-axis excursion + flank isolation) the two
hypotheses are genuinely ambiguous. Per the milestone's own
standard, the scientifically defensible outcome for marginal
cases is NOT_ASSESSED rather than FAIL; today they FAIL.

### 3.4 C1 miss mechanism (injected faults)

Diagnostic re-run on dev-exposed DSADS (3 subjects × 5 activities,
stratified): spike recall is **activity-dependent** —

| activity | spike+20 recall | spike+50 recall |
|---|---|---|
| a01 sitting | 1.000 | 1.000 |
| a09 walking | 0.889 | 0.889 |
| a12 running | 0.306 | 0.306 |
| a18 jumping | 0.333 | 0.361 |
| a19 basketball | 0.639 | 0.639 |

Miss diagnostics: `n_excursions` 10–18, `n_isolated_excursions` =
0 — the injected spike is **not temporally isolated** because the
vigorous background already exceeds threshold at many samples.
Recall is identical for +20 and +50 → misses are isolation-driven,
not amplitude-driven.

---

## 4. C1 cross-dataset comparability

| | C-MHAD (6B.2/6B.5 dev) | Opportunity (6B.4) | DSADS (6B.5) |
|---|---|---|---|
| construction | single sample, random axis/sign, +5/+20/+50 m/s² | single sample, axis-0, +20/+50, mid-window | identical script to Opportunity |
| window | 256 samples | 128 samples | 105 samples |
| rate | ~50 Hz class | ~30 Hz | 25 Hz (synth. ts) |
| activities | daily/fitness mix | stand/walk/sit/lie | incl. running/jumping/sport |
| C1-family recall | spike_50 ≈ 1.00, spike_20 ≈ 0.99 | spike+20 0.977 | **0.702** |

The injections are physically equivalent single-sample faults;
the scripts differ only in position randomization (immaterial).
The recall difference is therefore **not** a protocol or
aggregation error — it is a genuine detector generalization gap:
the isolation criterion assumes sparse excursions, which vigorous
whole-body motion violates. C1 = 0.702 stands as FAIL.

---

## 5. C4c splice grid coverage — structural, not tuning

`splice_grid_audit_6b6.json` maps the v3/v4 evidence grid
(W=32, STRIDE=8, BS=32) across window sizes:

| n samples | 32-sample blocks | local scan pts | jump scan pts | regime boundary blocks | mid-splice resolvable? |
|---|---|---|---|---|---|
| 64  | 2 | 1  | 0  | 0 | NO (regime impossible) |
| 80  | 2 | 3  | 0  | 0 | NO |
| 96  | 3 | 5  | 0  | 1 | marginal |
| **105 (DSADS)** | **3** | **6** | **2** | **0 effective** | **NO — auto-PASS** |
| 112 | 3 | 7  | 2  | 1 | marginal |
| 128 | 4 | 9  | 4  | 2 | YES |
| 150 | 4 | 11 | 7  | 2 | YES |
| 200 | 6 | 18 | 13 | 4 | YES |
| 256 (C-MHAD) | 8 | 25 | 20 | 6 | YES |

Key finding: `check_intra_window_splice_v3/v4` requires
`len(blocks) >= 4` for the regime-persistence stage; blocks are
`range(0, n-31, 32)` → **n ≥ 128** is required. At n = 105 there
are only 3 blocks, so any window reaching the regime stage
returns **PASS with `result="NO_PERSISTENT_REGIME_BREAK: too few
blocks"`** — a silent negative. On DSADS all 1,460 injected
donor/regime splices landed in this dead zone: local scan found
few candidates, regime stage was unreachable, outcome PASS/NA —
for **both** v3 and v4 identically (detection counts identical
across every fault kind).

Boundary positions never examined: local scan covers only
c ∈ {32,40,…,72} at n=105 (6 of ~89 possible boundaries); splice
positions <32 or >73 samples are outside the scan entirely;
window edges [0,32) and (73,105] are blind regions for the
boundary statistic (though regime blocks still see them).

**Applicability verdict**: at n=105 the splice law cannot
establish its intended assessment — the correct outcome is
NOT_ASSESSED (resolution gate), not PASS. The current code returns
PASS. This is a defect candidate for 6B.7, not implemented here.
C4c remains FAIL (0.000 < 0.40 provisional) — and part of that
zero is an applicability artifact rather than pure miss
sensitivity; both interpretations are reported.

---

## 6. Sensitivity vs specificity of splice v4 — honest accounting

| operating point | injected-splice recall (sensitivity) | natural splice FP rate |
|---|---|---|
| C-MHAD n=256 | 0.717 (43/60, splice_other_subject) | ~0 (1/120 windows) |
| Opportunity dev subset n=128@30Hz | 0.510 (donor, 192 cases) | ~0.13% (1/761) |
| **DSADS n=105@25Hz** | **0.000 (0/1460 donor, 0/1460 regime)** | **0/10792** |

At the DSADS operating point the law has **zero sensitivity** —
it cannot detect the fault class it exists to detect. Zero false
positives there is not evidence of a good detector; it is the
expected output of a law whose evidence grid is absent. The
trajectory-continuity gate did not cause this (v3 scores
identically); the cause is grid resolution vs window length.

Correct conclusion: `intra_window_splice` is **not effective**
for n≈105-sample windows and needs either a resolution-scaled
grid or an explicit NOT_ASSESSED applicability gate.

---

## 7. What is demonstrated vs not

**Independently demonstrated (DSADS, one-time, frozen detector):**
- Splice v4 produces zero natural splice FPs on 10,792 windows.
- `pointwise_jerk` FPs concentrate in vigorous activities
  (99% in running/jumping/cross-trainer/basketball/rowing).
- C1 recall collapses specifically where excursion density is
  high (isolation failure), amplitude-independent.
- Splice law has zero effective resolution at n=105 (auto-PASS).
- ~70% of C8 deterioration is a coverage-cap artifact
  (step_discontinuity NA → GOLD capped to SILVER).

**Development-exposed only:** Opportunity, WISDM, C-MHAD,
PAMAP2, NinaPro, MM-Fit w19, DSADS (post-6B.5), UCI HAR.

**Remains FAIL:** C8 (10.4% CI[8.2,12.6]), C1 (0.702), C4c (0.000).
**Remains NOT_ASSESSED:** C4a/C4b (step law INSUFFICIENT_DATA on
105-sample windows — 2,920/2,920 trials).

**Consumed sources:** WISDM, Opportunity, DSADS, MM-Fit w19,
C-MHAD, PAMAP2, NinaPro, UCI HAR, plus all 6B.3-inventory sources.

---

## 8. Proposed scope for Milestone 6B.7 (no code changed here)

### A. `pointwise_jerk` — bounded correction candidates

Evidence-supported directions (choose by dev-data evidence only):

1. **Excursion-density applicability gate**: when the window's
   excursion count vs threshold is high (vigorous motion), the
   isolation test loses meaning → NOT_ASSESSED rather than FAIL.
   This is physically defensible: isolation is unmeasurable in a
   dense-excursion regime. Must be formulated in physical units
   (excursions per second), not tuned constants.
2. **Corroboration requirement**: a genuine single-axis spike
   should not move gyro/magnetometer consistently; a real impact
   does. Adding cross-modal corroboration could separate impacts
   from corruption — but requires gyro-quality evidence and must
   not weaken C1 on sparse-excursion windows.
3. **NOT_ASSESSED for marginal isolation**: when flanks are
   near the 0.15·thr boundary, evidence is ambiguous → NA.

Explicitly NOT proposed: raising the 15 m/s² floor or the 3σ
multiplier, activity-label rules, or per-dataset thresholds.

### B. `intra_window_splice` — resolution-scaled applicability

1. **Explicit resolution gate**: compute the effective grid
   (blocks ≥4, jump-scan non-empty, local scan ≥3 positions);
   return NOT_ASSESSED when the window cannot support the
   assessment — replacing the current silent `PASS "too few
   blocks"`. This is a correctness fix, not threshold tuning.
2. **Resolution-scaled segmentation**: W/BS/STRIDE expressed in
   seconds (e.g. via median dt) rather than fixed samples, so the
   same physical resolution applies at 25 Hz and 200 Hz. Must be
   validated on dev-exposed multi-rate data.
3. Keep the trajectory-continuity gate; re-examine only after
   the grid can actually resolve boundaries at n≈105.

### C. Coverage-policy question (report, don't silently change)

`step_discontinuity` INSUFFICIENT_DATA on 4.2 s windows caps
GOLD→SILVER for ~100% of DSADS windows. Whether short windows
should cap tier is a scoring-policy question above this
milestone's scope — flagged for the preregistration owners.

### Acceptance plan for 6B.7

- Dev batteries: WISDM + C-MHAD + DSADS + Opportunity
  (all dev-exposed) across 20–200 Hz, window sizes 105–256.
- Frozen detector → NEW untouched holdout required. REALDISP
  qualifies (see `EXTERNAL_DATASET_QUALIFICATION_6B6.md`);
  `HOLDOUT_PROTOCOL_6B6.md` locks it before any detector run.
- C8 gate unchanged (≤5%, CI≤10%); C1 ≥0.80/lower-CI≥0.60;
  C4c ≥0.40 provisional — with the splice law's NA-vs-FAIL
  accounting made explicit so unresolvable windows cannot
  inflate either numerator or denominator silently.
