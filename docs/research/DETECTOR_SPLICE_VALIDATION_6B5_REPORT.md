# DETECTOR_SPLICE_VALIDATION_6B5_REPORT — Milestone 6B.5

Detector under test: `s2s_standard_v1_3/s2s_physics_v1_4_3.py`
(sha256 `cf1f453fb545bfc5eb6b6586827deb2d174d97861fc7ed990f3fa1cdb18a0bbc`),
detector_revision `6b.4`, engine `PhysicsEngineV143`.
Adapter: `adapters/column_detect_v1_4_3.py`
(sha256 `0ac25459a7e9551b3393e706d331baf60d359efbb8635e835709dda697431b14`).
Tests: `tests/test_physics_v14_3_6b5.py`
(sha256 `3b5ae5f497433ccbf4bf57897d57e7942e1a2e93e36fdb0879064ccc8665fa56`).

Frozen baselines re-verified byte-identical before work began
(v1.3 `5f4539de…`, v1.4 `a5dfe6f9…`, v1.4_1 `9f2465e8…`,
v1.4_2 `5a750a63…`, adapters `f66491b6…`/`5e650dd3…`,
tests `73ce124a…`). Full inventory:
`experiments/detector_validity_6b5/SHA256_INVENTORY_6B5.json`.

## 1. What changed vs 6b.3

Only `check_intra_window_splice_v4` (v3 evidence model + three
corrections): activity-gated ZCR in the local score, a decisive
**local** break requirement (`score >= 2.0`) on the main FAIL
path, and a **trajectory-continuity gate** (`rel_jump >= 10`)
requiring an instantaneous per-sample discontinuity consistent
with joining two unrelated signal phases. The jump-aligned path
additionally requires a local break at the jump site.
`pointwise_jerk` is the *same function object* as frozen 6b.3
(verified by test). All other laws inherited unchanged.

## 2. Development results (exposed sources only)

- **Opportunity (dev-exposed)**: natural splice FAILs on a 761-
  window subset: v3 = 268 → v4 = **1**. Donor-splice recall on the
  same subset = 0.51.
- **C-MHAD full battery** (`cmhad_oldnew_6b5.json`): valid-window
  tiers identical to 6b.3 (86 SILVER / 34 GOLD of 120; splice FAILs
  1→0); `splice_other_subject` targeted recall **43/60 = 0.717**,
  unchanged.
- **Synthetic rate/duration battery** (`splice_battery_6b5.json`,
  fs 20–200 Hz × 4.2/8.0 s): natural-transition cases never newly
  FAIL under v4; injected-splice recall is mixed — see §6.

## 3. Independent holdout: DSADS (UCI 256) — LOCKED protocol

`docs/research/HOLDOUT_PROTOCOL_6B5.md` locked before evaluation.
8 subjects × 19 activities × 60 concatenated 5-s segments =
152 sessions, 10,792 valid 4.2-s windows @ 25 Hz, torso
accelerometer+gyroscope. First detector contact with this source.

**Single execution**, seed 20260716, fresh engine per window,
fail-closed `SubjectAggregator` for all subject-level FRR.
Runtime 115 s. Outputs: `dsads_holdout_results_6b5.json`,
`dsads_holdout_run.log`.

## 4. Headline result — C8 FAILS, failure mode moved again

| metric | 6b.3 (v142) | 6b.4 (v143) | gate |
|---|---|---|---|
| subject-mean FRR | 0.1039 | **0.1039** | ≤0.05, CI≤0.10 |
| 95% CI | [0.0824, 0.1260] | [0.0824, 0.1260] | upper ≤0.10 |
| subjects / windows | 8 / 10,792 | same | — |

Per-subject FRR (v143): p1 12.5%, p2 12.0%, p3 7.2%, p4 5.5%,
p5 15.8%, p6 8.8%, p7 12.5%, p8 8.8%.

**The splice remediation worked exactly as designed**: across all
10,792 natural windows, `intra_window_splice` produced **zero**
false-positive law FAILs under v4 (and v3 also produced zero on
this dataset — DSADS transitions did not trigger the v3 splice
path). Every deterioration vs v1.3 is `pointwise_jerk`:

`law_fp_v143 = {"pointwise_jerk": 316}` — identical for v142
because the function is literally shared.

The residual FRR is concentrated in vigorous activities
(per-activity FRR): a18 jumping **47.0%**, a12 running **37.7%**,
a19 basketball **27.6%**, a14 cross-trainer **26.2%**,
a13 stepper 12.0%; sedentary activities a01–a04 ≈ 0.4–1.6%.

**Interpretation**: at 25 Hz the 6b.3 time-capped spike law still
false-fires on genuine high-dynamic whole-body motion (jumping,
running, court sports). The 6B.4 fix cured WISDM's 20–50 Hz
jogging/stairs FPs but DSADS's more violent activities exceed the
isolation/duration bounds. This is the *next* bounded failure —
the splice law is no longer the bottleneck.

## 5. Controlled fault injection (Arm B, 1,460 eligible windows)

| fault | law | v143 recall | v142 recall | gate | verdict |
|---|---|---|---|---|---|
| spike +50 | pointwise_jerk | 1025/1460 = **0.702** | 0.702 | C1 ≥0.80 | **FAIL** |
| spike +20 | pointwise_jerk | 1023/1460 = 0.701 | 0.701 | diag | — |
| step +5 | step_discontinuity | 0 — **NOT_ASSESSED ×1460** | same | C4a ≥0.70 | **NOT_ASSESSED** |
| step +2 | step_discontinuity | 0 — NOT_ASSESSED ×1460 | same | C4b ≥0.40 prov. | **NOT_ASSESSED** |
| freeze k32 | sensor_freeze | 1460/1460 = **1.000** | 1.000 | C2 ≥0.90 | **PASS** |
| freeze k16 | sensor_freeze | 1460/1460 = **1.000** | 1.000 | C3 ≥0.60 prov. | **PASS** |
| donor_splice | intra_window_splice | **0/1460** (1377 PASS, 83 NA) | **0/1460** | C4c ≥0.40 prov. | **FAIL (prov.)** |
| regime_splice | intra_window_splice | 0/1460 (1419 PASS, 41 NA) | 0/1460 | diag | — |
| jitter σ3ms | timestamp_integrity | 0 FAIL (1456 PASS, 4 NA) | same | diag | — |

C11 sham re-certification: **200/200 identical — PASS**.

### Splice recall collapse — honest analysis

Donor-splice recall is **0 for BOTH v3 and v4** on 105-sample
(4.2 s @ 25 Hz) windows — this is **not a v4 regression**; the
injected-fault detection counts are identical across every fault
kind between revisions. The mechanism is structural: with
n=105 the law's internal grid is too coarse — segment scan
`c ∈ [32,73]` step 8, regime blocks of 32 samples give only ~3
blocks per side, and the trajectory-jump search
`range(48, n−48, 8)` evaluates ~2 centers, easily missing the
splice boundary at sample 52. A 4.2 s window at 25 Hz does not
contain enough independent 32-sample blocks for the v2-era
evidence model to resolve a mid-window splice. On longer/higher-
rate windows (C-MHAD, Opportunity) recall is 0.51–0.72.

This is a **pre-existing applicability limit**, now exposed:
`intra_window_splice` should arguably return NOT_ASSESSED when
the window cannot support its statistical grid, rather than PASS.
That is a candidate 6B.6 change — it cannot be made on this
consumed holdout.

## 6. FN:FR sensitivity (cost = (w·FN + FRR)/(w+1), FRR=0.1039)

| family | recall | FN | @1:1 | @3:1 | @5:1 |
|---|---|---|---|---|---|
| C1 spike ≥20 | 0.702 | 0.298 | 0.201 | 0.251 | 0.276 |
| C2/C3 freeze | 1.000 | 0.000 | 0.052 | 0.026 | 0.017 |
| C4c splice | 0.000 | 1.000 | 0.552 | 0.826 | 0.921 |

## 7. Acceptance matrix — DSADS independent holdout (6b.4)

| criterion | threshold | result | verdict |
|---|---|---|---|
| C1 severe spike | ≥0.80, lower CI ≥0.60 | 0.702 | **FAIL** |
| C2 freeze k32 | ≥0.90 | 1.000 | **PASS** |
| C3 freeze k16 | ≥0.60 prov. | 1.000 | **PASS (prov.)** |
| C4a step +5 | ≥0.70 | NOT_ASSESSED ×1460 | **NOT_ASSESSED** |
| C4b step +2 | ≥0.40 prov. | NOT_ASSESSED ×1460 | **NOT_ASSESSED** |
| C4c splice | ≥0.40 prov. | 0.000 | **FAIL (prov.)** |
| C8 valid FRR | ≤5%, CI≤10% | 10.4% [8.2,12.6] | **FAIL** |
| C9 noisy rest | not rejected | sedentary FRR 0.4–1.6% | **PASS (diag.)** |
| C10 NA explicit | — | NA paths exercised | **PASS** |
| C11 determinism | 100% | 200/200 | **PASS** |
| C5/C6/C7 | per prereg. | not re-run on this holdout (laws unchanged; carried statuses stand) | carried |

## 8. Comparison vs 6B.4 (Opportunity holdout, consumed)

| | 6b.3 @ Opportunity | 6b.4 @ DSADS |
|---|---|---|
| FRR | 37.3% [33.6,39.9] | **10.4%** [8.2,12.6] |
| dominant FP law | intra_window_splice (822) | pointwise_jerk (316) |
| splice natural FPs | 822 | **0** |
| C1 spike recall | 0.974 | 0.702 |
| freeze recall | 1.000 | 1.000 |

The splice fix eliminated its entire FP class on two independent
natural datasets; FRR fell 37.3%→10.4% (different holdouts, so not
a controlled comparison — disclosed). The failure frontier has
moved to `pointwise_jerk` on vigorous 25 Hz motion and to splice
*recall* at short windows.

## 9. Protocol deviations / limitations

- DSADS has no hardware timestamps; uniform 25 Hz timestamps are
  synthesized (locked in protocol §6). Timestamp-integrity and
  rate-aware laws see idealized timing.
- 5-s segments concatenated into pseudo-sessions; seam positions
  are deterministic.
- Only the torso unit evaluated; gyro present natively (unlike
  Opportunity's excluded gyro).
- Arm B eligible-window cap 12/session → 1,460 windows; recalls
  are per-injection-trial, not per-window.
- `step_discontinuity` returned NOT_ASSESSED on all 2,920 step
  trials (both revisions) — consistent with the 6B.4 Opportunity
  finding; the law's applicability envelope does not cover this
  rate/window combination.
- 8 subjects is better than 4 but still a small cluster count for
  bootstrap inference; disclosed per protocol.

## 10. Milestone 7 eligibility: **NO**

C8 fails independently (10.4% vs ≤5%/CI≤10%), C1 fails (0.702),
C4c fails provisionally (0.000). The splice remediation itself is
validated — zero natural splice FPs on 10,792 windows — but the
candidate is not acceptable.

**DSADS is now consumed for revision 6b.4.** Any further detector
revision requires another untouched holdout; remaining local
candidates are exhausted (PAMAP2, NinaPro, C-MHAD, WISDM,
Opportunity, MM-Fit w19, DSADS all exposed/consumed). A new
externally-sourced dataset or a locked untouched-subject partition
with demonstrable non-exposure would be required for 6B.6.

Candidate directions for 6B.6 (not implemented — holdout consumed):
(a) pointwise_jerk isolation bound tuned to vigorous whole-body
    dynamics at 25 Hz, or an applicability NOT_ASSESSED envelope;
(b) splice-law grid-resolution applicability check (NOT_ASSESSED
    when the window cannot support W=32/BS=32 statistics);
(c) step_discontinuity rate applicability.
