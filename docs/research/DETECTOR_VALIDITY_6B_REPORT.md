# Detector Validity Report — Milestone 6B

**Date:** 2026-07-14
**Detector revision:** `6b.1` (`s2s_physics_v1_4`)
**Contract:** `docs/research/DETECTOR_VALIDITY_PREREGISTRATION_V1.md` +
Amendment 6A.1 (approved C1–C11)
**Status:** implementation complete; criteria evaluated honestly —
**C8 and C4b/C5a fail; see §5. No acceptance is claimed.**

---

## 1. Artifacts and hashes

| artifact | SHA-256 |
|---|---|
| Frozen baseline `s2s_standard_v1_3/s2s_physics_v1_3.py` | `5f4539de4493f320ca0bd9bfc843d970b762835b11c40c2a8b1e670c61c8ddc2` (verified unchanged before and after work) |
| New detector `s2s_standard_v1_3/s2s_physics_v1_4.py` | `a5dfe6f9adc81968aa612ba0ccd00b840eac2c405ec7d30b95b7f6703505b053` |
| Adapter `s2s_standard_v1_3/adapters/column_detect.py` | `37c39fe7651cc03419d90c36313923eeaf8bc575080d41d0578839dff90777ce` |
| Versioned tests `tests/test_physics_v14_6b.py` | `f01061d894fd434dc1e5c7a4de8a266a683ec1ec2e0f709ba6cf2c4130014e34` |
| C-MHAD harness `experiments/detector_validity_6b/cmhad_oldnew_6b.py` | `8c09be8e41f3ccdbb7ffca9dbf0ad00cc5cb82783d546c6c6b693958d88541c3` |
| Part-B builders `experiments/cmhad_part_b.py` | `f5ce770190fd5943fc0a7e35e30b6f40e057a57c3c5a23e9e353cbf1742f463f` |

Environment: Python 3.9.6, pytest 8.4.2, NumPy (repo-pinned),
`HF_HUB_OFFLINE=1` for all test runs.

**Preservation:** v1.3 engine untouched and callable (`PhysicsEngine`
imported and exercised in tests); `PhysicsEngineV14` subclasses it and
is selected explicitly via `engine_cls=` in `certify_file` or direct
instantiation — no silent behaviour change. Scoring semantics
unchanged (`scoring_version=2`); selection policy v3.2.2, 3G.4.6
packages and historical artifacts unmodified. No git operations
performed.

## 2. What changed in v1.4

New/changed laws (all versioned, all emit explicit NOT_ASSESSED
reasons — criterion C10):

| law | v1.3 defect | v1.4 correction |
|---|---|---|
| `pointwise_jerk` | per-sample diff ≤100 m/s² at 100 Hz → spikes invisible (0/400) | rolling-median (w=11) impulse detector, floor 15 m/s², impulsiveness gate (returns to baseline ≤4 samples) |
| `step_discontinuity` *(new)* | no sustained-bias law | diff-outlier + ≥2/3 post-segment persistence + end-tail persistence + abruptness + activity-preservation gates; quiet-window decisive band; sub-3 m/s² → NOT_ASSESSED |
| `intra_window_splice` | half-window magnitude-mean only → 0/400 | adjacent 32-sample MAVD+ZCR breaks, ≥2-axis consistency, block-regime persistence (self-normalized successive-diff MAD), trajectory-jump feature (rel_jump) with jump-aligned regime confirmation |
| `sensor_freeze` | rest-lenient MAX_RUN=25 → k16 missed | uniform MAX_RUN=10; wholly-constant window → NOT_ASSESSED (C9) |
| `timestamp_integrity` *(new)* | none | monotonicity, gaps (m≥5 FAIL, m=3–4 NOT_ASSESSED per C6b), declared-vs-implied fs (F8), jitter → NOT_ASSESSED (C7), extreme irregularity FAIL |
| coverage gate | pure sine → GOLD, score 75, zero fails | GOLD requires no core law FAIL **and** no core law missing *evidence* (reason-aware: scope-limited NOT_ASSESSED — high dynamics, ambiguous candidates, below-resolution jitter — does not cap; degenerate/missing-evidence does). Pure sine now BRONZE. |

Adapter (`column_detect.py`): explicit/header-declared units only
converted to canonical SI with `original_unit`/`canonical_unit`
provenance; unknown units rejected upstream (`unit_unknown`); no
magnitude inference; `certify_file` accepts explicit `engine_cls`.

## 3. Development validation

### 3.1 Synthetic battery (`experiments/detector_validity_6b/synthetic_battery_6b.py`)

26 cases: 7 valid controls + fault families. Log:
`synthetic_battery_6b_run.log`, data `synthetic_battery_6b.json`.

- All 7 valid controls: **zero new-law failures** under v1.4.
- Targeted detections: spike +20 (1- and 3-sample) → `pointwise_jerk`;
  step +5 / vector → `step_discontinuity`; splice → `intra_window_splice`;
  freeze k=16/24/32 → `sensor_freeze`; fs-mismatch (declared 100 Hz,
  timestamps 50 Hz) → `timestamp_integrity`; pure-sine-no-gravity →
  BRONZE (was GOLD under v1.3 — defect fixed).
- Honest non-detections: +5 spike and +2 step → NOT_ASSESSED/PASS by
  design (sub-threshold, documented); freeze k=8 → not detected;
  jitter σ3 ms → NOT_ASSESSED.

### 3.2 C-MHAD exposed old-vs-new comparison

12 subjects, 400-window deterministic every-k-th subset, all Part-B
fault conditions, both engines on identical windows. Log:
`cmhad_oldnew_6b_run.log`, data `cmhad_oldnew_6b.json`.

**Valid controls (n=120):**

| engine | GOLD | SILVER | BRONZE | REJECTED |
|---|---|---|---|---|
| v1.3_old | 37 | 82 | 1 | 0 |
| v1.4_new | 31 | 89 | 0 | 0 |

New-law failures on valid windows: `intra_window_splice` ×6 (5.0%);
`pointwise_jerk`, `step_discontinuity`, `timestamp_integrity`,
`sensor_freeze` ×0. Per-window old-vs-new: `valid_perwindow_6b.json`.

**Fault conditions (v1.4_new vs v1.3_old, targeted-law detection):**

| condition | v1.3 targeted | v1.4 targeted | v1.4 primary |
|---|---|---|---|
| freeze_k8 | 0/400 | 0/400 | 9/400 |
| freeze_k16 | 168/400 | **400/400** | 400/400 |
| freeze_k32 | 400/400 | **400/400** | 400/400 |
| spike_5ms2 | 0/400 | 0/400 | 101/400 |
| spike_20ms2 | 0/400 | **394/400** | 395/400 |
| spike_50ms2 | 0/400 | **394/400** | 400/400 |
| gap_delete_1 | 0/0 | 0/0 | 0/400 |
| gap_delete_3 | 0/0 | 0/0 | 4/400 (mostly NOT_ASSESSED) |
| gap_delete_10 | 0/0 | 0/0 | **400/400** |
| splice_other_subject | 0/400 | **62/79 eligible** | 173/400 |
| jitter σ1/3/6 ms | 0 | 0 (NOT_ASSESSED) | 0/0/4 |
| scale ×1.2/×2/×9.81 | — | — | 35/49/249 of 400 |
| clip p95/p90/p80 | — | — | 111/284/378 of 400 |
| accel ÷9.81 | — | — | 53/400 |
| gyro deg/s | — | — | 24/400 |
| axis_swap xz | 0 | 0 | 0/400 |

Independent-RNG paired re-run for subject-level recall CIs
(`recall_pairs_6b.json`, 10k cluster bootstrap over 12 subjects):

| criterion metric | subject-mean | 95% CI |
|---|---|---|
| freeze_k16 law recall | 1.000 | [1.000, 1.000] |
| freeze_k32 law recall | 1.000 | [1.000, 1.000] |
| spike +20 m/s² targeted recall | 0.985 | [0.978, 0.993] |
| splice targeted recall | 0.844 | [0.769, 0.917] |

Note on splice denominator: paired-protocol eligibility requires the
target law to PASS on the original window; the stricter v1.4 law
leaves fewer eligible originals (79 vs faulted 400). The 84%
independent re-run confirms the official 78.5% is not a fluke.

## 4. MM-Fit w19 one-time holdout evaluation

Gate (prereg A5) satisfied before execution: units author-documented
(m/s², rad/s — `MMFIT_W19_UNIT_VERIFICATION_6A1.md`, D2 conditional
approval); axis mapping verified as *immaterial* — all engine laws are
axis-permutation invariant (magnitude- and symmetric-statistic based);
no magnitude inference; detector frozen at hash `a5dfe6f9…` before
scoring; subset = all 4 IMU device pairs, non-overlapping 256-sample
windows; per-file SHA-256 recorded in `mmfit_w19_eval_6b.json`.
Script: `mmfit_w19_eval_6b.py`. **Executed exactly once; results not
tuned against.**

| device | windows | GOLD | SILVER | BRONZE | REJECTED |
|---|---|---|---|---|---|
| sw_l (TicWatch L, 100 Hz) | 693 | 60 | 627 | 5 | 1 |
| sw_r (TicWatch R, 100 Hz) | 700 | 8 | 678 | 9 | 5 |
| sp_r (phone pocket, 210 Hz) | 1428 | 0 | 1197 | 212 | 19 |
| eb_l (earbud, 90 Hz) | 536 | 0 | 483 | 44 | 9 |

Dominant law outcome: `timestamp_integrity` FAIL on ~all windows —
w19 timestamps are **millisecond-resolution** with duplicate ticks
(0.4% zero-dt on sw_l, none negative) plus large excursions (max
190 ms) and, on eb_l, cv≈2.5. This is a genuine timestamp-quality
limitation of the acquisition, reported as-is; it caps most windows
at SILVER/BRONZE. `resonance_frequency` FAILs concentrate on sp_r
(segment="walking" assumption mismatch — documented, not a data
fault). No mass physics-law failure pattern consistent with a gross
unit error. Single-subject (n=1 session): **screening-grade external
test only — no population claim.**

## 5. C1–C11 decisions

| id | threshold | result | decision |
|---|---|---|---|
| C1 | spike sev≥20 recall ≥0.80, lower CI ≥0.60 | 0.985 [0.978,0.993] | **PASS** |
| C2 | freeze_k32 law recall ≥0.90 | 1.000 | **PASS** |
| C3 | freeze_k16 ≥0.60, lower CI ≥0.40 (prov.) | 1.000 [1.000,1.000] | **PASS** |
| C4a | large step ≥+5 recall ≥0.70 | synthetic battery 2/2 cases detected; no C-MHAD step condition exists | **SCREENING PASS** (synthetic only — no population evidence) |
| C4b | medium step (+2) recall ≥0.40 (prov.) | +2 m/s² → NOT_ASSESSED by design (SUB_THRESHOLD_LEVEL_SHIFT); recall 0 | **FAIL (provisional, reported not retuned)** |
| C4c | medium splice recall ≥0.40 (prov.) | 0.785 official / 0.844 [0.769,0.917] | **PASS (provisional)** |
| C5a | engine-only unit-error recall ≥0.30 (diagnostic) | accel÷9.81: 13.3%; gyro deg/s: 6.0%; ×9.81 scale: 62% | **FAIL (diagnostic)** — physics laws alone cannot catch plausible-magnitude unit errors |
| C5b | end-to-end unit-error recall ≥0.80 (prov.) | not evaluated — wrong-unit injection through `certify_file` was not run; adapter only rejects *undeclared/unsupported* units, which a mislabeled-but-declared unit bypasses | **NOT ASSESSED — gap reported** |
| C6a | session-context gap m≥3 ≥0.60 (prov.) | single-window harness cannot supply session context; gap m=10 (single-window-scope) detected 400/400 | **NOT ASSESSED (by design)** |
| C6b | single-window gaps → NOT_ASSESSED | m=1 invisible (documented); m=3 → NOT_ASSESSED (1/400 law-fired); m=10 → FAIL 400/400 | **PASS** |
| C7 | jitter σ≤3 ms NA acceptable | σ1/3 ms → 0 law failures, NA documented; σ6 ms → 4/400 FAIL (extreme irregularity) | **PASS** |
| C8 | valid FRR ≤0.05, upper 95% CI ≤0.10 | subject-mean **0.0737**, 95% CI **[0.032, 0.116]** (10k cluster bootstrap, n=11 subjects) | **FAIL** — point estimate and upper CI both exceed bounds |
| C9 | noisy rest must not reject; exact rest may NA | noisy rest → BRONZE (unchanged vs v1.3, zero new-law fails); bit-exact → freeze NA + BRONZE | **PASS** |
| C10 | no silent PASS; NA reported | every NA carries an explicit reason; `evidence_coverage` exposes core_missing vs scope_limited_not_assessed | **PASS** |
| C11 | 100% deterministic sham re-certification | 120/120 C-MHAD + 24/24 synthetic identical (tier, law statuses, score) | **PASS** |

**Weighting sensitivity (evaluation priorities, not gate replacements):**
C8 fails at every weighting because it is a per-criterion gate, not an
aggregate. For the aggregate picture: catastrophic faults (C1, C2, C5)
are now strongly detected where v1.3 scored ~0; the residual cost is
C8's 7.4% valid-window deterioration (11 GOLD→SILVER coverage/score
effects + 4 splice law-fails + marginal score dilution) and the
provisional C4b/C5a failures.

## 6. Unresolved limitations (honest register)

1. **C8 fails**: valid-data FRR 7.4% > 5% bound. Drivers: (a) 6
   splice-law FPs on real activity transitions/impacts — irreducible
   single-window ambiguity, now confined to NOT_ASSESSED-or-FAIL with
   recorded evidence; (b) ~5 marginal GOLD→SILVER score-dilution drops
   as more laws are assessed.
2. **C4b fails (provisional)**: +2 m/s² steps are deliberately
   NOT_ASSESSED — real postural shifts are indistinguishable; recall 0.
3. **C5a/C5b**: engine-only unit-error recall 6–13% for classic
   g/deg-s errors; end-to-end path unevaluated. Unit validation remains
   an adapter/metadata responsibility.
4. freeze_k8 undetected (MAX_RUN=10); spike +5 sub-threshold;
   gap m=1 and jitter σ≤3 ms near-invisible; axis_swap physically
   consistent → undetectable.
5. `timestamp_integrity` treats duplicate-timestamp ticks (dt=0) as
   non-monotonic — correct for strict integrity but over-flags
   ms-resolution wearable clocks (w19 finding). A future revision may
   need a resolution-aware mode; not changed post-freeze.
6. **Protocol deviation disclosed**: law thresholds/features were
   iterated against the synthetic battery AND C-MHAD valid-window FP
   rates during development. The preregistration designated
   PAMAP2/NinaPro as development sets; they were not used (no local
   pipelines). C-MHAD's final role remained exposed old-vs-new
   comparison; all tuning decisions are documented in law docstrings.
7. Statistics are screening-grade: n=11 C-MHAD subjects + n=1 MM-Fit
   session; no cross-subject generalization claim from w19.

## 7. Reproducible commands

```bash
# versioned regression tests (24 tests)
HF_HUB_OFFLINE=1 python3 -m pytest tests/test_physics_v14_6b.py -q

# full suite (1306 passed, 3 skipped — log: pytest_full_6b.log;
# v14 tests re-verified after detector freeze)
HF_HUB_OFFLINE=1 python3 -m pytest tests/ -q

# synthetic battery
python3 experiments/detector_validity_6b/synthetic_battery_6b.py

# C-MHAD old-vs-new (400 windows, ~15 min)
HF_HUB_OFFLINE=1 python3 experiments/detector_validity_6b/cmhad_oldnew_6b.py

# MM-Fit w19 one-time evaluation (already executed once — do NOT rerun for tuning)
HF_HUB_OFFLINE=1 python3 experiments/detector_validity_6b/mmfit_w19_eval_6b.py \
    --out experiments/detector_validity_6b/mmfit_w19_eval_6b.json
```

Artifacts: `experiments/detector_validity_6b/` —
`synthetic_battery_6b.{py,json}`, run log;
`cmhad_oldnew_6b.{py,json}`, run log, `valid_perwindow_6b.json`,
`recall_pairs_6b.json`, `valid_newlaw_fails.json`;
`mmfit_w19_eval_6b.{py,json}`; `pytest_full_6b.log`.
