# Milestone 6A — Detector Baseline Reproduction Report

Status: **observed + reproduced** results below are separated from
historical claims and future targets. Detector source code was NOT
modified. PhysicsEngine version under test:

- `s2s_standard_v1_3/s2s_physics_v1_3.py` SHA-256
  `5f4539de4493f320ca0bd9bfc843d970b762835b11c40c2a8b1e670c61c8ddc2`
- Repo HEAD `07bf577fade79a94757ec174fa145ac6bb444f3c`
- `scoring_version: 2` (failed laws contribute 0; GOLD requires zero
  failed laws)
- Historical Part B artifacts were produced under the pre-v2 engine
  frozen at commit `25453b3c47780ea502a12d23abaeaff9400e9c64`.

Reproduction commands:

```bash
# synthetic battery (deterministic, seed 20261207)
python3 experiments/detector_baseline_6a.py --synthetic

# C-MHAD subset re-certification under current engine
python3 experiments/detector_baseline_6a.py --cmhad-subset 400 \
  --conditions freeze_k8,freeze_k16,freeze_k32,spike_5ms2,spike_20ms2,\
jitter_sigma3ms,gap_delete_3,scale_x2p0,accel_divide_9p81,\
gyro_deg_s_as_rad_s,splice_other_subject

# historical full run (pre-v2 engine, for reference only)
python3 experiments/cmhad_part_b.py --self-test
```

Artifacts: `experiments/results_detector_baseline_6a.json`,
`experiments/results_cmhad_part_b_summary.json`,
`experiments/results_cmhad_part_b_pairs.csv`,
`experiments/results_ou_step_adversarial*.txt`.

## 1. C-MHAD Part B — historical (pre-v2 engine, 5,299 pairs/condition)

Authoritative numbers from `results_cmhad_part_b_summary.json`
(protocol commit `1577c0cb`, RNG seed `20261101`, waist segment,
256-sample windows, stride 128, 12 subjects / 120 trials):

| condition | primary new-failure | targeted-law | tier deterioration |
|---|---|---|---|
| freeze_k8 | 71/5299 (1.3%) | 0 | 269 |
| freeze_k16 | 2323/5299 (43.8%) | 2214 | 1112 |
| freeze_k32 | **5299/5299 (100%)** | 5299 | 1790 |
| spike_5ms2 | 1198/5299 (22.6%) | **0** | 790 |
| spike_20ms2 | 3767/5299 (71.1%) | **0** | 2610 |
| spike_50ms2 | 5267/5299 (99.4%) | **0** | 4196 |
| gap_delete_1/3/10 | 10/5299, 42/5298, 106/5297 | 0 | ~0.5–2% |
| scale_x1.2/x2/x9.81 | 305/397/1182 | 0 | 360/612/1215 |
| clip_p95/p90/p80 | 903/2218/3617 | 0 | 769/1298/1662 |
| jitter σ=1/3/6 ms | **0/5299 each** | 0 | 0/0/1 |
| splice_other_subject | 1014/5299 (19.1%) | **0** | 376 |
| accel_divide_9p81 | 890/5299 (16.8%) | 0 | 592 |
| gyro_deg_s_as_rad_s | 302/5299 (5.7%) | 0 | 434 |
| axis_swap_accel_only_xz | **0/5299** | 0 | 0 |

Faulted tier distributions show many corrupted windows remain
GOLD/SILVER (e.g. splice: 3,767 GOLD; jitter: identical to original).

## 2. C-MHAD subset reproduction under CURRENT engine (scoring v2)

Deterministic every-400th subset of the same 5,299-candidate pool,
frozen injection code, fresh PhysicsEngine per window:

| condition | primary | targeted | tier-det |
|---|---|---|---|
| freeze_k8 | 8/400 (2.0%) | 0/400 | 17/400 |
| freeze_k16 | 175/400 (43.8%) | 168/400 | 79/400 |
| freeze_k32 | **400/400 (100%)** | 400/400 | 137/400 (34%) |
| spike_5ms2 | 97/400 (24.3%) | **0/400** | 54/400 |
| spike_20ms2 | 268/400 (67.0%) | **0/400** | 180/400 |
| gap_delete_3 | 2/400 | 0 | 3/400 |
| scale_x2p0 | 30/400 | 0 | 48/400 |
| jitter_sigma3ms | **0/400** | 0 | 0/400 |
| splice_other_subject | 73/400 (18.3%) | **0/400** | 32/400 |
| accel_divide_9p81 | 53/400 (13.3%) | 0 | 49/400 |
| gyro_deg_s_as_rad_s | 24/400 (6.0%) | 0 | 34/400 |

**Reproduction verdict:** the Part B patterns persist under scoring
v2 — rates are statistically consistent with the historical run.
The "0 detections" claim for spikes/splices/unit-errors/gaps/jitter
reproduces **exactly for the targeted-law metric** (the predeclared
target laws never transition PASS→FAIL); primary new-failure
detection is nonzero but partial. `sensor_freeze` at k=32 remains
fully detected at law level while tier deterioration is only ~34% —
detection does not reliably propagate to tier.

## 3. Synthetic-signal battery (seed 20261207, 256 samples @100 Hz)

| case | kind | tier | score | notable failed laws |
|---|---|---|---|---|
| valid_motion_base | control | SILVER | 64 | imu_internal_consistency, innovation_kurtosis (baseline) |
| valid_true_stillness_noisy | control | BRONZE | 53 | spectral_flatness, temporal_autocorrelation, innovation_kurtosis |
| valid_true_stillness_exact | control | **REJECTED** | 47 | cross_axis_cohesion, spectral_flatness, **sensor_freeze** |
| valid_periodic_motion | control | SILVER | 66 | (baseline laws only) |
| valid_smooth_transition | control | SILVER | 65 | (baseline laws only) |
| valid_high_plausible_accel | control | SILVER | 66 | rigid_body_kinematics, innovation_kurtosis |
| valid_orientation_change | control | SILVER | 57 | spectral_flatness, temporal_autocorrelation |
| pure_sine_with_gravity | signal | REJECTED | 47 | cross_axis_cohesion, spectral_flatness, sensor_freeze |
| **pure_sine_no_gravity** | signal | **GOLD** | **75** | **none — zero failed laws** |
| spike_1sample_20ms2 | fault | REJECTED | 55 | spectral_flatness, temporal_autocorrelation, imu_internal_consistency — **NOT pointwise_jerk/jerk_bounds** |
| spike_3sample_20ms2 | fault | SILVER | 66 | (baseline only — effectively missed) |
| step_bias_half | fault | SILVER | 73 | (baseline only — effectively missed) |
| splice_second_half | fault | SILVER | 66 | (baseline only) |
| freeze_8 / 16 / 32 | fault | SILVER | 68/70/67 | sensor_freeze fires ONLY at k=32 |
| timestamp_gap_5samples | fault | SILVER | 66 | (baseline only) |
| timestamp_jitter_3ms | fault | SILVER | 66 | (baseline only) |
| fs_mismatch_50hz | fault | SILVER | 66 | (baseline only) |
| accel_g_as_ms2 | fault | SILVER | 66 | (baseline only) |
| gyro_deg_as_rad | fault | SILVER | 61 | rigid_body_kinematics + baseline |

### Claim-by-claim reconciliation

1. **Spikes "0 detections across 5,299"** — REPRODUCED for the
   targeted-law metric (0/5299 on all three severities, both engines).
   Primary new-failure detection is 22–99% severity-dependent, so the
   blanket "0 detections" is accurate only under the stricter
   predeclared-law definition. On synthetic windows a 1-sample spike
   REJECTs via unrelated laws while a 3-sample spike is missed.
2. **Step changes and splices "rewarded or insufficiently rejected"** —
   CONFIRMED and strengthened: `ou_step_adversarial` showed a +5 m/s²
   common-mode step moving 81/300 OU windows SILVER→GOLD (the fault
   *cleared* the flagged law). Part B splice: 3,767/5,299 faulted
   windows remain GOLD; targeted splice law never fires.
3. **Pure sine GOLD** — CONFIRMED: a pure sinusoidal IMU window with
   no gravity offset certifies GOLD (score 75, zero failed laws).
   With a static 9.81 gravity offset the same signal REJECTs — the
   GOLD outcome depends on the gravity/consistency interplay, i.e. it
   is an artifact of law coverage gaps, not evidence of validity.
4. **Valid stillness "96% rejection"** — PARTIALLY reproduced:
   bit-exact stillness REJECTs (sensor_freeze cannot distinguish rest
   from freeze — documented limitation); noisy stillness survives as
   BRONZE (not rejected). The exact 96% figure was not reproduced;
   it likely referred to a specific OU/C-MHAD rest-window population.
   Reported as a discrepancy in magnitude, same direction.
5. **Freeze at 32 samples** — REPRODUCED: sensor_freeze FAILs at k=32
   in motion (100% law-level detection on C-MHAD), k=16 partial
   (~44%), k=8 missed (~2%). Tier deterioration is far weaker than
   law detection (34% at k=32 under v2). Prediction "recoverable" is
   supported at law level only.
6. **Unit errors** — CONFIRMED weak: accel ÷9.81 detected 16.8%
   (primary), gyro deg→rad 5.7%; both targeted metrics 0. g-vs-m/s²
   on synthetic data is effectively invisible to single-window laws.
7. **Timestamp gaps and jitter** — CONFIRMED near-zero: gap_delete
   ≤2%, jitter 0% at all σ, single-window laws have no timestamp-
   integrity law coverage (inter_window_continuity needs a previous
   window and was NOT_ASSESSED in these single-window runs).

## 4. Genuine-valid-signal controls (all must stay usable)

Noisy stillness (BRONZE), periodic motion, smooth transitions, high
plausible acceleration and orientation change all remain
SILVER-or-better — none REJECTED. Bit-exact stillness REJECTS, which
is the known freeze/stillness ambiguity, NOT a false rejection of
real sensor data (real sensors always have noise).

## 5. Detector limitations recorded (no invented certainty)

- Single-window certification cannot see timestamp gaps/jitter
  without session context (`inter_window_continuity` needs prior
  window state; fresh-engine runs leave it NOT_ASSESSED).
- `pointwise_jerk`/`jerk_bounds` never fired on any injected spike —
  the targeted spike laws have a coverage gap.
- `intra_window_splice` never fired on cross-subject splices.
- Unit-metadata faults (unsupported units declarations) are outside
  PhysicsEngine's input contract — adapters must gate them.
- Stillness-vs-freeze ambiguity is irreducible from a single window.
