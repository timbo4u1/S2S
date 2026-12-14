# Detector Independent Validation — Milestone 6B.3

**Candidate:** `s2s_physics_v1_4_1` / `PhysicsEngineV141`, detector_revision `6b.2`
**Holdout:** WISDM Smartphone and Smartwatch Dataset, raw phone accel+gyro
**Protocol:** `docs/research/HOLDOUT_PROTOCOL_6B3.md` (locked before evaluation)
**Status:** evaluation executed **once**; no detector, adapter, threshold,
or selection change was made in response to outcomes.

---

## 1. Freeze verification

All hashes verified against `SHA256_INVENTORY_6B2.json` before evaluation:

| artifact | sha256 | status |
|---|---|---|
| `s2s_physics_v1_4_1.py` | `9f2465e840ddac794390d714a1d0d9c820b19221ef947bc6b0bf63fecf5eb6f1` | match |
| `adapters/column_detect_v1_4_1.py` | `f66491b6be26bb863dc4bdbe3278ce6f8b35a7ef338d3f0fb1babba64b23bab5` | match |
| `s2s_physics_v1_3.py` (baseline) | `5f4539de4493f320ca0bd9bfc843d970b762835b11c40c2a8b1e670c61c8ddc2` | match |
| `s2s_physics_v1_4.py` (6B.1) | `a5dfe6f9adc81968aa612ba0ccd00b840eac2c405ec7d30b95b7f6703505b053` | match |

## 2. Holdout qualification

Full audit: `experiments/detector_validity_6b3/DATASET_EXPOSURE_INVENTORY_6B3.json`.

**Selected: WISDM raw phone accel+gyro** — 51 subjects (1600–1650),
18 activities × ~3 min, documented units (accel m/s², gyro rad/s per
the dataset description PDF), Unix-ns timestamps. PhysicsEngine had
**never** been executed on it; prior use was classifier benchmarks with
a bespoke 4-rule `simple_certify` scorer sharing no laws or thresholds.
Residual exposure (benchmark tier labels examined for classifier
conditions) is documented; it does not touch the detector under test.

**Excluded:** PAMAP2/NinaPro/C-MHAD/OU/RoboTurk (dev-exposed), MM-Fit
(only w19 exists; already evaluated once), UCI HAR (v1.3 engine outputs
examined for curriculum algorithm selection — fails strict exposure
reading), WEAR (no gyro, no timestamps, unclear units), HuGaDB (corrupt
archive), Opportunity (only 4 subjects, not selected), PTT-PPG/EMG/DROID
(wrong modality or restricted).

**Declared source limitations:** accel/gyro clocks unsynchronized
(gyro paired by linear index within activity blocks; gyro inherits
accel clock); per-device rates ~19.9–49.8 Hz; rare non-positive dt
values left as-is. Source hashes for all 102 raw files are in the
inventory JSON.

## 3. Headline result

| question | answer |
|---|---|
| Does C8 pass on independent data? | **NO — FAIL.** Subject-mean FRR **17.1%**, 95% CI **[15.0%, 19.4%]** (10k subject-cluster bootstrap, seed 20260715, n=51 subjects, 17,992 valid windows). Bound: ≤5%, upper CI ≤10%. |
| Do fault detections generalize?largely yes | C1/C2/C3/C4a/C4c/C6a all meet locked thresholds on real independent data. |
| Timestamp integrity on real sessions | yes — session-gap recall 100%, isolated-gap semantics preserved, only 2/17,992 valid windows FAIL. |
| Adapter unit handling | yes — conversions exact, provenance kept, unknown/missing/conflicting fail closed. |
| Eligible for Milestone 7? | **Not as-is.** C8 fails independently; the detector needs another remediation cycle or an explicit scope limitation (see §7). |

## 4. C8 — valid-data false rejection (primary)

- Windows: 17,992 valid windows (non-overlapping 256-sample, within
  activity blocks), 51 subjects.
- Window-level FRR: 17.5%; **subject-mean FRR: 17.1%**,
  CI [0.150, 0.194]. Per-subject FRR: min 2.1%, median 16.2%,
  max 39.6%; 49/51 subjects exceed 5%.
- Deterioration definition identical to 6B.1/6B.2: tier rank drop vs
  v1.3 **or** ≥1 law FAIL in 6b.2 not failed in v1.3.

### Attribution (sampled 500 deteriorated records)

- **`pointwise_jerk`: 471/500** new law failures — dominant driver.
- `intra_window_splice`: 18; `step_discontinuity`: 1;
  `timestamp_integrity`: 1.
- Tier drops among sampled: SILVER→BRONZE 187, GOLD→SILVER 9,
  BRONZE→REJECTED 1.

### Activity-resolved FRR (supplementary descriptive pass, same
frozen pipeline — `activity_frr_6b3.json`)

| activity | n windows | FRR |
|---|---|---|
| sitting (D) | 994 | **2.3%** |
| standing (E) | 1,014 | **3.5%** |
| walking (A) | 1,054 | 47.6% |
| jogging (B) | 1,013 | **88.5%** |
| stairs (C) | 960 | 40.4% |

The false rejections concentrate almost entirely on **dynamic
gross-motor activities at ~20–50 Hz**. The 6B.1 `pointwise_jerk`
(spike_v2) law's median-deviation statistic was calibrated on
100 Hz C-MHAD/PAMAP2 data; at WISDM rates real human motion produces
large per-sample deviations that trip the spike detector. Low-dynamics
windows pass at C8-compliant rates. This is a genuine
sampling-rate/population generalization failure, not noise: it
reproduces the same mechanism (single-axis jerk outliers on real
impacts) already flagged as a limitation in the 6B.2 report §8.3,
now shown to be far larger on independent data.

## 5. Fault-injection results (1530 pairs/condition = 30 windows × 51 subjects)

Subject-mean targeted recall with 10k cluster bootstrap CIs:

| criterion | condition | subject-mean recall | 95% CI | verdict |
|---|---|---|---|---|
| C1 spike ≥20 | spike_20 | **0.842** | [0.813, 0.869] | **PASS** (≥0.80, lower CI ≥0.60) |
| C1 spike ≥20 | spike_50 | 0.851 | [0.822, 0.878] | corroborates |
| C2 freeze_k32 | freeze_32 | **1.000** | [1.0, 1.0] | **PASS** (≥0.90) |
| C3 freeze_k16 | freeze_16 | **1.000** | [1.0, 1.0] | **PASS** (≥0.60 prov.) |
| freeze_k8 | freeze_8 | 0.001 | — | below MAX_RUN=10 — documented limitation, unchanged |
| C4a step ≥+5 | step_5 | **0.957** | [0.940, 0.972] | **PASS** (≥0.70) |
| C4b step +2 | step_2 | **0.007** | [0.001, 0.013] | **FAIL (prov.)** — honest NOT_ASSESSED dominance confirmed independently |
| C4c splice | splice | **0.542** | [0.497, 0.587] | **PASS (prov.)** (≥0.40; eligible 779/1530 — splice law NA on ~half of high-dynamics windows) |
| C6a session gap m≥3 | gap_session_3 | **1.000** | [1.0, 1.0] | **PASS (prov.)** (≥0.60) |
| C6a large gap | gap_session_10 | 1.000 | [1.0, 1.0] | corroborates |
| C6b isolated m=3 | gap_intra_3 | 0.000 targeted | — | **PASS** — correctly NOT_ASSESSED (102 incidental new-fails on 253-sample shortened windows noted) |
| C6b isolated m=10 | gap_intra_10 | 1.000 | [1.0, 1.0] | **PASS** — single-window large gap FAILs |
| C6b sub-threshold | gap_intra_1 / gap_session_1 | 0.000 | — | **PASS** — invisible as designed |
| C7 jitter σ≤3ms | jitter_1, jitter_3 | 0.000 / 0.000 | — | **PASS** — NOT_ASSESSED documented |
| jitter σ6ms | jitter_6 | 0.001 targeted (104 new-fails, 120 tier-deteriorations via irregularity path) | — | extreme irregularity detected through other evidence — documented |
| C5a unit errors | unit_a, unit_g | engine-only: 192/1530 and 22/1530 new law failures; tier deterioration 34/1530, 36/1530 | — | **diagnostic only** — consistent with 6B.1 finding (engine is not the unit authority) |
| invariance | axis_swap | 6/1530 tier changes (0.4%) | — | near-invariant; small leakage noted |
| C9 noisy rest | sitting/standing windows | activity FRR 2.3%/3.5% — natural low-dynamics controls do not reject | — | partial PASS; bit-exact rest absent from source → that clause NOT_ASSESSED |
| C10 NA honesty | per-law NA rates | see §6 | — | PASS — all NA carry reasons |
| C11 determinism | sham re-certification | **200/200 identical** (tier + law statuses + score) | — | **PASS** |

Natural observations and injected faults are reported separately;
no claim is made that naturally occurring faults were validated.

## 6. Per-law NOT_ASSESSED rates on valid windows (17,992)

| law | NA count | rate |
|---|---|---|
| ballistocardiography, joule_heating, newton_second_law, powerline_interference, inter_window_continuity | 17,992 each | 100% (session/PPG/context scope — by design) |
| resonance_frequency | 9,555 | 53.1% |
| intra_window_splice | 8,464 | 47.0% |
| step_discontinuity | 7,758 | 43.1% |
| timestamp_integrity | 64 | 0.4% |

High splice/step NA rates reflect the 6b.2 activity gates honestly
declining evidence on dynamic windows — consistent with C10.

## 7. C5 — adapter unit path (C5b, real holdout files)

`adapter_unit_eval_6b3.json` — real WISDM CSVs through
`certify_file(engine_version="v1.4.1")`:

- Header-declared units (`mps2`→m/s², `rad_s`→rad/s): inferred from
  headers, provenance recorded, conversions applied once;
  detected_hz 19.9–25.1 Hz matches source audit.
- Explicit `m/s2`+`rad/s`: scale 1.0, certified SILVER.
- Explicit `g`+`deg/s` on neutral headers: converted ×9.80665 and
  ×π/180 correctly — **but the wrongly-declared data still
  certified SILVER**, demonstrating the documented gap: a
  *declared-but-incorrect* unit cannot be detected without external
  evidence. Reported, not hidden.
- `furlongs` → `invalid_explicit` → fail closed (N/A).
- Missing units + neutral headers → `unit_unknown` → blocked (N/A).
- Conflicting explicit-vs-header (`g` vs `mps2` header) →
  `conflicting_unit_declarations` → fail closed (N/A) — the 6B.2
  addition works on real data.
- `engine_version` v1.3/v1.4/v1.4.1 selectable; `v9.9` rejected.
- Malformed values → "No complete accelerometer rows" → N/A.

## 8. FN:FR sensitivity (weighted cost = w·FN + FR, FRR=0.171)

| family | recall | FN | cost @1:1 | @3:1 | @5:1 |
|---|---|---|---|---|---|
| C1 spike ≥20 | 0.842 | 0.158 | 0.165 | 0.161 | 0.160 |
| C2/C3 freeze ≥16 | 1.000 | 0.000 | 0.086 | 0.043 | 0.029 |
| C4a step +5 | 0.954 | 0.046 | 0.109 | 0.077 | 0.067 |
| C4c splice | 0.542 | 0.452 | 0.312 | 0.382 | 0.405 |
| C6a gap m≥3 | 1.000 | 0.000 | 0.086 | 0.043 | 0.029 |

## 9. Acceptance matrix — independent holdout (6b.2)

| criterion | threshold | result | verdict |
|---|---|---|---|
| C1 spike ≥20 | ≥0.80, lower CI ≥0.60 | 0.842 [0.813,0.869] | **PASS** |
| C2 freeze_k32 | ≥0.90 | 1.000 | **PASS** |
| C3 freeze_k16 | ≥0.60 prov. | 1.000 | **PASS** |
| C4a step ≥+5 | ≥0.70 | 0.957 | **PASS** |
| C4b step +2 | ≥0.40 prov. | 0.007 | **FAIL (prov.)** |
| C4c splice | ≥0.40 prov. | 0.542 | **PASS (prov.)** |
| C5a engine units | ≥0.30 diag. | ~4–13% new-fail | diagnostic — consistent gap |
| C5b end-to-end | ≥0.80 prov. | handling verified; mislabeled-declared-unit gap demonstrated | **partial — honest gap stands** |
| C6a session gap | ≥0.60 prov. | 1.000 | **PASS (prov.)** |
| C6b isolated gaps | NA semantics | m=3 NA, m=10 FAIL, m=1 invisible | **PASS** |
| C7 jitter | NA documented | σ1/3 → 0 detected | **PASS** |
| **C8 valid FRR** | ≤0.05, CI ≤0.10 | **0.171 [0.150,0.194]** | **FAIL** |
| C9 noisy rest | must not reject | low-dynamics FRR 2.3–3.5%; exact-rest clause NA | partial PASS |
| C10 NA honesty | no silent PASS | NA rates reported, all reasoned | **PASS** |
| C11 determinism | 100% | 200/200 | **PASS** |

## 10. What is independently validated vs not

- **Independently evaluated (real holdout data):** C8 FRR, all
  fault-injection recalls, session/isolated timestamp semantics,
  adapter unit path on real files, C11 determinism.
- **Synthetic fault injection only:** fault constructions are
  injected copies — they validate detector response, not natural
  fault prevalence.
- **Development-only (unchanged):** v1.4-law behavior on
  C-MHAD/PAMAP2/NinaPro; MM-Fit w19 remains a single prior
  evaluation, not re-used.
- **NOT_ASSESSED:** C4b detail beyond the honest fail; C5b detection
  of mislabeled declared units; C9 bit-exact-rest clause; natural
  (non-injected) fault occurrence.

## 11. Limitations and unresolved items

1. **C8 FAIL is the headline.** `pointwise_jerk` false-fires on real
   dynamic activity at 20–50 Hz — a sampling-rate generalization
   failure invisible at the 100 Hz development rate. Any Milestone 7
   authorization should require either a rate-aware jerk law
   revision (new detector version, new holdout) or an explicit
   documented scope restriction (e.g., ≥100 Hz sources only).
2. Gyro↔accel streams were not hardware-synchronized; index-mapped
   pairing introduces ≤~1-sample misalignment — documented, may
   contribute marginally to coupling-law noise but cannot explain a
   17% FRR dominated by a single-axis jerk statistic.
3. WISDM activity labels support but do not perfectly prove
   "validity" (no corruption audit exists); all windows are real
   human recordings — the strongest available independent label.
4. `gap_intra_3` produced 102 incidental new-fails on shortened
   (253-sample) windows — an edge effect of the deletion
   construction, reported not hidden.
5. Axis-swap invariance leaked 6/1530 tier changes (0.4%) — minor.
6. C9 exact-rest clause unassessable (no bit-exact rest in source).

## 12. Reproducibility

```bash
python3 experiments/detector_validity_6b3/wisdm_holdout_eval.py
python3 experiments/detector_validity_6b3/adapter_unit_eval_6b3.py
# supplementary activity-resolved FRR:
#   see activity_frr_6b3.json (script inline in session; deterministic,
#   same frozen pipeline)
```

Outputs: `wisdm_holdout_6b3.json`, `wisdm_holdout_run.log`,
`adapter_unit_eval_6b3.json`, `activity_frr_6b3.json`,
`DATASET_EXPOSURE_INVENTORY_6B3.json`,
`SHA256_INVENTORY_6B3.json`.

Runtime ~317 s for the main evaluation (deterministic; engine is
stateless per certification — fresh instance per window, matching
the 6B harness; engine session state `_last_terminal_state` is
intentionally not shared across windows).
