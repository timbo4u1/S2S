# HOLDOUT_PROTOCOL_6B4 — Locked pre-evaluation protocol

**Status: LOCKED before any detector outcome was examined on the
selected holdout.** Written after detector freeze, before the
one-time evaluation.

Milestone: 6B.4 — sampling-rate-robust spike detection, candidate
`6b.3` (`s2s_physics_v1_4_2.py`).

---

## 1. Frozen detector under test

| artifact | sha-256 |
|---|---|
| `s2s_standard_v1_3/s2s_physics_v1_4_2.py` (detector_revision `6b.3`) | `5a750a6302f36f498f161798558f36aa3041dbfce86837c5ccadc08220092ef8` |
| `s2s_standard_v1_3/adapters/column_detect_v1_4_2.py` | `5e650dd373e1e0263fc29b74bcde9818415640bb7c5c2748fdfac5a08ca34ce9` |
| `tests/test_physics_v14_2_6b4.py` | `73ce124aef2ebac11b9b7be1405ec7e3ba8e791bdd0dd55366f9f010e8bd21c1` |

Inherited unchanged (verified against `SHA256_INVENTORY_6B2/6B3`):
v1.3 `5f4539de…`, v1.4 `a5dfe6f9…`, v1.4.1 `9f2465e8…`, adapters
`37c39fe7…`/`f66491b6…`. Selection policy `3g.2.selection.v3.2.2`,
package `3G.4.6` untouched.

## 2. Holdout selection

**Selected: Opportunity UCIDataset** (local copy
`/Users/timbo/S2S_data/OpportunityUCIDataset/dataset/`, 24 `.dat`
files, sha-256 inventory in
`experiments/detector_validity_6b4/opportunity_source_hashes.txt`).

Qualification vs the 6B.3 exposure inventory
(`experiments/detector_validity_6b3/DATASET_EXPOSURE_INVENTORY_6B3.json`):

- **No detector-development exposure**: classified
  "potentially-eligible-not-selected" in 6B.3; no experiment ever
  loaded it (feasibility audit mention only). PhysicsEngine has
  never run on it. Now consumed by this one-time evaluation.
- **WISDM reclassified**: previously-used holdout →
  development-exposed (used for 6b.3 diagnostics only, never for
  threshold fitting beyond the single documented isolation
  parameter chosen on dev data).
- **Subjects/sessions**: S1–S4 × {ADL1–5, Drill} = 24 sessions,
  subject-disjoint sessions, no overlap with PAMAP2/NinaPro/C-MHAD/
  MM-Fit/WISDM subjects.
- **Modalities**: body-worn IMU accelerometers (documented
  `column_names.txt`: columns 38–40 = `InertialMeasurementUnit
  BACK` accelerometer, unit **milli-g**, rounded to integer).
- **Timestamps**: column 1 `MILLISEC`, nominal 30 Hz (measured
  median Δt = 33 ms).
- **Gyroscope**: columns 41–43 document `unit = unknown` →
  **excluded**; `gyro` is supplied as zeros and all gyro-dependent
  laws degrade to their documented NOT_ASSESSED/skip paths. This is
  a declared coverage limitation, not hidden.
- **Valid-data labels**: `Locomotion` column (244): 0=null,
  1=Stand, 2=Walk, 4=Sit, 5=Lie.

### Alternatives considered and rejected

- **HuGaDB**: archive corrupt (no central directory) — ineligible.
- **WEAR**: accel-only, no timestamps, normalized units — ineligible.
- **MM-Fit other subjects / DROID / ALOHA**: unavailable or
  excluded by milestone restriction.
- **Personal iPhone recordings** (`~/Downloads/2026-02-27_*`):
  ~100 Hz, accel+gyro, single subject, ~256 s total — retained as a
  possible supplementary case study only; not selected as primary
  because one subject cannot support population-level C8 inference.

## 3. Signal contract

- Accel: columns 38–40 (1-indexed) → `accel`, converted
  `value × 0.00981` → m/s² (documented milli-g → SI at the
  evaluation boundary; provenance recorded per window).
- Gyro: zeros (unit unknown → not interpretable; documented).
- Timestamps: `MILLISEC × 1e6` → `timestamps_ns`.
- Windows: non-overlapping **128-sample** windows (~4.2 s at 30 Hz)
  inside each `.dat` file; windows containing any NaN accelerometer
  sample are excluded.
- **Valid window**: every sample's `Locomotion` label identical and
  ∈ {1,2,4,5} (Stand/Walk/Sit/Lie) — real human locomotion,
  label-independent of the detector.

## 4. Engine lifecycle (6B.3 finding, mandated)

- **Fresh `PhysicsEngineV142` instance per certification.** Engine
  session state (`_last_terminal_state`) must never leak across
  unrelated windows or subjects.
- Baseline arm uses fresh `PhysicsEngine` (v1.3) per window —
  identical lifecycle semantics for old-vs-new comparison.
- Session-context gap tests reuse one engine across two
  intentionally-contiguous windows only.

## 5. Evaluation arms (executed once)

### A. Natural valid-data FRR (C8)

- Deterioration definition identical to 6B/6B.3: tier-rank drop
  vs v1.3 OR any law FAIL under 6b.3 that v1.3 did not produce.
- Subject-mean FRR over S1–S4 (subject = cluster unit),
  10,000-replicate subject-cluster bootstrap, seed `20260715`.
- Locked acceptance: subject-mean FRR ≤ 5%, upper 95% CI ≤ 10%.
- Per-law false-positive attribution; per-activity (Stand/Walk/
  Sit/Lie) stratification.

### B. Controlled fault injection (copies of holdout windows)

Locked parameter table (same physical definitions as 6B.3):

| fault | definition | target law(s) |
|---|---|---|
| spike +20 / +50 m/s² | single-sample accel offset | pointwise_jerk |
| step +5 / +2 m/s² | sustained level shift, mid-window | step_discontinuity |
| freeze k=16 | 16 identical consecutive samples | sensor_freeze |
| splice | second-half mean/variance regime change | intra_window_splice |
| session gap m=10 | boundary timestamp gap | timestamp_integrity |
| jitter σ=3 ms | Gaussian timestamp jitter | timestamp_integrity |

- Injection applied to valid windows only; per-subject cap 30 fault
  windows; RNG seed `20260715`.
- Recall reported per fault class; C1 gate: severe-spike recall
  ≥0.80, lower 95% CI ≥0.60.

### C. C11 determinism

200 sham re-certifications of identical input on fresh engines —
100% identical tier/law-status signatures required.

## 6. Criteria matrix

C1–C11 assessed vs locked Amendment 6A.1 thresholds. C4b (medium
step) remains provisional and was independently failed in 6B.3 —
reported, not removed. Criteria not assessable on this holdout
(e.g. EMG/PPG-dependent laws, gyro-dependent laws) are NOT_ASSESSED
with reasons — never converted to PASS.

## 7. Prohibitions

- No detector/adapter/threshold modification after freeze.
- No tuning on Opportunity outcomes; one evaluation only.
- If C8 fails, this holdout is consumed for revision 6b.3; any
  further revision requires another untouched holdout.
- Original `.dat` files immutable; all outputs under
  `experiments/detector_validity_6b4/`.
