# Holdout Protocol 6B3 — Independent Evaluation of Detector Candidate 6b.2

**Locked before any detector outcome on the holdout was examined.**
This protocol fixes dataset, selection, windowing, units, statistics
and seeds in advance. It does not modify detector code, thresholds,
laws, scoring, Amendment 6A.1 criteria, selection policy v3.2.2, or
package 3G.4.6.

## 1. Candidate under test (frozen)

| artifact | sha256 |
|---|---|
| `s2s_standard_v1_3/s2s_physics_v1_4_1.py` (detector_revision `6b.2`) | `9f2465e840ddac794390d714a1d0d9c820b19221ef947bc6b0bf63fecf5eb6f1` |
| `s2s_standard_v1_3/adapters/column_detect_v1_4_1.py` | `f66491b6be26bb863dc4bdbe3278ce6f8b35a7ef338d3f0fb1babba64b23bab5` |
| `s2s_standard_v1_3/s2s_physics_v1_3.py` (comparison baseline only) | `5f4539de4493f320ca0bd9bfc843d970b762835b11c40c2a8b1e670c61c8ddc2` |

Baseline engine v1.3 is run alongside 6b.2 **only** to reproduce the
6B.1-style deterioration definition (tier drop or new law FAIL vs the
legacy engine). It is not a candidate.

## 2. Holdout dataset

**WISDM Smartphone and Smartwatch Activity and Biometrics Dataset**
(Gary Weiss, Fordham University), `raw/` phone distribution.

- Subjects: **all 51** (IDs 1600–1650). No subject exclusion —
  none were used in any prior experiment.
- Modalities: phone accelerometer + gyroscope (separate files per
  subject per modality).
- Activities: up to 18 labeled activities × ~3 min each.
- Units (authoritative, `WISDM-dataset-description.pdf`):
  accelerometer **m/s²**, gyroscope **rad/s**.
- Timestamps: Unix epoch, nanosecond resolution, per-stream.
- Prior exposure: classifier benchmarks only, using a bespoke
  4-rule `simple_certify` scorer that is NOT the PhysicsEngine and
  shares no laws, thresholds, or scoring. **PhysicsEngine has never
  been executed on WISDM.** Residual exposure documented in
  `experiments/detector_validity_6b3/DATASET_EXPOSURE_INVENTORY_6B3.json`.
- Source identity: SHA-256 of all 102 raw files recorded in the
  inventory JSON (`raw/phone/{accel,gyro}/data_<subj>_*_phone.txt`).

### Known source limitations (declared, not repaired)

- Accelerometer and gyroscope streams carry **unsynchronized
  clocks** (different epoch offsets, ~250 ms start offset, slightly
  different effective rates). Gyro is paired to accel **within each
  activity block by linear index mapping**; absolute gyro timestamps
  are discarded and gyro inherits the accel clock. Sub-sample
  alignment error ≤ ~1 sample is assumed and documented.
- Effective sampling rate varies by device (~19.9 Hz or ~49.8 Hz
  median dt observed in audit); `declared_hz` is estimated **per
  subject file** from the median positive accel dt, rounded to 0.1 Hz.
- A small number of non-positive accel dt values exist per file
  (real clock noise, ≤ ~10 per ~90k samples) — left as-is.

## 3. Windowing and validity

- Window length **256 samples**; non-overlapping stride 256.
- Windows are formed **within a single activity block** only
  (windows may not span an activity boundary). Blocks shorter than
  256 samples contribute no windows.
- Every window is a **genuine valid recording** — real human
  activity, uncorrupted. Validity is established by the dataset's
  activity labels and recording provenance, **independent of the
  detector**. There is no separate "invalid" natural class; all
  natural windows are valid controls.
- Per-window record kept only for windows that deteriorate or fail
  (plus aggregate counts) to bound output size; aggregates are
  complete for all windows.
- `segment="hand"`, `device_id="wisdm_phone_<subj>"`,
  `session_id="wisdm_<subj>"`.
- Session context: for consecutive windows **within the same
  activity block**, `_session_prev_ts_ns` is supplied to the engine
  (previous window's terminal accel timestamp) so C6a session-gap
  semantics are exercised on real session structure.

## 4. Evaluation arms (run once each)

- **A. Natural valid-data:** all windows × {v1.3, 6b.2}.
  FRR = fraction of valid windows where 6b.2 **deteriorates vs v1.3**
  (tier rank drop, or ≥1 law FAIL in 6b.2 not failed in v1.3) —
  identical definition to the 6B.1/6B.2 C8 computation.
- **B. Controlled fault injection:** locked protocol below, applied
  in memory to copies; originals immutable.
- **C. Adapter unit path (C5b):** a fixed subset of real WISDM data
  written to CSV with unit-bearing headers, certified through
  `column_detect_v1_4_1.certify_file(engine_version="v1.4.1")`;
  adversarial metadata cases (unknown/missing/malformed/conflicting
  units) on derived copies.
- **D. C11 determinism:** 200 valid windows sham re-certified;
  tier + law statuses + score must be identical.

## 5. Fault-injection protocol (locked parameters)

Applied per subject to a **fixed deterministic subset**: for each
subject, up to **30 windows** drawn with `random.Random(seed)` from
that subject's valid windows (seed below), each condition applied
once per drawn window where feasible. Donor for splice = window from
a **different subject**, same protocol as 6B.

| id | construction | parameters |
|---|---|---|
| F1 spike | +offset on one accel axis, 1 sample | +5, +20, +50 m/s² |
| F2 step | constant z-axis bias from midpoint | +2, +5 m/s² (C4b/C4a) |
| F3 freeze | last k samples repeat sample n−k−1 | k = 8, 16, 24, 32 (prereg spec) |
| F4 splice | second half replaced by other-subject window | midpoint boundary |
| F5 gap | delete m consecutive samples mid-window | m = 1, 3, 10; **session-context** evaluation (prev window terminal ts supplied) |
| F6 jitter | Gaussian timestamp perturbation, monotonic redraw | σ = 1, 3, 6 ms |
| F7 unit-a | accel ÷ 9.81 passed as m/s² | engine-level diagnostic |
| F8 unit-g | gyro × 180/π passed as rad/s | engine-level diagnostic |
| F9 axis-swap | swap accel x/z (invariance control) | joint accel+gyro |

Per-condition metrics: eligible/detected at **law level**
(target laws per prereg) and **tier deterioration vs v1.3** on the
same faulted window. Ground truth assigned at injection; never
inferred from detector output. Provenance (source ids, injection
params, payload hashes) recorded per the fault protocol §2 —
hashes computed for a deterministic sample (every 10th injected
window per condition) to bound output size.

## 6. Statistical methods (locked)

- Inferential unit = **subject** (51 subjects). Never window-level.
- Per-subject rates → equal-weight subject mean.
- 95% CI: **subject-cluster bootstrap, 10,000 replicates**,
  `numpy.random.default_rng(20260715)` — seed fixed here.
- C8 acceptance (unchanged): subject-mean FRR ≤ 0.05 **and** upper
  95% CI ≤ 0.10.
- FN:FR sensitivity at **1:1, 3:1, 5:1**: weighted cost
  `C_w = w_FN·(1−recall_macro) + w_FR·FRR_macro` reported per
  criterion family (spike/freeze/step-splice/gap) and overall, where
  `w_FN:w_FR` is the stated ratio. Documented as sensitivity
  analysis, not a gate replacement.
- Where n is insufficient for a criterion, report screening-grade
  and say so.

## 7. Criteria assessment map

| criterion | assessable on WISDM? |
|---|---|
| C1 spike ≥20 | yes (F1 +20/+50) |
| C2/C3 freeze k32/k16 | yes (F3) |
| C4a step ≥+5 | yes (F2 +5) |
| C4b step +2 | yes (F2 +2) — provisional |
| C4c splice | yes (F4) — provisional |
| C5a engine unit recall | yes, diagnostic only (F7/F8) |
| C5b end-to-end units | partial — real-file adapter path + adversarial metadata on derived CSVs |
| C6a session gap m≥3 | yes (F5 with session context) — provisional |
| C6b isolated gaps | partially — single-window gap eval without session context on a subset |
| C7 jitter | yes (F6) — NA acceptable if documented |
| C8 valid FRR | yes — primary question |
| C9 noisy rest | partial — sitting/standing activities are natural low-dynamics controls; no bit-exact rest in source |
| C10 NA honesty | yes — per-law NA rates reported |
| C11 determinism | yes (sham re-certification) |

## 8. One-time execution rule

The evaluation script runs **once** against the frozen artifacts.
Results are reported as obtained — PASS, FAIL, or NOT_ASSESSED.
No detector, adapter, threshold, or selection change is permitted
in response to outcomes. Any bug discovered post-run is reported as
a limitation, not fixed and re-run.

## 9. Reproducibility

- Script: `experiments/detector_validity_6b3/wisdm_holdout_eval.py`
- Outputs: `experiments/detector_validity_6b3/wisdm_holdout_6b3.json`
  (+ `.log`), `adapter_unit_eval_6b3.json`.
- Source hashes: `DATASET_EXPOSURE_INVENTORY_6B3.json`.
- Report: `docs/research/DETECTOR_INDEPENDENT_VALIDATION_6B3_REPORT.md`.
