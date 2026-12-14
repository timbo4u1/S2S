# Milestone 3G.1 — PAMAP2 Current-Engine Evidence Assessment

**Status:** implemented and executed. Evidence assessment only — no model
training, no downstream selection-effectiveness claims.
**Plan:** `experiments/cross_embodiment/MILESTONE_3G_FOUNDATION_DATA_PLAN.md`
**Spec version:** `3g.1.0` · **Engine:** `s2s_standard_v1_3` PhysicsEngine,
scoring v2, **unmodified** (read-only).

## 1. What was built

`experiments/cross_embodiment/milestone_3g/`:

- `spec.py` — frozen spec: official 54-column PAMAP2 layout, units
  provenance, device/segment mapping, six dimensions, five use-case
  profiles, verdict vocabulary, reason-code helpers.
- `pamap2.py` — strict source loader (54-col rows only; malformed rows
  counted and dropped), per-device channel extraction, sha256 per
  artifact, timestamp audit.
- `passport.py` — versioned Evidence Passport schema + deterministic
  JSONL serialization.
- `dimensions.py` — six-dimension assessment (physical validity derived
  strictly from law-level tri-state; never a score).
- `verdicts.py` — four-outcome use-case verdicts + reason codes.
- `views.py` — corpus views + summary statistics.
- `runner.py` — orchestration; one `PhysicsEngine` per
  (subject × device) so `inter_window_continuity` carries across that
  stream's windows in chronological order.
- `tests/test_3g_passport.py` — 19 tests.

## 2. Preflight findings

- Branch `feat/cross-embodiment-mmfit-3f2b` @ `07bf577fa`; only tracked
  modification = readiness matrix (preserved); all untracked trees intact.
- Source: `~/S2S_data/pamap2/subject101–109.dat` — 9 files, official
  54-column format. Column mapping verified against the UCI spec:
  hand IMU cols 3–19, chest 20–36, ankle 37–53 (temp, acc16g, acc6g,
  gyro, mag, orientation). Units **documented** (accel m/s², gyro rad/s)
  — used as recorded; empirical |a|≈9.8 m/s² corroborates but was not
  used as evidence.
- subject109 has only 8,477 rows (~1.4 min → 33 windows/device) —
  retained and flagged, not silently dropped.
- Timestamp audit: merged 100 Hz timeline, perfectly regular in all
  inspected files (median dt 10 ms, 0 duplicates/reversals); caveat
  recorded — the three IMUs' real rates differ <0.4 % and per-device
  true sample times are not separately recorded.

## 3. Assessment execution

- **31,851 evidence segments** = 10,617 non-overlapping 256-sample
  windows × 3 devices × 9 subjects. Devices kept strictly distinct;
  no cross-device merging anywhere.
- 25,602 windows certified by the engine; **6,249 skipped** because the
  window contained NaN in accel/gyro (counted as
  `physical_validity=NOT_ASSESSED:INVALID_INPUT_PRESENT`, never run,
  never imputed). Per-subject NaN-window counts are in the manifest
  totals (`nan_skipped` per subject; e.g. subject102: 1,136).
- Malformed rows: 1 dropped in subject101, 0 elsewhere.
- Trailing partial windows (<256 rows) unwindowed and counted.

## 4. Results — verified physical evidence

**Dimension status distribution (all 31,851 segments):**

| Dimension | PASS | WARNING | REJECTED | NOT_ASSESSED |
|---|---|---|---|---|
| provenance | 31,851 | 0 | 0 | 0 |
| temporal_integrity | 31,851 | 0 | 0 | 0 |
| physical_validity | 6,194 (19.4%) | 8,498 (26.7%) | 10,910 (34.3%) | 6,249 (19.6%) |
| semantic_observability | 0 | 21,597 (67.8%) | 0 | 10,254 (32.2%) |
| compositional_evidence | 0 | 31,851 | 0 | 0 |
| uncertainty_missingness | 0 | 31,851 | 0 | 0 |

**Engine tier reference** (assessed windows only, n=25,602 — reference
detail, not a gate): GOLD 7,973 (31.1%), SILVER 14,325 (56.0%),
BRONZE 1,074 (4.2%), REJECTED 2,230 (8.7%). **Non-degenerate variation
under the current engine** — the 3G.0 open question is answered: tier
variation survives scoring v2.

**Top law failures** (windows with ≥1 FAIL): innovation_kurtosis 6,083;
temporal_autocorrelation 4,689; imu_internal_consistency 4,610;
spectral_flatness 3,360; resonance_frequency 832 (hand only — chest/
ankle correctly NOT_ASSESSED via uncalibrated segment); cross_axis_cohesion
840; pointwise_jerk 352; rigid_body_kinematics 84.

**Physical-validity rule (documented, plan §1.3):** any assessed-law
FAIL ⇒ dimension REJECTED; any low-confidence (<60) PASS ⇒ WARNING;
zero assessed laws ⇒ NOT_ASSESSED. This is intentionally stricter than
the engine tier (a single law failure rejects the dimension) — the
tier is preserved in each passport as `engine_tier_reference` for
consumers wanting tier-level nuance.

## 5. Use-case verdicts

| Use case | ADMISSIBLE | CONDITIONAL | BLOCKED_NOT_ESTABLISHED | INADMISSIBLE |
|---|---|---|---|---|
| inertial_movement_pretraining | 6,194 (19.4%) | 8,498 (26.7%) | 6,249 (19.6%) | 10,910 (34.3%) |
| human_activity_learning | 0 | 9,384 (29.5%) | 11,557 (36.3%) | 10,910 (34.3%) |
| action_sequence_learning | 0 | 9,384 (29.5%) | 11,557 (36.3%) | 10,910 (34.3%) |
| robot_behavior_cloning | 0 | 0 | 31,851 (100%) | 0 |
| contact_aware_manipulation | 0 | 0 | 31,851 (100%) | 0 |

- `human_activity_learning`/`action_sequence_learning` reach at most
  CONDITIONAL because semantic observability is WARNING (protocol
  labels, unverified) and compositional evidence is WARNING — honest,
  not a defect.
- Both robot use cases are BLOCKED_NOT_ESTABLISHED for every segment
  via `EMBODIMENT_SCOPE_UNSUPPORTED:human_wearable` — PAMAP2 contains
  no robot embodiment, contact, or object-state evidence. This is the
  designed behavior, not a failure.
- No global usability verdict exists anywhere.

## 6. Inherited vs. measured vs. unavailable evidence

- **Measured at segment scope:** all six dimensions' primary checks
  (law statuses, window timestamp regularity, NaN presence, activity
  purity).
- **Inherited (declared):** stream-level timestamp audit →
  `temporal_integrity` details; dataset-level unit provenance →
  `provenance`/`modalities`. Inheritance is recorded per item with
  origin scope; nothing dataset-level implies segment validity.
- **Unavailable (NOT_ASSESSED, with reasons):** EMG/PPG/thermal-dependent
  laws (newton, bcg, joule); resonance on chest/ankle
  (`SEGMENT_NOT_CALIBRATED`); powerline (<125 Hz); acc6g/mag/temp/
  orientation/hr channels (no applicable law); activity_id=0 windows
  (unlabeled); all transition/precondition/contact/object-state
  evidence.

## 7. Outputs

- `outputs/passports.jsonl.gz` — 31,851 passports, one per segment,
  deterministic serialization.
- `outputs/use_case_views.json` — segment IDs grouped by verdict per
  use case (order preserved).
- `outputs/assessment_summary.json` — all distributions above +
  per-subject/device/activity coverage + subject manifest with hashes.
- `outputs/reproducibility_manifest.json` — spec/engine versions,
  per-subject sha256, window geometry, totals.

## 8. Tests

`tests/test_3g_passport.py`: **19 tests, all pass** — schema, six
dimensions, deterministic serialization, hash integrity (raw source
verified byte-identical before/after load), scope/inheritance fields,
verdict precedence (all four outcomes + REJECTED-dominates +
embodiment gate + optional-dimension non-gating), NOT_ASSESSED vs
REJECTED distinction, reason-code completeness, view grouping/order,
summary math, and a real-data end-to-end run on subject109.

Focused+relevant suite (3G + 3F.3 + adapter + schema + physics laws):
**141 passed**. Full suite: **615 collected, 614 passed, 1 failed**
(209.5 s) — sole failure `tests/test_sensor_freeze.py::
test_latency_budget` (5.82 ms vs 5 ms), the same known timing-sensitive
flake seen in prior runs (5.18/5.26 ms); unrelated to 3G.1, not weakened.

## 9. Interpretation (research, not validation)

- The infrastructure works end-to-end: reproducible, traceable,
  use-case-specific evidence profiles on real human inertial data.
- ~19 % of windows are physically clean (PASS); ~35 % show at least one
  law violation; ~20 % could not be assessed (NaN inputs). This is
  honest evidence, not a quality ranking.
- Semantic and compositional dimensions correctly cap human-activity
  uses at CONDITIONAL and block robot uses entirely — the framework
  refuses to overclaim.
- **Not established:** anything about downstream learning benefit,
  action composability, or robotics integration. 3G.2+ remain gated on
  review.

## 10. Regression record

Focused suite 141/141 pass. Full suite result recorded in final report
(known timing-sensitive `test_latency_budget` may flake; not weakened).

## 11. Working-tree preservation

Only additions under `milestone_3g/` + `tests/test_3g_passport.py` +
this report. Readiness matrix, 3F.3 plan/outputs, audit, and all
untracked trees untouched. No staging/commits/pushes/PRs.
