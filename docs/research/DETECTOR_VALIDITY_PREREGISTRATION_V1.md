# Detector Validity Preregistration v1

**Status: LOCKED for baseline evaluation.** This protocol MUST be
completed and frozen before any detector modification. Detector
source, thresholds and laws are unchanged at lock time
(`s2s_physics_v1_3.py` SHA-256
`5f4539de4493f320ca0bd9bfc843d970b762835b11c40c2a8b1e670c61c8ddc2`,
scoring_version 2, HEAD `07bf577fade79a94757ec174fa145ac6bb444f3c`).

Central hypothesis under test:

> Evidence-based S2S detection and selection can identify corrupted
> motion data whose inclusion reduces downstream ML performance,
> while retaining legitimate data.

## 1. Scope

This preregistration covers **detector validity** (can the detector
find injected corruption without rejecting valid data?) and the
**downstream-utility pilot gate** (does corruption actually hurt a
classifier?). It does NOT cover selection-policy changes, package
contracts, or robot training.

## 2. Datasets and holdout assignment

| role | dataset | justification |
|---|---|---|
| Development / baseline | C-MHAD (waist, 12 subjects, 120 trials) | Already exposed: Part A/B ran the full paired protocol. Used for baseline reproduction AND old-vs-new side-by-side reruns ONLY. Never a pristine holdout. |
| Blind holdout (candidate) | MM-Fit w19 bounded subset | Exposure audit (`DATASET_EXPOSURE_INVENTORY_6A.json`): PhysicsEngine never executed, no detector outputs examined, no thresholds tuned, no fault injection, no algorithm selection. PREREQUISITE: axis-unit verification documented inside this protocol before certification (verification ≠ tuning). Only the locally acquired w19 subset is in scope; expanding subjects is out of scope for v1. |
| Synthetic controls | OU generator + deterministic fixtures | Exposed testbed; used for unit-level edge cases only, never for headline metrics. |

If MM-Fit axis units cannot be verified, the blind evaluation is
DECLARED UNAVAILABLE — no substitute dataset is manufactured.

## 3. Injection protocol

`FAULT_INJECTION_PROTOCOL_V1.md` — faults F1–F10, ≥3 severity
levels where meaningful, full provenance (source identity, fault,
severity, location, seed, original+modified SHA-256, ground-truth
label). Injection occurs in memory only; originals untouched.
Training-data injection happens AFTER subject-level splitting
(§6).

## 4. Metrics (per fault type × severity)

Primary metric — **paired detection** (same definition as Part B so
numbers are comparable):

- `primary_new_failure`: ≥1 law transitions PASS→FAIL, eligible
  when ≥1 original PASS law remains assessable.
- `targeted_detection`: ≥1 predeclared target law transitions
  PASS→FAIL (targets: sensor_freeze→`sensor_freeze`;
  spike→`pointwise_jerk`,`jerk_bounds`;
  splice→`intra_window_splice`; others untargeted).
- `tier_deterioration`: tier rank decreases (GOLD>SILVER>BRONZE>
  REJECTED ordering per engine).

Secondary metrics:

- Detection recall = detected/eligible per condition.
- False-rejection rate (FRR) = fraction of GENUINE valid windows
  whose tier deteriorates or gain ≥1 law failure vs themselves
  (sham control: identical re-certification must be deterministic).
- Precision/false-positive rate on the valid population.
- NOT_ASSESSED rate per law and per window.
- Tier confusion matrix (original tier × faulted tier).
- Subject-level variability: per-subject rates reported; the
  inferential unit is the SUBJECT (or session), never the window.

## 5. Uncertainty quantification

- Point estimates reported per subject, then aggregated as the
  **equal-weight subject mean** (as in Part B).
- 95% confidence intervals via **subject-level cluster bootstrap**
  (10,000 replicates, resampling subjects with replacement). Windows
  from one subject are NEVER treated as independent.
- For the ML experiment (§6 of the protocol doc), subject-level
  bootstrap CIs on the metric difference between arms.

## 6. Acceptance criteria — PROPOSED thresholds (to be locked on approval)

Rationale framework: missed corruption (FN) silently poisons
training data; false rejection (FR) discards legitimate data and
shrinks effective dataset size. For a filter whose retained set
feeds training, we weight FN cost ≈ 3× FR cost (a corrupted window
can degrade many gradient steps; a rejected valid window costs only
its own data). Proposed criteria for the CORRECTED detector
(baseline numbers in §7 are predictions, not criteria):

| criterion | proposed threshold | rationale |
|---|---|---|
| C1 spike recall (targeted or primary, sev ≥20 m/s²) | ≥0.80 subject-mean, lower 95% CI ≥0.60 | spikes are unambiguous corruption; baseline 0% targeted |
| C2 freeze_k32 recall | ≥0.90 | already ~100% at law level — must not regress |
| C3 freeze_k16 recall | ≥0.70 | baseline ~44%; recoverable per Part B prediction |
| C4 step/splice targeted-or-primary recall (sev ≥medium) | ≥0.60 | baseline ~0–19% |
| C5 unit-error recall | ≥0.50 | baseline 6–17%; hard but consequential |
| C6 timestamp gap m≥3 recall | ≥0.50 | baseline ≤2%; requires session-context law or honest NOT_ASSESSED accounting |
| C7 jitter σ≤3ms | NOT_ASSESSED acceptable; if assessed, recall ≥0.30 OR documented limitation | physically near-impossible single-window |
| C8 valid-data FRR (all valid controls incl. stillness-noisy, periodic, transitions, high-accel, orientation) | ≤0.05 subject-mean, upper 95% CI ≤0.10 | false rejection directly shrinks training data |
| C9 stillness handling | bit-exact rest may reject (documented); noisy rest MUST NOT reject | real sensors always noisy |
| C10 NOT_ASSESSED honesty | no law may silently PASS on unsupported evidence; NOT_ASSESSED rate reported per law | prevents fake coverage |
| C11 determinism | sham re-certification identical (tier + law statuses) on 100% of sampled windows | reproducibility floor |

Sample-size requirements: C-MHAD provides 12 independent subjects —
subject-level CIs will be wide (±0.15–0.25 typical); treat as
screening-grade. MM-Fit w19 adds a second independent subject pool
for the blind run; combined n≈19 subjects for holdout claims.
Where a criterion cannot be powered at n=19, the report MUST say so
rather than overclaim.

Consequence accounting: a missed corruption (FN) can contaminate
thousands of training windows downstream; a false rejection costs
one window. Criteria above reflect FN:FR ≈ 3:1.

## 7. Baseline predictions (Part B, pre-v2 engine; v2 subset confirms pattern)

These are PREDICTIONS ABOUT THE CURRENT BASELINE, recorded before
the corrected detector exists — they are NOT acceptance criteria:

- P1 freeze_k32: detected at law level (~100%); tier propagation
  weak (~34%) → "recoverable" confirmed at law level.
- P2 spikes: targeted-law detection 0% across severities; primary
  detection severity-dependent (23%→99%).
- P3 steps/splices: rewarded or GOLD-preserving in a large fraction
  (splice: 71% faulted GOLD).
- P4 unit errors: 6–17% primary detection.
- P5 timestamp gaps/jitter: ≤2% / 0%.
- P6 pure sine without gravity offset: GOLD (zero failed laws) —
  law-coverage artifact.
- P7 valid stillness: noisy rest survives (BRONZE); bit-exact rest
  REJECTs (irreducible ambiguity).

## 8. Lock procedure

1. This document + fault spec + exposure inventory + baseline
   report are frozen (hashes recorded in the milestone manifest).
2. Detector modification may begin only after explicit approval of
   §6 thresholds and the MM-Fit holdout decision.
3. The blind MM-Fit evaluation runs ONCE, after the corrected
   detector is implemented, under this identical protocol.
4. Any post-hoc criterion change requires a documented amendment
   with rationale — never silent retuning.

---

## Amendment 6A.1 — Approved Threshold Decisions

**Amendment date:** 2025-12-08 (Milestone 6A.1 finalization).
**Authority:** user decisions D1–D5. The original §6 proposals
above are preserved verbatim as history; this amendment records
the approved final criteria. Where an approved value differs from
the §6 proposal, the §6 row remains visible above.

### A1. Final acceptance criteria (approved)

| id | approved criterion |
|---|---|
| C1 | spike recall ≥0.80 subject-mean, lower 95% CI ≥0.60, at severity ≥20 m/s² |
| C2 | freeze_k32 recall ≥0.90 **at law level**; tier deterioration reported separately (not gated) |
| C3 | freeze_k16 recall ≥0.60, lower 95% CI ≥0.40 — **PROVISIONAL** pending the k=8–32 severity sweep |
| C4a | large step ≥+5 m/s² recall ≥0.70 |
| C4b | medium step recall ≥0.40 — **PROVISIONAL** |
| C4c | medium splice recall ≥0.40 — **PROVISIONAL** |
| C5a | engine-only unit-error recall ≥0.30 — **diagnostic only** (not an acceptance gate) |
| C5b | end-to-end unit-error recall ≥0.80 (adapter unit-validation + engine) — **PROVISIONAL** |
| C6a | session-context timestamp gap m≥3 recall ≥0.60 — **PROVISIONAL** |
| C6b | single-window gaps MUST return NOT_ASSESSED (a single window cannot detect a 3-sample gap; scoring it would invent certainty) |
| C7 | jitter σ≤3 ms: NOT_ASSESSED acceptable **if explicitly documented**; if assessed, recall ≥0.30 or documented limitation |
| C8 | valid-data FRR ≤0.05 subject-mean, upper 95% CI ≤0.10 |
| C9 | genuine noisy rest MUST NOT be rejected; bit-exact rest may be NOT_ASSESSED |
| C10 | no silent PASS; report all law applicability and NOT_ASSESSED outcomes per law |
| C11 | 100% deterministic sham re-certification (tier + law statuses) |

### A2. Required definitions (must be fixed before test generation)

The following must be numerically defined in the fault-injection
implementation before any examples are generated. Definitions are
implementation-time specifications; detector thresholds remain
unchanged.

- **Large step:** a constant bias added to specified accel axes
  for a contiguous suffix of the window, magnitude ≥+5 m/s² on at
  least one axis, sustained ≥25% of window duration (≥64 samples
  at 256-sample/100 Hz). Axis/vector interpretation: bias applied
  to the accelerometer vector (all three axes may share a
  common-mode component or a single-axis component — both
  variants required).
- **Medium step:** same construction, magnitude in [+2, +5) m/s².
- **Medium splice:** replacement of the second half of the window
  with a contiguous segment from an independent recording of a
  different subject or different trial, with a boundary at the
  window midpoint.
- **Freeze k:** the final k consecutive samples (k ∈ {8, 16, 24,
  32}) are replaced by repeats of the sample at index n−k−1;
  i.e., samples [n−k, n) all equal sample n−k−1's values.
  k=32 = 320 ms at 100 Hz.
- **Gap m≥3:** deletion of m consecutive samples (m ∈ {3, 10}
  reported; m=1 as sub-threshold control) with timestamps
  preserved as the original absolute values minus removed span —
  i.e., the remaining timestamps show the gap; evaluated ONLY in
  session context (window + predecessor/successor). Sampling-
  frequency context: nominal 100 Hz declared; gap detectable via
  timestamp deltas.
- **Unit-error scenarios:** (a) accel values in g passed as m/s²;
  (b) gyro values in deg/s passed as rad/s; (c) accel divided by
  9.81 passed as m/s². Supported conversions: ×9.80665
  (g→m/s²), ×π/180 (deg/s→rad/s), ÷9.80665 (m/s²→g). Unsupported
  unit declarations must return NOT_ASSESSED, never PASS.

### A3. Weighting record

- Headline FN:FR weighting for training-data curation: **3:1**
  (missed corruption ≈3× cost of false rejection).
- Sensitivity analyses required at **1:1** and **5:1**; 5:1 applies
  to catastrophic faults (C1 sev≥20, C2, gross unit errors).
- These are evaluation priorities, NOT replacements for the
  per-criterion acceptance gates in A1.

### A4. Statistical limitations (binding)

- Unit of inference: SUBJECT (C-MHAD) / SESSION (MM-Fit w19).
- 95% CIs via subject-level cluster bootstrap, 10,000 replicates.
- C-MHAD: 12 subjects — exposed development/comparison data only.
- MM-Fit w19: ONE conditional single-subject holdout; no
  cross-subject generalization claims permitted.
- 13 sessions/subjects are NOT 13 independent subjects in the
  generalization sense; w19 contributes n=1.
- Evidence classification: screening-grade (C-MHAD) vs
  single-subject confirmatory-at-best (w19). Underpowered
  criteria MUST be flagged, not overclaimed.

### A5. MM-Fit holdout conditions (D2 — conditionally approved)

Before the ONE-TIME detector evaluation:

1. Verify axis mapping and source-document unit labels per
   `MMFIT_W19_UNIT_VERIFICATION_6A1.md`.
2. Confirm accelerometer uses author-documented m/s²; gyroscope
   author-documented rad/s.
3. Do NOT infer units from numerical magnitude or plausibility.
4. Do NOT execute detector scoring on the holdout before the
   corrected detector is frozen.
5. If authoritative axis mapping cannot be verified, the affected
   modality is UNSUPPORTED and MUST NOT be certified.

### A6. C-MHAD role (D3 — approved)

Exposed comparison dataset for identical old-versus-new detector
evaluation under this protocol. NOT a blind holdout. Never
presented as pristine.

### A7. CI design (D4 — design-approved)

- Fast required PR CI (compile, focused unit/contract/security/
  changed-component tests).
- Scheduled/manual full regression (offline deps, cached assets,
  package integrity, dedicated latency benchmark vs 5 ms budget).
- No weakening of functional or security requirements.
- Workflow files NOT modified by this amendment; implementation is
  a separate task.

### A8. Detector development authorization (D5 — approved)

Detector implementation is AUTHORIZED to begin under a separate
Milestone 6B task, subject to this amendment being internally
consistent. The existing detector (SHA-256 above, scoring_version
2) is preserved as the FROZEN BASELINE for all old-vs-new
comparisons. No detector code, thresholds, laws, scoring,
packages, or selection structures were modified by this amendment.

