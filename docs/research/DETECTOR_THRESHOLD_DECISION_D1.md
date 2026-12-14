# Detector Acceptance-Threshold Decision D1 (Milestone 6A.1 finalization)

**Status: PROPOSAL FOR APPROVAL.** The preregistration
(`DETECTOR_VALIDITY_PREREGISTRATION_V1.md` §6) is NOT modified by
this document. All values below are extracted verbatim from §6;
recommendations are clearly separated from originals.

Detector under test (unchanged): `s2s_physics_v1_3.py` SHA-256
`5f4539de4493f320ca0bd9bfc843d970b762835b11c40c2a8b1e670c61c8ddc2`,
scoring_version 2.

Metric definitions (from preregistration §4, unchanged):

- `primary_new_failure`: ≥1 law PASS→FAIL, eligible when ≥1 original
  PASS law remains assessable.
- `targeted_detection`: ≥1 predeclared target law PASS→FAIL
  (freeze→`sensor_freeze`; spike→`pointwise_jerk`,`jerk_bounds`;
  splice→`intra_window_splice`; others untargeted).
- Detection recall = detected/eligible per fault×severity.
- FRR = fraction of genuine valid windows with tier deterioration
  or ≥1 new law failure vs sham re-certification.
- Inferential unit: SUBJECT (or session). Windows within a subject
  are correlated and never counted as independent.
- CI: 95% subject-level cluster bootstrap, 10,000 replicates.

---

## 1. Original C1–C11 extracted verbatim

| id | metric | exact threshold | fault/valid category | severity | rationale (original) | sample size | CI req. | defensible empirical basis? |
|---|---|---|---|---|---|---|---|---|
| C1 | spike recall (targeted OR primary) | ≥0.80 subject-mean, lower 95% CI ≥0.60 | fault: isolated/multi-sample spike | ≥20 m/s² | unambiguous corruption; baseline targeted 0% | C-MHAD 12 subjects (+MM-Fit w19 = 1) | 95% subject-bootstrap, lower bound ≥0.60 | PARTIAL — 0.80 is a round target; justified by "unambiguous" severity but not derived from cost model |
| C2 | freeze recall | ≥0.90 | fault: repeated/frozen samples | k=32 | already ~100% law-level; must not regress | same | 95% CI | YES — anchored to demonstrated baseline capability |
| C3 | freeze recall | ≥0.70 | fault: repeated/frozen samples | k=16 | baseline ~44%; "recoverable" per Part B | same | 95% CI | WEAK — see §2 |
| C4 | step/splice recall (targeted OR primary) | ≥0.60 | fault: step/bias, splice | ≥medium | baseline ~0–19% | same | 95% CI | WEAK — see §2 |
| C5 | unit-error recall | ≥0.50 | fault: g↔m/s², deg↔rad, ÷9.81 | binary | baseline 6–17%; hard but consequential | same | 95% CI | WEAK — see §2 |
| C6 | timestamp-gap recall | ≥0.50 | fault: deleted samples | m≥3 | baseline ≤2%; needs session-context law or honest NOT_ASSESSED | same | 95% CI | WEAK — see §2 |
| C7 | jitter recall | NOT_ASSESSED acceptable; if assessed recall ≥0.30 OR documented limitation | fault: timestamp jitter | σ≤3 ms | physically near-impossible single-window | same | 95% CI | YES — correctly hedged; honest about structural limitation |
| C8 | false-rejection rate on valid controls | ≤0.05 subject-mean, upper 95% CI ≤0.10 | valid: stillness-noisy, periodic, transitions, high-accel, orientation | all | false rejection shrinks training data | same | 95% CI, upper bound ≤0.10 | PARTIAL — reasonable but 0.10 upper bound may be underpowered at n≈13 |
| C9 | stillness handling | bit-exact rest MAY reject; noisy rest MUST NOT reject | valid: stillness | exact vs noisy | real sensors always noisy | same | folded into C8 | YES — physically principled |
| C10 | NOT_ASSESSED honesty | no silent PASS on unsupported evidence; per-law NOT_ASSESSED rate reported | all | all | prevents fake coverage | all windows | n/a (structural) | YES — integrity criterion, not statistical |
| C11 | determinism | 100% identical sham re-certification (tier + law statuses) | all | all | reproducibility floor | sampled windows | n/a (structural) | YES — integrity criterion |

## 2. Detailed review of C3–C6

### C3 — freeze_k16 recall ≥0.70 (ORIGINAL)

- **Why insufficient:** baseline ~44% (2323/5299 primary,
  2214 targeted under pre-v2; v2 subset 43.8%/42%). The 0.70 target
  is a round-number "meaningful improvement" with no derivation.
  Whether k=16 freeze is even reliably distinguishable from valid
  micro-pauses is unestablished.
- **Recommendation:** revise to **≥0.60 subject-mean, lower 95% CI
  ≥0.40**, marked PROVISIONAL pending a severity-response curve
  (k=8/12/16/24/32) on C-MHAD. Rationale: demands clear improvement
  over 44% baseline without asserting an untested ceiling.
- **Evidence needed:** full-pair C-MHAD k-sweep under the corrected
  detector; stillness-confusion analysis (does the detector trade
  freeze detection against rest false-rejections?).
- **Consequences:** false acceptance (setting too low) lets
  16-sample freezes — ~160 ms at 100 Hz — into training data;
  false rejection (setting too high) may force the detector to
  reject legitimate brief stillness, inflating FRR (C8 conflict).

### C4 — step/splice recall ≥0.60 (ORIGINAL)

- **Why insufficient:** baseline ~0–19% and Part B showed faults can
  be *rewarded* (OU step moved windows SILVER→GOLD). 0.60 has no
  derivation; "≥medium severity" is undefined numerically.
- **Recommendation:** split into two sub-criteria:
  - **C4a step/bias, large magnitude (≥+5 m/s²):** recall ≥0.70 —
    large steps are unambiguous; baseline detects some via
    non-targeted laws.
  - **C4b step/splice, medium (defined as +2 to +5 m/s² or
    cross-subject splice):** recall ≥0.40 PROVISIONAL — acknowledge
    this may be at the edge of single-window detectability.
- **Evidence needed:** severity-response data; definition of
  "medium" locked in the fault spec (currently qualitative).
- **Consequences:** false acceptance → rewarded faults persist
  (worst outcome: detector certifies corrupted data GOLD); false
  rejection → over-aggressive boundary laws hit legitimate
  movement transitions (C8 conflict).

### C5 — unit-error recall ≥0.50 (ORIGINAL)

- **Why insufficient:** baseline 6–17% primary, 0% targeted. Unit
  errors may be fundamentally weak single-window signals — a
  gyro-in-deg/s stream can look like fast legitimate rotation.
  0.50 may be unreachable engine-only; it may require the
  metadata/adapter layer (declared-unit cross-check).
- **Recommendation:** redefine scope explicitly —
  **C5a engine physics recall ≥0.30 PROVISIONAL** (realistic
  improvement over 6–17%); **C5b end-to-end recall (adapter
  unit-validation + engine) ≥0.80** — the adapter layer is where
  unit errors are actually catchable. Score both separately; do
  not blend.
- **Evidence needed:** per-fault-type breakdown of which unit
  errors are physics-visible vs metadata-only; adapter unit-check
  coverage audit.
- **Consequences:** false acceptance → systematically wrong-unit
  streams certified (silent physics corruption — high cost);
  false rejection → legitimate high-rate gyro data rejected
  (moderate cost).

### C6 — timestamp-gap recall ≥0.50 (ORIGINAL)

- **Why insufficient:** baseline ≤2%; single-window laws have NO
  timestamp-integrity coverage (`inter_window_continuity` needs
  prior-window state and is NOT_ASSESSED in single-window runs).
  The criterion presumes a session-context capability that does not
  yet exist.
- **Recommendation:** **condition on evidence scope:**
  - **C6a session-context evaluation (multi-window):** recall
    ≥0.60 for m≥3 — the honest target where the fault is actually
    decidable.
  - **C6b single-window evaluation:** criterion is NOT_ASSESSED
    reporting only — a single window CANNOT detect a 3-sample gap;
    scoring it would be inventing certainty.
- **Evidence needed:** a session-level evaluation track in the
  protocol (currently single-window); confirmation that
  `inter_window_continuity` or a successor law covers gaps.
- **Consequences:** false acceptance → timing corruption silently
  passes; false rejection → legitimate variable-rate sensors
  penalized (many real devices have jitter/gaps).

## 3. Error-cost sensitivity — FN:FR weighting

The original framework weights missed corruption ≈3× false
rejection. Evaluated at three weightings for the **training-data
curation** use case (the central hypothesis):

| weighting | implied priority | effect on criteria |
|---|---|---|
| 1:1 | symmetric | recall targets could drop ~10–15% relative; FRR bound could tighten to ≤0.03 |
| 3:1 (original) | corruption 3× costlier | current C1–C6 values; balanced for curation |
| 5:1 | corruption heavily penalized | recall targets could rise; FRR bound relaxes to ~0.08 |

**Severity dependence:** catastrophic faults (freeze_k32, large
spikes, gross unit errors) justify ≥3:1 — one corrupted window can
silently poison many training steps. Borderline faults (jitter,
small gaps, k=16 freezes) have low corruption cost → effective
weighting near 1:1, so aggressive recall targets there trade
against C8 unfairly.

**Use-case dependence:** safety-adjacent gating (robot command
checks) would justify 5:1+; training-data curation justifies 3:1;
exploratory analysis justifies 1:1.

**Recommended decision for curation:** retain **3:1 as headline**,
but (a) apply per-fault severity adjustment — high-severity faults
(C1 sev≥20, C2 k=32, C5 gross unit errors) weighted 5:1, borderline
faults (C3 k=16, C4b, C6 small gaps, C7) weighted 1:1–2:1; and
(b) report criterion sensitivity at all three weightings so the
choice is visible, not hidden. **No weighted aggregate replaces
per-fault recall + valid-data FRR requirements.**

## 4. Statistical validity per criterion

| id | unit of inference | independent n | within-subject aggregation | CI method | powered? |
|---|---|---|---|---|---|
| C1–C7 (recall) | subject (C-MHAD) / session (MM-Fit w19 = 1) | 12 + 1 = 13 | equal-weight subject mean of per-subject recall | 95% cluster bootstrap, 10k reps | PARTIAL — CIs ±0.15–0.25; criteria with lower-CI bounds (C1 ≥0.60) may be underpowered |
| C8 (FRR) | subject | 13 | equal-weight subject mean | 95% cluster bootstrap, upper bound ≤0.10 | RISK — if true FRR ~3%, upper CI at n=13 may exceed 0.10 |
| C9 | subject | 13 | per-subject stillness outcomes | descriptive + C8 | adequate for direction, not precise rate |
| C10, C11 | window (structural) | all evaluated windows | n/a — deterministic checks | n/a | YES — not statistical |

Windows per subject: thousands, but correlated — treated as ONE
subject-level observation each. The pilot CANNOT establish precise
thresholds at n=13; it establishes screening-grade evidence. The
preregistration already mandates reporting underpowered criteria
rather than overclaiming.

## 5. Recommended final acceptance criteria (for approval)

| id | FINAL RECOMMENDED value | status |
|---|---|---|
| C1 | spike recall ≥0.80, lower 95% CI ≥0.60 (sev ≥20 m/s²) | KEEP original |
| C2 | freeze_k32 recall ≥0.90 | KEEP original |
| C3 | freeze_k16 recall ≥0.60, lower 95% CI ≥0.40 | **REVISED** (was ≥0.70) — provisional pending k-sweep |
| C4a | step ≥+5 m/s² recall ≥0.70 | **NEW sub-criterion** |
| C4b | step/splice medium recall ≥0.40 | **REVISED** (was C4 ≥0.60) — provisional |
| C5a | engine unit-error recall ≥0.30 | **REVISED scope** (was ≥0.50 engine-only) |
| C5b | end-to-end (adapter+engine) unit-error recall ≥0.80 | **NEW** |
| C6a | session-context gap m≥3 recall ≥0.60 | **REVISED scope** (was ≥0.50 unconditional) |
| C6b | single-window gap → NOT_ASSESSED reporting only | **NEW** (replaces unconditional C6) |
| C7 | jitter: NOT_ASSESSED acceptable; if assessed recall ≥0.30 or documented limitation | KEEP original |
| C8 | valid FRR ≤0.05 mean, upper 95% CI ≤0.10 | KEEP original (flag power risk) |
| C9 | noisy rest must not reject; exact rest may | KEEP original |
| C10 | no silent PASS; per-law NOT_ASSESSED rates reported | KEEP original |
| C11 | 100% deterministic sham re-certification | KEEP original |

## 6. Remaining uncertainties

1. C3/C4b/C5a/C6a revised values are PROVISIONAL — they encode
   "meaningful improvement over baseline" without a derived optimum;
   a severity-response sweep on C-MHAD should precede final lock if
   the approver wants tighter values.
2. n=13 subjects cannot power tight CIs; blind MM-Fit adds only 1.
3. C5b depends on adapter unit-validation existing — must be
   confirmed before scoring end-to-end.
4. C6a requires a session-context evaluation track not yet built.
5. Author-documented MM-Fit units remain a judgment call (D2).

**Nothing in this document modifies the preregistration.** Final
values require explicit user approval; only then should
`DETECTOR_VALIDITY_PREREGISTRATION_V1.md` §6 be amended.
