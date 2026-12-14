# Milestone 6A.1 — Detector Implementation Approval Package

**Purpose:** final review package for authorizing detector
implementation. Separates OBSERVED EVIDENCE, HISTORICAL REPORTS,
PROPOSED CRITERIA and DECISIONS. Nothing herein modifies detector
code, thresholds, laws, scoring, or frozen package/selection
structures. No blind scoring, no ML training, no git mutations.

Repo: `/Users/timbo/S2S`, branch `feat/cross-embodiment-mmfit-3f2b`,
HEAD `07bf577fade79a94757ec174fa145ac6bb444f3c`.

---

## 1. Proposed numerical acceptance thresholds (unchanged from 6A)

Full review in `DETECTOR_VALIDITY_THRESHOLD_REVIEW_6A1.md`. Summary:

| id | scope | criterion |
|---|---|---|
| C1 | spike ≥20 m/s² | recall ≥0.80, lower 95% CI ≥0.60 |
| C2 | freeze_k32 | recall ≥0.90 |
| C3 | freeze_k16 | recall ≥0.70 |
| C4 | step/splice ≥medium | recall ≥0.60 |
| C5 | unit errors | recall ≥0.50 |
| C6 | timestamp gap m≥3 | recall ≥0.50 (see open item O3) |
| C7 | jitter σ≤3 ms | recall ≥0.30 OR documented limitation; NOT_ASSESSED acceptable |
| C8 | valid controls | FRR ≤0.05 mean, upper 95% CI ≤0.10 |
| C9 | stillness | noisy rest must not reject; exact rest may |
| C10 | NOT_ASSESSED | no silent PASS; per-law rates reported |
| C11 | determinism | 100% identical sham re-certification |

All CIs are 95%, subject/session-level cluster bootstrap (10,000
replicates); windows within a subject are never independent samples.

## 2. Recommended changes vs original proposals (NOT applied)

1. **Sensitivity analysis:** report each recall criterion at FN:FR
   weightings 1:1, 3:1, 5:1 — the 3:1 ratio is a proposal, not a law.
2. **C6 conditioning:** gate the gap-detection criterion on
   session-context availability; single-window evaluation should
   score NOT_ASSESSED, not fail.
3. **C5 caveat:** unit-error recall ≥0.50 may require the
   metadata/adapter layer; single-window physics recall alone may
   not reach it. Approver should decide whether C5 is scored
   end-to-end (adapter+engine) or engine-only.
4. **Underpowered criteria flag:** at n=13 subjects (12 C-MHAD + 1
   MM-Fit), several CIs will be wide; report must state which
   criteria are screening-grade vs confirmatory.

## 3. MM-Fit w19 unit verification result

`MMFIT_W19_UNIT_VERIFICATION_6A1.md`. Authoritative sources: official
site, authors' starter code (`KDMStromback/mm-fit` plotting.py),
paper, local acquisition headers.

- **accel X/Y/Z → m/s²; gyro X/Y/Z → rad/s — ESTABLISHED at
  author-documentary level** for all five devices (uniform plotting
  labels in authors' released code). No formal per-device data
  dictionary exists; residual risk recorded.
- mag → µT, HR → bpm (documented; outside PhysicsEngine contract).
- Missing modalities: no EMG, no raw PPG, no locally acquired
  depth/pose, relative video clock only.
- Prior adapter's `UNKNOWN`/`DOCUMENTED_EXAMPLE_ONLY` labels predate
  checking the authors' code — acc/gyr upgrade to
  author-documented.

## 4. Blind-holdout decision

Exposure re-audit (`DATASET_EXPOSURE_INVENTORY_6A.json` + w19
specifics):

- **Unseen detector outcomes:** YES — PhysicsEngine never executed
  on MM-Fit; no law scores, tiers, or detector outputs exist.
- **Unseen raw data:** NO — raw streams were inspected for
  synchronization/metadata in 3F.2A/3F.2B (shapes, dtypes,
  timestamps, quantization); adapter implemented and tested.
- **Previously inspected metadata:** YES — device inventory,
  sampling profiles, label structure (26 labels/258 reps/9
  activities), clock domains.
- **Dataset-level generalization evidence:** NONE from S2S.
- **Single-subject external validation:** w19 is ONE session;
  `participant_id` is undocumented (adapter records UNKNOWN).
  The dataset has 10 participants / 21 sessions total; only w19 is
  locally acquired.

**Decision:** w19 IS suitable as a **narrowly defined single-subject
detector-level holdout**, subject to:
- units accepted per §3 (author-documented m/s², rad/s);
- claims restricted to "single-subject external validation on w19" —
  NOT dataset-level generalization;
- no threshold tuning, rule selection, performance evaluation, or
  algorithm selection on w19 before the locked evaluation;
- evaluation runs once, after detector freeze, under the identical
  protocol.

If reviewers reject author-documentary units as insufficient,
**no blind detector-validation dataset is currently available** —
this must be reported, not worked around.

## 5. Dataset role separation (final)

| dataset | role | splits |
|---|---|---|
| PAMAP2 | development + fault injection | subject-level LOSO precedent (9 subjects) |
| NinaPro DB5 | development + cross-dataset validation | subject/session-level as documented |
| C-MHAD | exposed old/new detector comparison ONLY | 12 subjects, waist segment, paired protocol |
| MM-Fit w19 | conditional blind holdout (1 subject) | single session; no tuning permitted |

MM-Fit thresholds/rules must not be tuned. No other dataset is
substituted without its own exposure audit.

## 6. Final fault-injection matrix (F1–F10, locked design)

| id | fault | severities | expected outcome | evidence scope |
|---|---|---|---|---|
| F1 | isolated spike | +5/+20/+50 m/s², 1 sample | detection recall per C1 at ≥20 | single window |
| F2 | multi-sample spike | k=2,3 × +20 m/s² | recall (baseline: missed at k=3) | single window |
| F3 | step/bias | +1/+2/+5 m/s² | recall per C4 at ≥medium | session context for small steps |
| F4 | splice | other-subject / other-trial tail | recall per C4 | single window (intra); session for boundary |
| F5 | freeze/repeated | k=8/16/32 | recall per C2/C3 | single window |
| F6 | timestamp gap | m=1/3/10 | recall per C6 at m≥3 | session context required for m≤3 |
| F7 | timestamp jitter | σ=1/3/6 ms | C7 hedged | session context preferred |
| F8 | fs inconsistency | wrong-nominal, non-uniform dt | detection expected | single window |
| F9 | unit mismatch | g↔m/s², deg↔rad, ÷9.81 | recall per C5 | single window physics + metadata layer |
| F10 | unsupported units metadata | unknown unit declaration | NOT_ASSESSED, never PASS | metadata/adapter layer only |

Positive controls (must NOT be rejected): noisy stillness,
periodic motion, smooth transitions, high-plausible acceleration,
legitimate orientation change.

Session/cross-window-only defects: F3 small steps, F6 m≤3, F7 —
single-window runs MUST report NOT_ASSESSED rather than guess.

## 7. Four-arm ML experiment conditions (design locked, not run)

- **A** all training windows incl. injected corruption.
- **B** S2S-filtered (retained set from locked detector/selection).
- **C** random-drop control, stratified by subject×class, matched to
  B's retained count and composition.
- **D** clean oracle (injection ground truth removed).
- Subject-level train/val/test split; injection ONLY in training
  partition AFTER splitting; clean test set corruption-free.
- Equal budgets for B/C/D; A reported as unfiltered reference.
- **Mandatory pilot gate:** train A vs D at matched budget on one
  fold; if macro-F1 difference is statistically indistinguishable
  (subject-bootstrap CI includes 0), STOP and investigate — do not
  run the four-arm experiment.
- Manifest `selection_manifest_v1.csv` supplies arm membership; the
  694 MB views artifact is never re-parsed per run.

## 8. CI recommendation (proposal, no workflow edits)

- **PR CI (fast):** Python 3.9 + 3.11 matrix; compileall; focused
  detector/contract/adapter/security tests; changed-component
  mapping; report-only latency benchmark.
- **Full regression (scheduled/manual):** single Python, offline
  deps (`HF_HUB_OFFLINE=1`), cached model assets, full suite,
  package-integrity parity, dedicated latency assertion vs 5 ms
  budget.
- Rationale: `test_latency_budget` flake is shared-runner noise
  (passes standalone, median ~2.24 ms); keep the budget, move the
  hard assert off PR CI.

## 9. Remaining uncertainties

1. MM-Fit unit evidence is author-documentary, not hardware-verified.
2. w19 participant identity undocumented → single-subject claim only.
3. Several acceptance thresholds are underpowered at n≈13 subjects.
4. C5/C6 may be unreachable engine-only; may need adapter/session
   context — approver decision required.
5. Whether author-documented units satisfy the "authoritative"
   bar is a judgment call reserved for the approver.

## 10. Files and hashes underlying the protocol

| file | SHA-256 (prefix) |
|---|---|
| `s2s_physics_v1_3.py` (detector under test) | `5f4539de4493f3…` |
| `DETECTOR_VALIDITY_PREREGISTRATION_V1.md` | `8db3ffdfcaee…` |
| `FAULT_INJECTION_PROTOCOL_V1.md` | `cc2bcffa8c5c…` |
| `DETECTOR_BASELINE_6A_REPORT.md` | `f65723f9d8d0…` |
| `DATASET_EXPOSURE_INVENTORY_6A.json` | `ce932ac55d26…` |
| `MMFIT_W19_UNIT_VERIFICATION_6A1.md` | (this package — hash at commit) |
| `DETECTOR_VALIDITY_THRESHOLD_REVIEW_6A1.md` | (this package) |
| `results_detector_baseline_6a.json` | `f1f198161495…` |
| `results_latency_benchmark_6a.json` | `c8941c9c958e…` |
| `selection_manifest_v1.csv` | `82407b45f762…` |
| `corpus_views_v3_2_2.json` | `f63dc2b12bde…` |

Full hashes: `MILESTONE_6A_HASHES_AND_LIMITATIONS.md` +
`shasum -a 256 docs/research/*`.

## 11. Approval decisions required

- **D1:** Lock §1 thresholds as proposed, or apply §2 recommended
  changes (sensitivity analysis, C6 conditioning, C5 scope).
- **D2:** Accept MM-Fit w19 author-documented units → conditional
  single-subject blind holdout; else declare no blind dataset.
- **D3:** Confirm C-MHAD restricted to old-vs-new comparison.
- **D4:** Approve CI split proposal (no workflow changes yet).
- **D5:** Authorize detector implementation to begin AFTER D1–D3.

**Detector implementation can begin only after D1–D3 are approved.**
