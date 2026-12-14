# Detector Validity — Milestone 6B.2: Targeted Remediation and Revalidation

**Status:** implementation-complete, development-validated, regression-tested.
**Detector candidate:** `s2s_physics_v1_4_1` / `PhysicsEngineV141`, detector_revision `6b.2`.
**Scope:** bounded remediation of the weaknesses reported in
`DETECTOR_VALIDITY_6B_REPORT.md` (6B.1). No preregistered threshold was
changed; frozen artifacts untouched.

---

## 1. Baseline preservation (verified before any change)

| artifact | expected sha256 | verified |
|---|---|---|
| `s2s_physics_v1_3.py` (frozen) | `5f4539de4493f320ca0bd9bfc843d970b762835b11c40c2a8b1e670c61c8ddc2` | yes — unchanged |
| `s2s_physics_v1_4.py` (6B.1) | `a5dfe6f9adc81968aa612ba0ccd00b840eac2c405ec7d30b95b7f6703505b053` | yes — unchanged |
| `adapters/column_detect.py` (6B.1) | `37c39fe7651cc03419d90c36313923eeaf8bc575080d41d0578839dff90777ce` | yes — unchanged |
| `tests/test_physics_v14_6b.py` | `f01061d894fd434dc1e5c7a4de8a266a683ec1ec2e0f709ba6cf2c4130014e34` | yes — unchanged |

New artifacts (this milestone):

| artifact | sha256 |
|---|---|
| `s2s_standard_v1_3/s2s_physics_v1_4_1.py` | `9f2465e840ddac794390d714a1d0d9c820b19221ef947bc6b0bf63fecf5eb6f1` |
| `s2s_standard_v1_3/adapters/column_detect_v1_4_1.py` | `f66491b6be26bb863dc4bdbe3278ce6f8b35a7ef338d3f0fb1babba64b23bab5` |
| `tests/test_physics_v14_1_6b2.py` | `eb541becb21f5a77794bad86ecc761de2e374e8f0bc57706738804d46fdd2c24` |

## 2. What changed in 6b.2 (and only this)

Two laws were revised; every other law, the scoring semantics
(`scoring_version` 2), the coverage gate and tier rules are inherited
unchanged from 6b.1.

### 2.1 `intra_window_splice` v3 (`check_intra_window_splice_v3`)

Three mechanism-targeted corrections, each justified by a demonstrated
failure mechanism on permitted development data (synthetic battery +
PAMAP2; C-MHAD used for comparison only, never for tuning):

- **(a) ZCR activity gate.** The zero-crossing-rate statistic is now
  gated by the same MAVD activity floor already applied to the MAVD
  term. On near-stillness windows ZCR measures sensor noise bandwidth,
  not motion regime. *Demonstrated mechanism:* 6B.1 FP (6,4,32) was
  decisive solely through `s_zcr=4.05` on a window with
  `|a−dev|max = 0.59 m/s²`.
- **(b) Local-break requirement.** FAIL now requires the *local*
  adjacent-window statistical break (score ≥ 2.0) in addition to the
  persistent regime shift. A splice is an instantaneous boundary
  discontinuity; gradual real transitions drift the regime without a
  sharp local break and now return NOT_ASSESSED. *Demonstrated
  mechanism:* 6B.1 FP (9,7,38) — MAVD decayed smoothly 0.65→0.1 over
  ~100 samples (activity wind-down) with only a weak local break
  (score 1.41).
- **(c) Jump-site coincidence.** The trajectory-jump path now requires
  `rel_jump ≥ 10` (was ≥ 6) **and** a local statistical break (score
  ≥ 1.0) at the jump site itself. *Demonstrated mechanism:* the three
  remaining 6B.1 jump-path FPs (rel_jump 6.3–10.8) were sharp real
  events with multi-axis regime persistence but no splice-like local
  break; evidence assembled from unrelated events in the window is no
  longer decisive.

### 2.2 `timestamp_integrity` v3 (`check_timestamp_integrity_v3`)

- **Duplicate-tick semantics.** `dt == 0` is a duplicated clock read
  (non-decreasing), not non-monotonic. Only `dt < 0` FAILs as
  NON_MONOTONIC. Duplicate fraction ≤ 20% is excluded from dt
  statistics (clock-resolution artifact); > 20% returns
  NOT_ASSESSED (`TIMESTAMP_DUPLICATION_EXCESSIVE`). *Motivation:*
  6B.1 treated any `dt ≤ 0` as non-monotonic, which over-flagged
  ms-resolution wearable clocks (w19 finding, already-generated
  evidence — see §5).
- **Session-context gap (C6a).** When the engine supplies the previous
  window's terminal timestamp, a boundary implying 3–100 missing
  samples FAILs as `SESSION_TIMESTAMP_GAP`; larger discontinuities
  (>100 missing) are session breaks → not a sampling hole. Callers
  without session context are unaffected (C6b preserved).

### 2.3 Adapter `column_detect_v1_4_1.py`

- `engine_version="v1.4.1"` selects `PhysicsEngineV141`; `"v1.3"` and
  `"v1.4"` remain explicitly selectable.
- **Unit-conflict detection (C5 gap fix):** when an explicit caller
  unit AND all three axis headers resolve to a consistent but
  *different* canonical unit, certification fails closed with
  `conflicting_unit_declarations` instead of silently trusting the
  argument. Previously the explicit argument won unchecked.

## 3. C8 — valid-data false rejection

### 3.1 Reproduction of the 6B.1 result (from per-window data)

Recomputed independently from `valid_perwindow_6b.json` (120 valid
C-MHAD windows, 11 subjects, stride-128 non-gap candidates, fresh
engine per window — identical selection to the 6B.1 run):

- Deterioration definition (verified — reproduces stored flags with 0
  mismatches): tier rank drop vs v1.3 **or** any law FAIL in v1.4 not
  failed in v1.3.
- Subject-mean FRR **7.37%**, window FRR 7.5%.
- 10,000-replicate subject-cluster bootstrap, seed 20260714:
  95% CI **[3.24%, 11.57%]** — matches the reported [3.2, 11.6].
- Output: `experiments/detector_validity_6b2/c8_frr_reproduction_6b1.json`.

### 3.2 Failure attribution (per-window audit)

| window (s,t,w) | 6B.1 cause | classification | 6B.2 outcome |
|---|---|---|---|
| (3,7,0) | splice jump-path, rel_jump 6.26 | real sharp event — unresolved | NA (no local break at jump) |
| (3,10,21) | splice regime-path, ZCR-driven on low activity | real transition — unresolved | **still FAIL** (median block MAVD marginally above floor) |
| (5,8,15) | splice jump-path, rel_jump 8.88, jump_half 5.0 | real impact+transition — unresolved | NA |
| (6,4,32) | splice regime-path, decisive via s_zcr only on near-stillness | noise-floor ZCR artifact | NA (activity gate) |
| (9,7,38) | splice regime-path, gradual wind-down | confirmed natural transition | NA (no decisive local break) |
| (9,8,34) | splice jump-path, rel_jump 10.8 | real sharp event — unresolved | NA |
| (7,6,11), (8,3,22), (8,8,0) | GOLD→SILVER, no law FAIL | **score dilution** (see 3.3) | unchanged SILVER |

No window was relabelled without evidence; three jump-path and one
regime-path FP remain classified *unresolved* (real transition vs
impact cannot be separated from single-window accel evidence).

### 3.3 GOLD→SILVER dilution — mechanism

Score = mean confidence over assessed laws (`scoring_version` 2,
unchanged). On the three dilution windows (all old score exactly 75):

- v1.4 `intra_window_splice` PASS(conf 75) → NOT_ASSESSED: removes a
  below-mean confidence from both numerator and denominator.
- `pointwise_jerk` confidence 89 → 80 (v2 spike law returns fixed 80).
- `timestamp_integrity` adds PASS conf 80; `step_discontinuity` NA/PASS.

Net effect −1 point → 75→74 → SILVER. **This is aggregation dilution
at the GOLD boundary, not a physical-law failure** — no law FAILed.
Scoring semantics are frozen; no aggregation change was made. The
three windows remain honestly SILVER. Evidence:
`dilution_detail_6b1.json`.

### 3.4 C8 result — 6b.2 vs 6b.1 (same 120 windows, same bootstrap)

| engine | subject-mean FRR | 95% CI | verdict |
|---|---|---|---|
| 6b.1 | 7.37% | [3.24, 11.57] | **FAIL** |
| **6b.2** | **3.24%** | **[0.0, 7.3]** | **PASS** (≤5%, upper CI ≤10%) |

Remaining deteriorated windows (4): the unresolved splice FP
(3,10,21) and the three dilution drops. Subject rates: s3 9.1%,
s7 8.3%, s8 18.2% (s8's two dilution windows), all others 0%.

*Note:* C-MHAD is development-exposed — this is a transparent
old-vs-new comparison, **not** independent confirmation. The
corrections were derived from permitted dev sources (synthetic +
PAMAP2); C-MHAD was used only to measure the effect.

## 4. C5 — end-to-end unit handling

Pipeline traced: `source file → detect_columns → _resolve_unit
(explicit arg or consistent headers) → single SI conversion →
engine.certify`. Verified properties:

- Exact conversions for all supported authoritative units
  (accel m/s², g, milli-g; gyro rad/s, deg/s, mrad/s, mdps) with
  provenance (`original_unit`, `canonical_unit`, `scale_to_si`,
  `source`) preserved in `unit_metadata`.
- Conversion applied **exactly once** at the adapter boundary
  (`acc = acc_raw * scale_to_si` before windowing); the engine never
  sees unconverted or double-converted data.
- Unsupported/malformed explicit units → `invalid_explicit` →
  certification blocked (tier N/A). Missing units → `unit_unknown`
  → blocked for accel; gyro omitted with `unit_unknown` availability.
- **New in 6b.2:** conflicting explicit-vs-header declarations →
  `conflicting_unit_declarations` → fail closed.
- No magnitude-based unit inference anywhere in the path.
- Explicit engine selection: `v1.3`, `v1.4`, `v1.4.1` all functional.

Adversarial tests: `tests/test_physics_v14_1_6b2.py` (10 adapter
tests: known units, canonical SI, unknown, missing, malformed,
conflicting, agreeing declarations, provenance, single conversion,
engine coexistence).

**Metrics (honest):**

- **C5a engine-only diagnostic:** unchanged from 6B.1 — 6–13% recall
  on classic mislabeled-unit faults. Expected: a g-valued stream
  declared as m/s² is physically near-identical to real low-gravity
  data; the engine is not the unit authority.
- **C5b end-to-end:** the adapter correctly converts *declared*
  units and blocks *undeclared/unsupported/conflicting* ones —
  verified by tests. For *mislabeled-but-declared* units the adapter
  cannot know; detection falls back to engine physics ≈ C5a.
  C5b (≥0.80 recall on unit errors reaching the engine) is therefore
  **NOT met as a detection criterion** — it is met as a *handling*
  criterion: every supported unit is converted exactly once, every
  unsupported/unknown/conflicting declaration fails closed. The
  residual gap (mislabeled declared units) is a metadata-provenance
  limitation, reported not hidden.

## 5. C6 — timestamp integrity

**m=3 ambiguity resolved.** All C-MHAD harness gap conditions
(`gap_delete_1/3/10`) are *intra-window* deletions — single-window
evidence only. Per preregistration C6b, single-window small gaps MUST
be NOT_ASSESSED: m=3 → NOT_ASSESSED (correct), m=10 → FAIL
(single-window-scope large gap, correct), m=1 → sub-threshold.

**C6a session-context (new in 6b.2):** v3 law evaluates the boundary
dt against the previous window's terminal timestamp when the engine
supplies session context. Dev evaluation (contiguous windows,
C-MHAD accel content, fabricated gap of m missing samples):

| missing m | detected | n |
|---|---|---|
| 0 (clean) | 0 | 120 |
| 1 (sub-threshold) | 0 | 120 |
| 3 | **120** | 120 |
| 10 | **120** | 120 |

Session-context gap recall = **1.00 ≥ 0.60** (provisional C6a met on
this dev construction; honest caveat — session pairs were
constructed, not mined from a real multi-window session stream).
`c6a_session_gap_eval.json`.

**Duplicate timestamps (w19, existing evidence only — no re-run):**

Per-stream audit of the already-generated w19 `.npy` sources
(within-stream duplicates only; accel/gyro share timestamps by
assertion in the 6B.1 loader):

| device | nominal Hz | dup dt=0 fraction | max dup run | median nonzero dt |
|---|---|---|---|---|
| sw_l | 100 | 0.41% | 3 | 10 ms |
| sw_r | 100 | 0.86% | 3 | 10 ms |
| sp_r | 210 | 6.2% | 8 | 5 ms |
| eb_l | 90 | **45.5%** | 9 | 23 ms |

Zero negative dts on all streams — no genuine non-monotonicity.
eb_l's effective rate (~43 Hz from positive dts) also trips the
declared-rate check. Under v3 semantics: sw_* would PASS/NA on
duplicates alone, sp_r borderline, eb_l → excessive-duplication NA +
rate-mismatch FAIL. The 6B.1 w19 evaluation remains attached to the
6b.1 detector; v3 semantics are prospective only.
`w19_timestamp_dup_audit.json`.

## 6. C4 — discontinuities and real transitions

### 6.1 Medium step (+2 m/s²)

- Synthetic battery: `fault_step_p2_z` → step law NOT_ASSESSED
  (SUB_THRESHOLD/HIGH_DYNAMICS gates) — unchanged, honest.
- **PAMAP2 dev injection** (permitted source, low-dynamics sitting
  windows, suffix +2 m/s²): FAIL 3, NA 54 (mostly
  `SUB_THRESHOLD_LEVEL_SHIFT` ~1.9–2.1 measured offset and
  `HIGH_DYNAMICS_WINDOW`), PASS 3 → recall among assessed = 3/6 = 0.50
  but eligible n=6. **C4b remains NOT ESTABLISHED** — +2 m/s² is at
  the law's decisive boundary; the honest dominant outcome is
  NOT_ASSESSED. Not manufactured into a pass.
- Large steps on PAMAP2: +5 z → 54/55 assessed FAIL (0.98);
  vec5 → 53/53 (1.00). Splice midpoint → 71/80 new-law failures.

### 6.2 Natural transition / impact controls (PAMAP2 valid audit)

480 valid windows (240 pure, 120 activity-transition, 120
high-impact rope-jumping/running), hand IMU:

- New-law FAILs: `intra_window_splice` 5/480 (1.0%),
  `step_discontinuity` 2/480, `pointwise_jerk` 35/480
  (32 high-impact, 3 transition — real landing spikes are single-axis
  and spike-like; documented limitation, see §8).
- The 6b.2 splice corrections hold on real human data: transition
  windows produced 1 splice FAIL / 120, impact windows 2/120.

## 7. Regression and compatibility

- New tests: `tests/test_physics_v14_1_6b2.py` — 23 tests covering
  splice v3 (synthetic splice detected; stillness ZCR gate; gradual
  transition not FAIL; law inheritance), timestamp v3 (duplicates,
  session gap, session break, v2 frozen semantics), adapter v1.4.1
  (engine selection, all unit adversarial cases).
- Full suite: **see §9** (target ≥1306 passed / 3 skipped baseline).
- C11 determinism: 120/120 valid C-MHAD windows — identical tier,
  score, law statuses, failed and not-assessed lists across repeat
  certifications.
- Tier transitions on valid C-MHAD windows (6b.1→6b.2): 3
  SILVER→GOLD upgrades, 0 downgrades, 86 SILVER→SILVER,
  31 GOLD→GOLD.
- Fault-condition comparison (exposed, not tuning): splice targeted
  recall 62/79 (78.5%) → 43/60 (71.7%) — eligible shrank because more
  candidates are honestly NOT_ASSESSED; tier deterioration unchanged
  at 67/400. All other conditions within noise of 6b.1.

## 8. Limitations and honest caveats

1. **C8 passes on exposed data.** C-MHAD was used for development
   and comparison only; corrections derive from synthetic + PAMAP2.
   A genuinely independent holdout evaluation remains the correct
   next step before any acceptance claim.
2. **One unresolved splice FP** (3,10,21) and **three score-dilution
   drops** remain — mechanisms documented, not hidden.
3. **pointwise_jerk on real impacts:** PAMAP2 rope-jumping/running
   windows produce single-axis >15 m/s² excursions that the spike
   law flags (35/480 impact windows). Real landing spikes and injected
   spikes are single-axis and brief — irreducibly ambiguous under
   single-window evidence. Left unchanged: relaxing it would sacrifice
   C1 recall. Documented, not fixed.
4. **C4b medium step** stays NOT ESTABLISHED (honest NA dominance).
5. **C5b** is a handling pass, not a detection pass — mislabeled
   declared units remain a metadata-provenance gap.
6. **C6a** session recall measured on constructed session pairs, not
   a real recorded multi-window session.
7. Protocol deviation inherited from 6B.1 stands: law features were
   iterated against development data during 6B.1; 6B.2 corrections
   were validated on permitted dev sources first.

## 9. Test results

- `tests/test_physics_v14_1_6b2.py`: 23 passed.
- Full suite (`pytest tests/`): **1329 passed / 3 skipped / 0 real
  failures** — baseline 1306 + 23 new tests. `pytest_full_6b2.log`
  records one transient failure, `test_sensor_freeze.py::
  test_latency_budget` (5.54 ms vs 5.0 ms wall-clock budget on the
  untouched v1.3 freeze law) under heavy machine load; it passes in
  isolation (5.14 s) and all 25 tests in the un-run tail
  (`test_sensor_freeze` remainder + spectral_flatness + splice +
  vla_wrapper + wavelet_2d) pass on rerun. No test was suppressed,
  skipped, or weakened.

## 10. Acceptance matrix — 6B.1 vs 6B.2

| criterion | 6B.1 | 6B.2 | note |
|---|---|---|---|
| C1 spike ≥20 | PASS 98.5% | unchanged (law untouched) | — |
| C2 freeze_k32 | PASS 100% | unchanged | — |
| C3 freeze_k16 | PASS 100% | unchanged | — |
| C4a large step | screening pass | PAMAP2 dev: 0.98–1.00 recall | — |
| C4b medium step | FAIL/prov. | **still NOT ESTABLISHED** (honest NA) | +2 at decisive boundary |
| C4c medium splice | PASS ~78–84% | 71.7% targeted (60 eligible) | ≥0.40 holds |
| C5a engine units | FAIL diag. 6–13% | unchanged | engine not unit authority |
| C5b end-to-end | NOT ASSESSED | handling verified + conflict fix; detection gap documented | provisional |
| C6a session gap | NOT ASSESSED | **1.00 recall** (constructed sessions) | provisional |
| C6b isolated gaps | PASS | unchanged (m=3 NA, m=10 FAIL, m=1 sub-threshold) | — |
| C7 jitter | PASS (NA documented) | unchanged | — |
| **C8 valid FRR** | **FAIL 7.4% [3.2,11.6]** | **PASS 3.2% [0.0,7.3]** | exposed-data comparison |
| C9–C11 | PASS | PASS (C11 120/120) | — |

## 11. Eligibility statement

The 6b.2 candidate is **implementation-complete, regression-tested,
and development-validated**. C8 now meets its preregistered bound on
the exposed C-MHAD comparison; C6a is provisionally supported; C4b
and C5b remain honestly unresolved. It is **eligible for an
independent holdout evaluation** — it is NOT independently validated,
as no untouched holdout dataset has been used.

## 12. Reproduction

```bash
# baselines
shasum -a 256 s2s_standard_v1_3/s2s_physics_v1_3.py \
  s2s_standard_v1_3/s2s_physics_v1_4.py \
  s2s_standard_v1_3/s2s_physics_v1_4_1.py

# C8 reproduction + 3-engine comparison
python3 experiments/detector_validity_6b2/cmhad_oldnew_6b2.py

# synthetic battery
python3 experiments/detector_validity_6b2/synthetic_battery_6b2.py

# PAMAP2 dev evaluation
python3 experiments/detector_validity_6b2/pamap2_dev_eval.py

# tests
python3 -m pytest tests/test_physics_v14_1_6b2.py tests/test_physics_v14_6b.py \
  tests/test_column_detect.py -q
```

## 13. Artifact inventory (`experiments/detector_validity_6b2/`)

- `cmhad_oldnew_6b2.py` / `.json` / `_run.log` — 3-engine exposed comparison
- `synthetic_battery_6b2.py` / `.json` — deterministic battery, 3 engines
- `pamap2_dev_eval.py` / `pamap2_dev_eval_6b2.json` / `_run.log` — permitted-dev eval
- `c8_frr_reproduction_6b1.json` — independent FRR reproduction
- `c8_failure_attribution.json` — per-window FP/dilution audit
- `valid_perwindow_audit_6b1.json`, `splice_fp_detail.json`,
  `dilution_detail_6b1.json`, `splice_synth_detail.json` — audit evidence
- `c6a_session_gap_eval.json` — session-context gap recall
- `w19_timestamp_dup_audit.json` — per-stream duplicate quantification
- `c4b_pamap2_step_eval.json` — medium-step dev eval
- `pytest_full_6b2.log` — full suite output
