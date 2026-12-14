# DETECTOR_REMEDIATION_6B7_REPORT — Milestone 6B.7

Status: development phase complete; REALDISP independent evaluation
pending archive acquisition (see REALDISP_INDEPENDENT_VALIDATION_6B7_REPORT.md).

## 1. Scope

Two targeted corrections to the failure modes established by the
6B.6 audit (`DETECTOR_FAILURE_AUDIT_6B6.md`), plus documentation of
the step-discontinuity coverage semantics. No redesign of the
physics engine, evidence framework, selection policy
(`3g.2.selection.v3.2.2`) or foundation package (`3G.4.6`).

New candidate: **detector revision `6b.5`**, module
`s2s_physics_v1_4_4.py`, adapter `column_detect_v1_4_4.py`
(engine_version `v1.4.4`). All prior engines remain selectable:
v1.3 / v1.4 / v1.4.1 / v1.4.2 / v1.4.3 / v1.4.4.

## 2. Changes

### 2.1 pointwise_jerk v4 (`check_pointwise_spike_v4`)

Inherits the frozen v3 excursion detector verbatim (rolling median
11, threshold `max(3σ_MAD, 15.0 m/s²)`, 0.05 s time-capped run,
4-sample upper bound, `timestamps_ns` required). Replaces the
two-sample isolation check with a time-based isolation requirement:

- **Flank quiet ±0.10 s**: every sample in the time neighbourhood
  must remain below `ISO_NEIGHBOR_FRAC * thr`. Injected
  single-sample faults are temporally isolated; genuine impacts
  inside vigorous movement sit inside a continuing excursion field.
- **Spacing guard ±0.10 s**: no other excursion run on the same
  axis may overlap the guarded zone — two excursions closer than
  two impulse durations cannot be individually attributed.
- **Density gate**: `NOT_ASSESSED` when excursion coverage >30% of
  samples or >10 runs/s with unassessable runs — the
  excursion/baseline distinction is unmeasurable.

Sub-threshold-density non-isolated excursions keep v3 PASS
semantics: injected faults are never silently excluded from the
locked C1 denominator. NOT_ASSESSED is reserved for genuinely
unmeasurable density.

### 2.2 intra_window_splice v5 (`check_intra_window_splice_v5`)

Same evidence model as v4 (adjacent-window MAVD/ZCR breaks,
activity-gated ZCR, regime persistence, trajectory jump,
local-break/jump-site coincidence). The fixed sample grid
(W=32, BS=32, STRIDE=8 — physically 0.64 s/0.16 s only at ~50 Hz)
is replaced by a **time-based grid anchored to the window's own
timestamps**: 0.64 s local window, 0.64 s regime block, 0.16 s
stride, with the stride additionally capped so the local scan
covers the supported window with ≥16 candidate positions. Missing
timestamps degrade to the legacy-equivalent 50 Hz grid, never to a
rate-blind verdict.

A window reaching the regime stage with fewer than 4 blocks now
returns `NOT_ASSESSED: INSUFFICIENT_RESOLUTION` — the v3/v4
`PASS "too few blocks"` silent negative is eliminated.

### 2.3 step_discontinuity — unchanged

See `STEP_DISCONTINUITY_COVERAGE_DECISION_6B7.md`. Locked behaviour
and acceptance definitions untouched.

## 3. Development evidence (DSADS, development-exposed)

DSADS was reclassified development-exposed in 6B.6; these numbers
are development diagnostics, NOT independent validation. Same
signal contract, windowing (105 samples @ 25 Hz), fault-injection
constructions, seed (`20260716`) and fail-closed `SubjectAggregator`
as the locked 6B.5 eval.

### 3.1 Natural valid-data deterioration vs frozen v1.3

| engine | subject-mean FRR | 95% CI (10k subject bootstrap) |
|--------|------------------|-------------------------------|
| v143 (6b.4, frozen) | 0.1039 | [0.0824, 0.1260] |
| **v144 (6b.5)** | **0.0913** | [0.0693, 0.1156] |

New-law FAIL attribution under v144: `pointwise_jerk` 85 (was 316
under v143), `intra_window_splice` 3 (was 0 — see §3.4).

### 3.2 pointwise_jerk law-level outcomes (10,792 windows)

| status | count |
|--------|-------|
| PASS | 10,690 |
| FAIL | 85 |
| NOT_ASSESSED | 17 |

The 85 residual FAILs are genuinely isolated excursions
(`n_isolated_excursions` ≥ 1, median excursion coverage ~0.10,
~2.4 runs/s) concentrated in the same vigorous activities
(a12 run 37, a18 jump 22, a14 cross-trainer 13, a19 basketball 8).
They satisfy the stricter temporal isolation; whether they are
true impacts or residual FPs is unresolved — they are reported,
not suppressed.

### 3.3 C1 spike recall (locked denominator, n=1460/session-set)

| injection | v143 recall | v144 recall | v144 NOT_ASSESSED |
|-----------|-------------|-------------|-------------------|
| spike50 | 1025/1460 = 0.702 | 928/1460 = **0.636** | 3 |
| spike20 | 1023/1460 = 0.701 | 928/1460 = **0.636** | 2 |

The stricter isolation requirement converts ~97 injections per
kind into non-isolated PASS outcomes (counted as misses under the
locked denominator — honest, not excluded). Recall declined vs
6b.4; the FP/recall trade-off is documented, not hidden. The
excursion-density diagnostics on injected windows: mean coverage
~0.027, max 0.352, mean unassessable runs ~1.3.

### 3.4 C4c splice recall (locked denominator, n=1460)

| injection | v143 | v144 |
|-----------|------|------|
| donor_splice | 0 FAIL / 83 NA / 1377 PASS | **444 FAIL** / 874 NA / 142 PASS |
| regime_splice | 0 FAIL / 41 NA / 1419 PASS | **340 FAIL** / 976 NA / 144 PASS |

v144 donor-splice recall = 444/1460 = **0.304** (v143: 0.000);
regime-splice = 340/1460 = 0.233. The time-based grid made the
assessment live at 25 Hz where the 32-sample grid was structurally
dead. High NOT_ASSESSED rates (60–67%) are honest ambiguity
outcomes (`AMBIGUOUS_SPLICE_CANDIDATE`), not silent negatives.

### 3.5 Natural splice outcomes

3 natural `intra_window_splice` FAILs under v144 (p3/a17,
p3/a18, p8/a19 — the vigorous jumping/rope/basketball activities).
DSADS sessions concatenate 60 independent short recordings
(`s01..s60.txt`); these FAILs coincide with genuine acquisition
boundaries in the concatenated stream — physically defensible
detections of real discontinuities, not algorithmic false
positives. Reported as FAILs under the locked definition.

### 3.6 Synthetic batteries

- `splice_battery_6b7.py` (fs 20–100 Hz × dur 4.2/8.0 s × splice
  positions 30/50/70%): v5 produced 12 FAIL / 43 NA / 5 PASS on
  injected splices vs v4's 11/27/22; **zero FAILs on natural
  cases** (23 PASS / 17 NA). All v5 NA outcomes are documented
  `AMBIGUOUS_SPLICE_CANDIDATE`.
- `jerk_battery_6b7.py` (fs 20–100 Hz): isolated +50/+20 spikes
  detected at every rate by both versions; dense-only signals
  produced zero FAILs; a spike inside a dense burst neighbourhood
  was correctly rejected by v4 at 50 Hz where v3 FAILed.

### 3.7 C11 determinism

200/200 identical re-certifications on v144.

## 4. Frozen-baseline verification

All `SHA256_INVENTORY_6B5.json` and `SHA256_INVENTORY_6B6.json`
entries re-verified OK before development (27 file hashes + 6
document hashes). Frozen v1.3, 6B.1–6B.5 modules, adapters,
reports and outputs untouched.

## 5. What this does and does not establish

- **Demonstrated (development)**: the jerk FP class dropped 316→85
  with only 17 NOT_ASSESSED; splice assessment went from
  structurally dead (0/1460) to 0.304/0.233 recall with honest NA
  accounting; no silent-PASS path remains.
- **Not established**: independent generalization — that is the
  REALDISP evaluation's sole purpose.
- **Known regression**: C1 recall 0.702→0.636 on DSADS dev data.
  This is the honest cost of stricter isolation; it is reported
  against the locked criterion, not waived.
- **Unchanged limitation**: step-discontinuity coverage cap still
  limits every 105-sample window to ≤SILVER (see decision doc).

## 6. Files

- `s2s_standard_v1_3/s2s_physics_v1_4_4.py` (detector_revision `6b.5`)
- `s2s_standard_v1_3/adapters/column_detect_v1_4_4.py` (engine `v1.4.4`)
- `tests/test_physics_v14_4_6b7.py` (23 tests)
- `experiments/detector_validity_6b7/`:
  `dsads_dev_eval_6b7.py`, `dsads_dev_results_6b7.json`,
  `dsads_dev_lawlog_6b7.jsonl`, `splice_battery_6b7.py/.json`,
  `jerk_battery_6b7.py/.json`, `step_coverage_6b7.json`,
  `pytest_full_6b7.log`, `SHA256_INVENTORY_6B7.json`
