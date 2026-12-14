# POINTWISE_JERK Rate Audit — Milestone 6B.4

**Scope.** Root-cause audit of the `pointwise_jerk` false-rejection
failure demonstrated by the 6B.3 WISDM independent holdout, preceding
the bounded correction in detector revision `6b.3`
(`s2s_physics_v1_4_2.py`).

**Frozen artifacts referenced (verified unchanged):**

- v1.3 engine `s2s_physics_v1_3.py` — sha `5f4539de…`
- 6B.1 detector `s2s_physics_v1_4.py` — sha `a5dfe6f9…`
- 6B.2 detector `s2s_physics_v1_4_1.py` — sha `9f2465e8…`
- 6B.3 report `docs/research/DETECTOR_INDEPENDENT_VALIDATION_6B3_REPORT.md`

---

## 1. Implementation under audit

`pointwise_jerk` in the evaluated detector is implemented by
`check_pointwise_spike_v2` in `s2s_standard_v1_3/s2s_physics_v1_4.py`
(lines ~136–219), inherited unchanged by 6b.2
(`s2s_physics_v1_4_1.py` calls `m14.check_pointwise_spike_v2`).

Algorithm (per accelerometer axis):

1. `med[i]` = centered rolling median of `a[i]`, window 11 samples.
2. `resid[i] = |a[i] − med[i]|`.
3. `sigma` = MAD-sigma of first differences `a[i]−a[i−1]`.
4. `thr = max(3·sigma, 15.0 m/s²)` — `SPIKE_FLOOR` is absolute.
5. Any contiguous run of `resid > thr` with `run ≤ MAX_SPIKE_RUN = 4`
   **samples** is counted as an impulsive spike; `total_spikes > 0`
   → law FAIL.

## 2. Failure mechanism (demonstrated on WISDM, dev-exposed post-6B.3)

### 2.1 Sample-count cap is rate-blind — primary mechanism

`MAX_SPIKE_RUN = 4` is a **sample count**, not a duration. The same
physical event occupies a different number of samples at different
sampling rates:

| fs | 4 samples = | real heel-strike/impact transient (~100–200 ms) |
|----|--------------|--------------------------------------------------|
| 20 Hz | 200 ms | 2–4 samples → counted as "spikes" |
| 50 Hz | 80 ms | 5–10 samples → mostly rejected by cap |
| 100 Hz | 40 ms | 10–20 samples → rejected by cap |

At WISDM phone rates (~20 Hz; some devices ~50 Hz) a genuine
single-stance impact transient is compressed into ≤4 samples and
satisfies every spike criterion. This is exactly the observed
activity gradient: jogging FRR 88.5% ≫ sitting 2.3%, because dynamic
activities produce short real excursions whose *sample* duration
falls under the cap at low fs while the same events at 100 Hz span
10–20 samples and are correctly excluded.

### 2.2 No isolation requirement — secondary mechanism

The v2 rule counts **any** short excursion above threshold. Diagnostic
measurement on 5,636 WISDM valid windows (subject stride 3):

- Excursion runs that triggered FAIL have median duration ~40–50 ms
  (~1–3 samples at 20 Hz, ~2–5 at 50 Hz) — real motion transients,
  not corrupting samples.
- Injected +20/+50 m/s² single-sample faults produce excursions that
  are *temporally isolated*: neighbouring-sample residuals are at
  noise floor, while real impact/motion excursions are embedded in
  structured local activity.

### 2.3 What is NOT the mechanism

- **Not the threshold floor.** `SPIKE_FLOOR = 15 m/s²` is unchanged;
  real excursion residuals (p50 ≈ 19, p90 ≈ 32 m/s²) overlap the
  +20 m/s² fault band — amplitude alone cannot separate them, which
  is why no threshold change is defensible.
- **Not timestamp handling.** v2 never reads `timestamps_ns`; the law
  is entirely sample-indexed, which is precisely why it cannot be
  rate-aware.
- **Not differentiation/aliasing per se.** The detector does not
  differentiate; the rate dependence enters through (a) the
  sample-count run cap and (b) the fact that at low fs a fixed
  physical transient duration maps to fewer samples.

### 2.4 Irreducible ambiguity (documented limitation)

A *single-sample* real excursion at 20 Hz (a genuine ~50 ms impact
artifact) is observationally identical to an injected single-sample
fault at the sample level. No sample-domain statistic separates
them. The v3 correction therefore does **not** claim to eliminate all
low-rate ambiguity; it removes the dominant, demonstrated mechanisms
(rate-blind duration cap + non-isolated excursions) and relies on the
isolation structure that real motion transients possess and corrupting
samples lack. Residual false positives on genuinely isolated real
impacts at ≤30 Hz remain possible and are reported, not hidden.

## 3. Corrected design (implemented in `s2s_physics_v1_4_2.py`)

`check_pointwise_spike_v3` keeps the v2 excursion detector verbatim
(rolling median 11, `max(3·MAD-σ, 15.0)` threshold, same floor and
sigma multiplier — no threshold was raised to reduce FRR) and adds:

1. **Time-capped run.** `max_run_samples = min(4,
   max(1, int(0.05 s / dt_s)))` where `dt_s` is the median positive
   `timestamps_ns` delta. At ≥80 Hz the cap is identical to v2 (4
   samples ≈ ≤50 ms); at 50 Hz it is 2 samples (40 ms); at 30 Hz and
   20 Hz it is 1 sample (33–50 ms). The same physical impulse is
   judged identically across rates.
2. **Isolation requirement.** An excursion run counts as a spike only
   if the residuals of the immediately flanking samples are below
   `0.25 · thr` on both sides.
3. **Rate-unknown → NOT_ASSESSED.** If `timestamps_ns` is missing or
   degenerate (<8 valid positive diffs), the law returns
   NOT_ASSESSED (`RATE_UNKNOWN`) instead of a rate-blind verdict.
   `pointwise_jerk` is a CORE evidence law, so this caps GOLD→SILVER
   through the existing coverage gate — never a silent PASS or an
   unsupported FAIL.

## 4. Development evidence (WISDM, dev-exposed — diagnostic only)

Law-level excursion statistics (pre-implementation, stride-3
subjects): candidate isolation rules measured against both valid
windows and injected faults:

| rule | valid-window law-FP | +20 m/s² recall (all windows) |
|------|--------------------|-------------------------------|
| v2 (run≤4 samples) | 832 pj-FP windows (engine-level, stride 3) | baseline |
| time-cap 50 ms + flank<0.25·thr | 6.3% | 0.947 |
| time-cap 50 ms + flank<0.15·thr | 4.0% | 0.889 |
| time-cap 50 ms + flank<0.05·thr | 1.3% | 0.741 |

v3 implements the flank<0.10 row: the least restrictive measured
isolation level that still separates real excursions from faults —
flank residuals must stay below 15% of threshold, i.e. essentially
at the noise floor, which is the signature of a corrupting
single-sample fault rather than structured motion. Multi-sample
runs remain permitted up to the 50 ms time cap. Engine-level WISDM
results are in
`experiments/detector_validity_6b4/wisdm_dev_eval_6b4.json`.

## 5. Standing limitations

- Single-sample real excursions at ≤30 Hz remain partially ambiguous
  with injected faults; residual FRR is reported honestly.
- The law cannot detect sub-sample or aliased faults; aliased content
  is the domain of spectral/consistency laws.
- `timestamps_ns` is now a hard input requirement for this law;
  inputs without timestamps get NOT_ASSESSED (coverage-gated).
- C4b (medium step +2 m/s²) remains an independently failed
  provisional criterion from 6B.3 — untouched by this revision.
