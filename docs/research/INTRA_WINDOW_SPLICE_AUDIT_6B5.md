# INTRA_WINDOW_SPLICE Audit — Milestone 6B.5

Scope: `check_intra_window_splice_v3` (frozen, `s2s_physics_v1_4_1.py`,
lines ~77–366), its 6B.4 false-positive failure on the consumed
Opportunity holdout (822 FAIL windows), and the v4 remediation in
`s2s_physics_v1_4_3.py` (`check_intra_window_splice_v4`, detector
revision `6b.4`).

## 1. Mathematical definition (v3)

The law operates on the accelerometer columns of `imu_raw` only.
Two fixed-length segments are compared at candidate boundaries `c`:

- Segment length `W = 32` samples, stride `STRIDE = 8` samples.
  **Segmentation is in samples, not seconds** — the physical duration
  of a segment is `32 / fs`, so all statistics are sampling-rate
  dependent.
- `_mavd_seg(xs, a, b)` = mean absolute first difference of the
  segment. For a sinusoid of amplitude A and frequency f this is
  ≈ `A·2πf/fs`-proportional — i.e. MAVD conflates amplitude and
  frequency and scales inversely with fs.
- `_zcr_seg(xs, a, b)` ≈ zero-crossing rate ≈ `2·f/fs` for dominant
  frequency f — also fs-dependent.

Local break score at boundary `c` on axis `ax`:

```
act   = max(mavd_left, mavd_right) > ACT_FLOOR (0.05)
d_mavd = |mavd_r - mavd_l| / (mavd_l + 0.05)   if act else 0
d_zcr  = |zcr_r - zcr_l|                        if act else 0
score  = min(d_mavd / 0.60, 2.5) + min(d_zcr / 0.40, 2.5)
```

Timestamps are **not used** by this law. There is no explicit
sampling-rate normalization: a posture change spanning the same
physical duration produces different W-sample statistics at 20 Hz
(1.6 s segments) vs 200 Hz (0.16 s segments).

## 2. FAIL / WARNING / NOT_ASSESSED / PASS conditions (v3)

1. `n < 2W + 16` → NOT_ASSESSED (`INSUFFICIENT_DATA`).
2. Scan all axes; per axis keep the best boundary score. Axes with
   `score >= 1.0` are "firing". `firing < 2` → NOT_ASSESSED
   (`SINGLE_AXIS_BREAK_ONLY`).
3. Block-level regime persistence: the window is divided into
   non-overlapping 32-sample blocks; `_regime_at` computes a
   self-normalized two-sample shift (median difference of block
   MAVD/ZCR series divided by successive-difference MAD) on each
   side of the boundary block.
   `half_score = min(s_mv/2, 2.5) + min(s_z/1.5, 2.5)`.
   `regime_ok = half_score >= 0.8`.
4. `decisive` requires overwhelming regime separation:
   `(s_mv>=6 and s_z>=1.5) or (s_z>=2.5 and s_mv>=2) or
    (half_score>=4 and s_mv>=3 and s_z>=1)`.
5. **v3 FAIL** = `regime_ok and decisive` — with NO requirement that
   a local discontinuity exist at the boundary and NO trajectory
   check. The regime shift is computed over the *whole window*, so
   a sustained activity change anywhere consistent with the
   boundary block counts.
6. If regime evidence is present but not decisive → NOT_ASSESSED
   (`AMBIGUOUS_SPLICE_CANDIDATE`).
7. Otherwise PASS (`NO_PERSISTENT_REGIME_BREAK`).

There is no WARNING state; FAIL confidence is
`min(90, 40 + min(score,5)*10)`.

## 3. Why legitimate transitions FAIL (Opportunity, 30 Hz, 128-sample ≈ 4.27 s windows)

The Opportunity holdout (consumed for 6b.3, now dev-exposed)
produced 822 windows where v3 `intra_window_splice` = FAIL while
v1.3 did not. Diagnostic re-analysis of the FAIL windows:

- FAIL windows span all four locomotion labels: stand 474,
  sit 270, walk 68, lie 10 — i.e. dominated by **posture-set
  segments** where the body is quasi-still but the sensor
  orientation relative to gravity changes, or slow weight shifts.
- Local score p50 = 2.71, half_score p50 = 5 (saturated),
  rel_jump p50 = 1.97 — the regime-shift statistic saturates on
  real distribution changes while the trajectory (per-sample
  acceleration) stays continuous.
- Break widths varied 8–64 samples and splice-like wide breaks
  (56–64) appear — genuine transitions smear over many samples at
  30 Hz, but the *block-level* regime statistic only needs the two
  halves' distributions to differ, which any sustained posture
  change satisfies.

Mechanism: at 30 Hz a 32-sample segment is ~1.07 s. A sit→stand or
grab-and-place movement inside a 4.2 s certification window creates
a sustained change in the MAVD/ZCR block distributions. v3's regime
gate then sees `s_mv`/`s_z` large (self-normalized by a small
successive-difference MAD on quasi-stationary data → huge ratios),
`decisive` is satisfied, and there is **no check that the two
sides are actually disconnected in time**. A real splice joins two
independent recordings and *must* produce an instantaneous
trajectory discontinuity (position/velocity cannot be continuous
across unrelated phases); a human transition cannot.

## 4. v4 remediation (`check_intra_window_splice_v4`)

Three changes, all confined to the splice law:

1. **ZCR activity gate in local score** — the local break statistic
   zeroes `d_mavd`/`d_zcr` when `max(mavd_l, mavd_r) <= 0.05`
   (already present in v3 for the scan; v4 applies it consistently
   in `_local_score_at`).
2. **Local-break requirement on the main FAIL path** —
   `local_fail_ok = best.score >= 2.0`. Regime shift without a
   decisive *local* statistical break is a gradual transition →
   NOT_ASSESSED.
3. **Trajectory-continuity gate** — `traj_ok = best_rel_jump >= 10`.
   `rel_jump` = per-sample max-axis |Δaccel| at the strongest jump
   candidate normalized by the median jump in a ±24-sample
   neighbourhood. A recording splice joins unrelated phases and
   produces a large instantaneous jump; continuous human motion
   does not. On the consumed Opportunity data, natural-transition
   FPs had `rel_jump` p50 ≈ 1.97 while injected donor splices
   median ≈ 18.

FAIL (main path) = `regime_ok and decisive and local_fail_ok and
traj_ok`.

The v2/v3 jump-aligned path is retained but tightened: it now
additionally requires a local statistical break *at the jump site*
(`jump_local >= 1.0`) — an impact that produces a jump and shifts
block statistics without a splice-like boundary break becomes
NOT_ASSESSED.

Everything else — multi-axis consistency, regime-persistence
machinery, ambiguity→NOT_ASSESSED mapping, evidence-coverage —
is inherited unchanged.

## 5. What v4 deliberately does NOT do

- No threshold was lowered to reduce FRR; the trajectory gate is a
  *new evidence requirement*, and ambiguous cases become
  NOT_ASSESSED rather than PASS.
- No activity labels, dataset identities, or holdout-derived
  constants enter the law. `JUMP_REL_MIN = 10` is justified by the
  physical argument (independent-phase join ⇒ large instantaneous
  Δa) and was checked against dev-exposed data only.
- `pointwise_jerk` (v3) is aliased to the frozen 6b.3 function
  object — byte-for-byte behavioral parity.

## 6. Development evidence (dev-exposed sources only)

- **Opportunity (dev-exposed after 6B.4)**: on 6 files / 761 valid
  windows, natural `intra_window_splice` FAILs dropped
  **268 (v3) → 1 (v4)**; donor-splice injection recall on the same
  subset = **0.51** (192 cases) — above the provisional C4c ≥0.40
  gate.
- **C-MHAD (dev-exposed)**: `cmhad_oldnew_6b5.py` full battery —
  valid-window tiers identical to 6b.3 (86 SILVER / 34 GOLD of 120;
  splice FAILs 1→0); `splice_other_subject` targeted recall
  **43/60 = 0.717**, unchanged from 6b.3.
- Synthetic rate/duration battery: `splice_battery_6b5.py` —
  results in `splice_battery_6b5.json` (dev diagnostic only).

## 7. Residual risks / honest limitations

- `rel_jump` normalization uses a local median; in sustained high-
  dynamics regimes the threshold effectively demands a >10× local
  jump, which very large genuine impacts might rarely produce —
  those cases fall to NOT_ASSESSED via the ambiguity branch, not
  PASS. C9 noisy-rest behavior is unchanged (stillness has no
  regime break).
- A splice coinciding with a genuine high-dynamics interval could
  be masked if the jump site is not the splice site; the
  jump-aligned path requires coincidence of jump AND local break
  AND regime persistence, so this is a recall risk, not an FRR
  risk.
- The law remains sample-based (W=32 samples); absolute time
  coverage varies with fs. The trajectory gate is expressed in
  per-sample units and inherits this dependence; the rate battery
  documents behavior at 20–200 Hz.
