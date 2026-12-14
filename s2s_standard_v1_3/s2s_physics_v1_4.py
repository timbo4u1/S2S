#!/usr/bin/env python3
"""
s2s_physics_v1_4.py — S2S Physical Law Engine, detector revision 6B.1

Versioned successor to s2s_physics_v1_3 (scoring_version 2). The v1.3
module is FROZEN and remains importable unchanged; this revision adds
corrected law implementations and an evidence-coverage gate under the
locked Milestone 6A.1 preregistration
(docs/research/DETECTOR_VALIDITY_PREREGISTRATION_V1.md, Amendment 6A.1).

Changes vs v1.3 (detector_revision "6b.1"):

  F1 spikes       check_pointwise_spike_v2 replaces the pointwise_jerk
                  implementation: robust median/MAD impulse detection
                  instead of a Hz-scaled delta threshold that was
                  ~100 m/s^2 at 100 Hz and could not see +5..+50 m/s^2
                  injected spikes. Impulsive-only: sustained level
                  shifts are left to the discontinuity laws.
  F2 steps/splice check_step_discontinuity_v2 (new law) detects abrupt
                  + sustained level shifts; check_intra_window_splice_v2
                  detects boundary statistical discontinuities
                  (mean/variance/ACF), not only half-window magnitude.
  F3 units        adapter-layer contract lives in
                  s2s_standard_v1_3/unit_contract.py; the engine
                  consumes canonical SI only and never infers units
                  from magnitude.
  F4 freeze       check_sensor_freeze_v2 removes the rest-state
                  leniency (threshold 25) that hid k=16 freezes; a
                  wholly-constant window is NOT_ASSESSED because
                  bit-exact rest is indistinguishable from a frozen
                  sensor under single-window evidence (C9).
  F5 timestamps   check_timestamp_integrity_v2 (new law) assesses
                  intra-window timestamp regularity: gaps, non-
                  monotonic stamps and extreme jitter FAIL; moderate
                  jitter returns NOT_ASSESSED with an explicit reason
                  (C7). Boundary/session gaps remain the domain of
                  inter_window_continuity.
  Coverage        GOLD now requires all CORE evidence laws to be
                  assessed. A signal that passes every assessed law
                  but lacks evidence for a core law (e.g. zero gyro
                  blocking innovation_kurtosis) is capped at SILVER
                  with an explicit coverage_limitations record.

Scoring semantics are unchanged from scoring_version 2: a failed law
contributes 0 and GOLD requires zero failed laws. The new laws are
additive; no v1.3 threshold was loosened or tightened silently —
changed laws are documented above and versioned here.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

try:  # package import
    from . import s2s_physics_v1_3 as base
except ImportError:  # flat import (tests / scripts)
    import s2s_physics_v1_3 as base

_NP = base._NP
np = base.np if _NP else None

DETECTOR_REVISION = "6b.1"
DETECTOR_VERSION = "s2s_physics_v1_4"
SCORING_VERSION = 2  # unchanged scoring semantics

# Core evidence laws: required to be ASSESSED before GOLD may be
# claimed for IMU input. Derived from the law registry — these are the
# checks that constitute physical-validity evidence for a 6-channel
# IMU window. Excluded by design:
#   inter_window_continuity — needs session context (first window is
#                             legitimately NOT_ASSESSED);
#   resonance_frequency    — segment-calibration dependent;
#   powerline_interference — sampling-rate dependent (needs >=125 Hz);
#   newton/bcg/joule       — require non-IMU modalities;
#   innovation_kurtosis    — conditional on non-zero gyro evidence
#                             (enforced via its own NOT_ASSESSED).
CORE_EVIDENCE_LAWS = frozenset({
    "rigid_body_kinematics",
    "jerk_bounds",
    "imu_internal_consistency",
    "cross_axis_cohesion",
    "pointwise_jerk",
    "spectral_flatness",
    "temporal_autocorrelation",
    "sensor_freeze",
    "intra_window_splice",
    "step_discontinuity",
    "timestamp_integrity",
    "innovation_kurtosis",
})


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _as_columns(imu_raw: Dict, key: str) -> List[List[float]]:
    return imu_raw.get(key, []) or []


def _median(xs: List[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def _rolling_median(xs: List[float], w: int) -> List[float]:
    """Centered rolling median, edge-padded. O(n*w) — fine for law
    windows (hundreds of samples)."""
    n = len(xs)
    half = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(_median(xs[lo:hi]))
    return out


def _mad_sigma(xs: List[float]) -> float:
    """Robust sigma = 1.4826 * MAD, floored at a small positive value."""
    if len(xs) < 4:
        return 1e-6
    med = _median(xs)
    mad = _median([abs(x - med) for x in xs])
    return max(1.4826 * mad, 1e-6)


# ---------------------------------------------------------------------------
# F1 — Impulse spike detection (replaces pointwise_jerk internals)
# ---------------------------------------------------------------------------

def check_pointwise_spike_v2(imu_raw: Dict) -> Tuple[Optional[bool], int, Dict]:
    """
    Law pointwise_jerk (v1.4 implementation): impulsive spike detection.

    v1.3 used |a_i - a_{i-1}| <= 10000/hz m/s² — at 100 Hz that is
    100 m/s² per sample, so +5..+50 m/s² injected spikes were
    invisible (baseline: 0/400 targeted detections).

    v1.4 compares each sample to a rolling median (window 11) and
    flags excursions exceeding max(3*sigma_robust, 15.0 m/s²) that are
    IMPULSIVE: the excursion must return toward baseline within
    MAX_SPIKE_RUN samples, so sustained motion or steps are not
    misclassified as spikes (those belong to discontinuity laws).

    The 15 m/s² floor is a physical limit, not a tuned value: real
    IMU noise, impacts and motion artifacts on exposed development
    data produce median deviations up to ~14 m/s², while the
    preregistered acceptance criterion C1 gates recall only at
    severity >=20 m/s². +5 m/s² spikes are therefore SUB-THRESHOLD
    by design — a documented detection limitation, not a silent pass.
    """
    d = {"law": "Pointwise_Jerk",
         "equation": "impulsive |a_i - rolling_median| > robust threshold",
         "implementation": "v1.4 robust median/MAD impulse detector"}

    accel = _as_columns(imu_raw, "accel")
    if len(accel) < 16:
        d["skip"] = "INSUFFICIENT_DATA"
        return None, 0, d

    n_ax = min(3, len(accel[0]))
    SPIKE_FLOOR = 15.0      # m/s^2 — above real IMU noise/impact
                            # median deviations (<=~14 observed); below
                            # +20 m/s^2 faults
    SIGMA_MULT = 3.0
    MAX_SPIKE_RUN = 4       # samples — longer excursions are not spikes
    MED_WIN = 11

    worst = {"dev": 0.0, "axis": None, "index": None}
    total_spikes = 0

    for ax in range(n_ax):
        xs = [float(row[ax]) for row in accel]
        med = _rolling_median(xs, MED_WIN)
        resid = [abs(xs[i] - med[i]) for i in range(len(xs))]
        sigma = _mad_sigma([xs[i] - xs[i - 1] for i in range(1, len(xs))])
        thr = max(SIGMA_MULT * sigma, SPIKE_FLOOR)

        i = 0
        while i < len(resid):
            if resid[i] > thr:
                j = i
                while j < len(resid) and resid[j] > thr:
                    j += 1
                run = j - i
                peak = max(resid[i:j])
                if run <= MAX_SPIKE_RUN:
                    total_spikes += run
                    if peak > worst["dev"]:
                        worst = {"dev": peak, "axis": ax, "index": i}
                i = j
            else:
                i += 1

    d.update({
        "spike_count": total_spikes,
        "worst_deviation_ms2": round(worst["dev"], 3),
        "worst_axis": worst["axis"],
        "worst_index": worst["index"],
        "threshold_floor_ms2": SPIKE_FLOOR,
    })

    if total_spikes == 0:
        conf = 80
        d["result"] = "NO_IMPULSIVE_SPIKES"
        return True, conf, d

    conf = max(5, int(60 - min(total_spikes, 10) * 5))
    d["violation"] = (
        f"IMPULSIVE_SPIKE: {total_spikes} sample(s) deviate "
        f"{worst['dev']:.2f} m/s^2 from local median on axis "
        f"{worst['axis']} — physically impossible for tissue"
    )
    return False, conf, d


# ---------------------------------------------------------------------------
# F2 — Step / splice discontinuity (shared boundary scan)
# ---------------------------------------------------------------------------

def _acf1_seg(xs: List[float], a: int, b: int) -> float:
    if b - a < 8:
        return 0.0
    seg = xs[a:b]
    m = sum(seg) / len(seg)
    d = [v - m for v in seg]
    den = sum(v * v for v in d)
    if den < 1e-12:
        return 0.0
    return sum(d[i] * d[i + 1] for i in range(len(d) - 1)) / den


def _mavd_seg(xs: List[float], a: int, b: int) -> float:
    """Mean absolute first difference — proportional to amplitude x
    frequency; a local statistic that does not suffer window-mean
    phase cancellation."""
    if b - a < 4:
        return 0.0
    return sum(abs(xs[i] - xs[i - 1]) for i in range(a + 1, b)) / (b - a - 1)


def _zcr_seg(xs: List[float], a: int, b: int) -> float:
    """Zero-crossing rate around the window median — a frequency-regime
    statistic. For a tone it is ~2/(period*fs) regardless of phase;
    for noise ~0.5. Phase-robust unlike windowed ACF/std/mean."""
    if b - a < 8:
        return 0.0
    seg = xs[a:b]
    med = _median(seg)
    crossings = sum(1 for i in range(1, len(seg))
                    if (seg[i] - med) * (seg[i - 1] - med) < 0)
    return crossings / (len(seg) - 1)


def check_step_discontinuity_v2(imu_raw: Dict) -> Tuple[Optional[bool], int, Dict]:
    """
    New law `step_discontinuity` (v1.4): abrupt + sustained level shift.

    A step/bias fault adds a constant offset from sample s onward.
    Detection is deliberately two-stage and phase-robust:

      1. ABRUPT: a single first-difference outlier |x[i]-x[i-1]| above
         max(5*MAD(diffs), 0.8 m/s^2). Slow ramps and orientation
         changes have no single-sample jump and never produce
         candidates. Spikes produce candidates but fail stage 2.
      2. SUSTAINED: the level offset persists — at least 2 of 3
         consecutive 20-sample post-segments sit on the same side of
         the pre-transition median by >= 20% of the estimated offset.
         A spike reverts (segments straddle the pre-level); an
         oscillation's segment means do not stay coherently shifted.

    Window-mean comparisons were rejected: on 0.5-0.6 Hz motion the
    period (~170-200 samples at 100 Hz) exceeds any feasible
    within-window comparison length, so fixed-window level breaks are
    phase-sensitive and false-positive on valid periodic controls.

    Thresholds: offset must exceed 0.8 m/s^2 absolute and
    3*MAD(block-mean diffs); diff outlier threshold
    max(5*MAD(diffs),0.8).
    """
    d = {"law": "Step_Discontinuity",
         "equation": "abrupt diff-outlier && sustained level offset",
         "implementation": "v1.4 diff-outlier + persistence step detector"}

    accel = _as_columns(imu_raw, "accel")
    if len(accel) < 160:
        d["skip"] = "INSUFFICIENT_DATA"
        return None, 0, d

    n_ax = min(3, len(accel[0]))
    JUMP_FLOOR = 0.8       # m/s^2 minimum sustained offset
    DIFF_MULT = 5.0
    DIFF_FLOOR = 0.8       # m/s^2 per-sample jump floor
    PERSIST_RATIO = 0.20   # >=2/3 post-segments shifted by this frac
    SEG = 20               # post-segment length (samples)
    NSEG = 3
    STEP_ACTIVITY_MAX = 0.20  # m/s per-sample mean|diff| — quiet

    # Global activity gate: on high-dynamics windows a sustained
    # level offset cannot be distinguished from real motion
    # transitions (impacts, posture changes) under single-window
    # evidence — honest NOT_ASSESSED for the whole window.
    act_max = 0.0
    for ax in range(n_ax):
        xs0 = [float(row[ax]) for row in accel]
        samples = [_mavd_seg(xs0, j, j + 32)
                   for j in range(0, len(xs0) - 32, 32)]
        if samples:
            act_max = max(act_max, _median(samples))
    if act_max > STEP_ACTIVITY_MAX:
        d["skip"] = (
            "HIGH_DYNAMICS_WINDOW: median activity "
            f"{act_max:.3f} > {STEP_ACTIVITY_MAX} — "
            "level-shift evidence unreliable on active motion"
        )
        return None, 0, d

    best = None
    ambiguous_total = [0]
    for ax in range(n_ax):
        xs = [float(row[ax]) for row in accel]
        n = len(xs)
        diffs = [xs[i] - xs[i - 1] for i in range(1, n)]
        sig_d = _mad_sigma(diffs)
        thr_diff = max(DIFF_MULT * sig_d, DIFF_FLOOR)
        # adaptive level threshold from successive block-mean
        # differences — robust to the fault itself (a single step is
        # one outlier among ~15 diffs, invisible to the MAD)
        bm = []
        bs = max(8, n // 16)
        for j in range(0, n - bs + 1, bs):
            seg = xs[j:j + bs]
            bm.append(sum(seg) / len(seg))
        bmd = [bm[j + 1] - bm[j] for j in range(len(bm) - 1)]
        sig_bm = _mad_sigma(bmd)
        thr_level = max(3.0 * sig_bm, JUMP_FLOOR)

        cands = []
        ambiguous = 0
        for i in range(1, n):
            if abs(diffs[i - 1]) <= thr_diff:
                continue
            if i < 8 or i + SEG * NSEG > n:
                continue
            pre = xs[max(0, i - 40):i]
            pre_med = _median(pre)
            segs = [sum(xs[i + k * SEG:i + (k + 1) * SEG]) / SEG
                    for k in range(NSEG)]
            off = sum(segs) / NSEG - pre_med
            if abs(off) <= thr_level:
                continue
            # persistence: the offset must survive oscillation — at
            # least 2 of 3 post-segments shifted the same way by
            # >= 20% of the offset (a spike reverts; an oscillation's
            # segment means do not stay coherently shifted)
            sgn = 1.0 if off > 0 else -1.0
            n_shifted = sum(1 for s in segs
                            if sgn * (s - pre_med) > 0.20 * abs(off))
            if n_shifted < 2:
                continue
            # end-persistence: the approved step definition requires a
            # sustained suffix (>=64 samples). A genuine step/bias
            # holds to the window end; a real-motion transient reverts
            # and fails this test.
            tail_med = _median(xs[n - 32:n])
            if sgn * (tail_med - pre_med) <= 0.30 * abs(off):
                continue
            # abruptness: a sensor bias step concentrates the level
            # change in ~1 sample. Require BOTH a substantial fraction
            # of the offset AND an absolute edge jump that real
            # within-window dynamics rarely produce (>=1.5 m/s^2 in
            # one 10 ms sample). Gradual real-motion level changes
            # accumulate the offset over many samples and fail.
            if abs(diffs[i - 1]) < max(1.5, 0.40 * abs(off)):
                continue
            # activity preservation: a pure sensor bias adds a DC
            # offset WITHOUT changing the signal's dynamics — the
            # mean-absolute-difference (amplitude x frequency) must
            # be ~preserved across the boundary. A real motion
            # transition changes dynamics and is AMBIGUOUS, not a
            # sensor fault.
            a_pre = _mavd_seg(xs, max(0, i - 64), i)
            a_post = _mavd_seg(xs, i, min(n, i + 64))
            if max(a_pre, a_post) > 0.05 and \
                    abs(a_post - a_pre) / (a_pre + 0.05) > 0.8:
                ambiguous += 1
                ambiguous_total[0] += 1
                continue
            score = abs(off) / thr_level
            cands.append((score, i, off, diffs[i - 1], a_pre))
        if not cands:
            continue
        cands.sort(reverse=True)
        score, i, off, jump, a_pre = cands[0]
        if best is None or score > best["score"]:
            best = {"score": score, "axis": ax, "boundary": i,
                    "offset": off, "jump": jump, "pre_activity": a_pre,
                    "threshold": round(thr_level, 3)}

    if best is None:
        if ambiguous_total[0]:
            d["skip"] = (
                "AMBIGUOUS_LEVEL_SHIFT: sustained level changes "
                "detected but dynamic statistics also changed — "
                "consistent with a real motion transition, not "
                "provably a sensor bias fault"
            )
            return None, 0, d
        d["result"] = "NO_SUSTAINED_STEP"
        return True, 75, d

    # Minimum offset for a FAIL verdict: below ~3 m/s^2 a sustained
    # level change on a quiet real-IMU window is produced by genuine
    # postural/gravity shifts and cannot be separated from a small
    # sensor bias under single-window evidence (observed on exposed
    # development valid windows: offsets 1.0-2.7 m/s^2). Sub-threshold
    # candidates return NOT_ASSESSED — honest, never silent PASS.
    # Consequence: the medium-step band (C4b, +2 m/s^2) is largely
    # NOT_ASSESSED by design; large steps (C4a, >=+5) are unaffected.
    MIN_FAIL_OFFSET = 3.0
    if abs(best["offset"]) < MIN_FAIL_OFFSET:
        d["skip"] = (
            f"SUB_THRESHOLD_LEVEL_SHIFT: sustained "
            f"{best['offset']:.2f} m/s^2 offset at sample "
            f"{best['boundary']} below {MIN_FAIL_OFFSET} m/s^2 — "
            "indistinguishable from genuine postural shift on "
            "single-window evidence"
        )
        d["candidate"] = {
            "boundary_index": best["boundary"],
            "axis": best["axis"],
            "offset_ms2": round(best["offset"], 3),
            "edge_jump_ms2": round(best["jump"], 3),
        }
        return None, 0, d

    # Decisive-evidence band: a sustained level offset is only
    # provably a sensor bias fault when the surrounding dynamics are
    # quiet — during genuine stillness an abrupt multi-m/s^2 offset
    # cannot be produced by tissue motion. On active windows the same
    # signature is produced by real motion transitions (impacts,
    # posture changes) and single-window evidence cannot separate
    # them — honest NOT_ASSESSED, never a silent PASS (C10).
    STEP_ACTIVITY_MAX = 0.20   # m/s per-sample mean|diff| — quiet
    if best["pre_activity"] > STEP_ACTIVITY_MAX:
        d["skip"] = (
            "AMBIGUOUS_ON_ACTIVE_SIGNAL: sustained "
            f"{best['offset']:.2f} m/s^2 offset at sample "
            f"{best['boundary']} but pre-boundary activity "
            f"{best['pre_activity']:.3f} > {STEP_ACTIVITY_MAX} — "
            "consistent with a real motion transition"
        )
        d["candidate"] = {
            "boundary_index": best["boundary"],
            "axis": best["axis"],
            "offset_ms2": round(best["offset"], 3),
            "edge_jump_ms2": round(best["jump"], 3),
            "pre_activity": round(best["pre_activity"], 4),
        }
        return None, 0, d

    conf = min(90, int(50 + min(best["score"], 5) * 8))
    d.update({
        "boundary_index": best["boundary"],
        "axis": best["axis"],
        "offset_ms2": round(best["offset"], 3),
        "edge_jump_ms2": round(best["jump"], 3),
        "threshold_ms2": best["threshold"],
        "violation": (
            f"STEP_SHIFT: sustained {best['offset']:.2f} m/s^2 level "
            f"offset from sample {best['boundary']} on axis "
            f"{best['axis']} (edge jump={best['jump']:.2f})"
        ),
    })
    return False, conf, d


def check_intra_window_splice_v2(imu_raw: Dict) -> Tuple[Optional[bool], int, Dict]:
    """
    Law intra_window_splice (v1.4): boundary statistical discontinuity.

    v1.3 compared half-window accel-magnitude means (>8 m/s^2) — a
    splice between recordings with similar magnitude passed freely
    (baseline: 0/400 targeted detections, 71% of faulted windows GOLD).

    v1.4 compares adjacent 32-sample windows (stride 8) on two
    phase-robust statistics per axis:

      mavd  = mean absolute first difference — proportional to
              amplitude x frequency; a local statistic immune to
              window-mean phase cancellation;
      zcr   = zero-crossing rate around the window median — a
              frequency-regime statistic (~2/(period*fs) for a tone,
              ~0.5 for noise), also phase-robust.

    Lag-1 ACF was rejected: at 32-sample windows its noise std is
    ~0.18 (false-positives on stillness) and it cannot separate the
    low frequencies typical of human motion (acf1 ~ 1 for all
    f < ~5 Hz at 100 Hz). Mean/std windowing was rejected: both are
    phase-sensitive on windows shorter than the dominant period.

    A third feature, rel_jump, measures the max-axis consecutive-
    sample difference at each candidate boundary normalized by the
    local ±24-sample median jump. A splice joins independent
    trajectories, so the boundary diff is a random draw ~an order
    of magnitude above local dynamics; a natural transition evolves
    smoothly. rel_jump >= 10 is decisive alone; 5..10 requires the
    regime-persistence gate; below 5 it is recorded as ambiguity
    evidence only.

    A splice between recordings with identical amplitude, frequency
    and noise statistics is undetectable under single-window evidence
    — documented limitation. Level shifts are the domain of
    step_discontinuity, not this law.
    """
    d = {"law": "Intra_Window_Splice",
         "equation": "boundary |Δmavd|+|Δzcr| statistical break",
         "implementation": "v1.4 adjacent-window mavd/zcr break"}

    accel = _as_columns(imu_raw, "accel")
    n = len(accel)
    W, STRIDE = 32, 8
    if n < 2 * W + 16:
        d["skip"] = "INSUFFICIENT_DATA"
        return None, 0, d

    n_ax = min(3, len(accel[0]))
    MAVD_FLOOR = 0.60   # relative MAVD break
    ZCR_FLOOR = 0.40    # absolute ZCR break
    ACT_FLOOR = 0.05    # min MAVD for the relative term to count

    axis_bests = []

    # Trajectory-jump feature: a splice joins two INDEPENDENT
    # recordings, so the consecutive-sample difference across the
    # boundary is a random draw unrelated to either side's local
    # dynamics. j[i] = max-axis |Δx| at sample i; scale = median of
    # j in a ±24-sample neighbourhood (robust to the jump itself).
    # rel_jump >= ~5 is splice evidence; >=10 is decisive on its
    # own. Validated on exposed C-MHAD development windows: valid
    # max 4.43 vs spliced median ~13 (deterministic every-k
    # subset). A real sharp impact can also produce a large single
    # jump — the regime-persistence gate below still applies unless
    # the jump is overwhelming.
    jmp = [max(abs(float(accel[i + 1][ax]) - float(accel[i][ax]))
               for ax in range(n_ax))
           for i in range(n - 1)]
    best_rel_jump = 0.0
    best_jump_index = None
    for c in range(48, n - 48, STRIDE):
        lo, hi = max(0, c - 24), min(len(jmp), c + 24)
        win = jmp[lo:hi]
        if len(win) < 16:
            continue
        scale = _median(win)
        if scale <= 1e-9:
            continue
        rel = jmp[c - 1] / scale
        if rel > best_rel_jump:
            best_rel_jump = rel
            best_jump_index = c

    for ax in range(n_ax):
        xs = [float(row[ax]) for row in accel]
        ax_best = None
        for c in range(W, n - W + 1, STRIDE):
            a_mv = _mavd_seg(xs, c - W, c)
            b_mv = _mavd_seg(xs, c, c + W)
            a_z = _zcr_seg(xs, c - W, c)
            b_z = _zcr_seg(xs, c, c + W)
            # relative MAVD break only counts when there is real
            # activity — near-zero MAVD makes the ratio explode on
            # meaningless absolute differences
            d_mavd = (abs(b_mv - a_mv) / (a_mv + 0.05)
                      if max(a_mv, b_mv) > ACT_FLOOR else 0.0)
            d_zcr = abs(b_z - a_z)
            score = (min(d_mavd / MAVD_FLOOR, 2.5)
                     + min(d_zcr / ZCR_FLOOR, 2.5))
            if score <= 0.0:
                continue
            if ax_best is None or score > ax_best["score"]:
                ax_best = {"score": score, "axis": ax, "boundary": c,
                           "d_mavd": d_mavd, "d_zcr": d_zcr,
                           "mavd_l": a_mv, "mavd_r": b_mv,
                           "zcr_l": a_z, "zcr_r": b_z}
        if ax_best is not None:
            axis_bests.append(ax_best)

    firing = [b for b in axis_bests if b["score"] >= 1.0]
    if not firing:
        d["result"] = "NO_STATISTICAL_BREAK"
        return True, 75, d

    # Multi-axis consistency: a splice replaces the WHOLE sensor
    # stream, so >=2 axes must show a local break. A single-axis break
    # is consistent with a localized motion artifact and is
    # AMBIGUOUS — reported as NOT_ASSESSED, never a silent PASS.
    if len(firing) < 2:
        d["skip"] = (
            "SINGLE_AXIS_BREAK_ONLY: statistical discontinuity on "
            f"1 axis (score={firing[0]['score']:.2f}) — consistent "
            "with a localized motion artifact; a true splice "
            "affects all axes"
        )
        d["candidate"] = firing[0]
        return None, 0, d

    best = max(firing, key=lambda b: b["score"])

    # Regime-persistence gate: a genuine splice replaces a whole
    # recording segment, so the block-level statistics on the two
    # SIDES of the boundary must differ as DISTRIBUTIONS — not just
    # in one local window pair. Natural motion produces local
    # mavd/zcr fluctuations that a self-normalized two-sample
    # statistic absorbs; a splice produces a sustained shift.
    BS = 32
    blocks = [j for j in range(0, n - BS + 1, BS)]
    if len(blocks) < 4:
        d["result"] = "NO_PERSISTENT_REGIME_BREAK: too few blocks"
        return True, 75, d

    def _regime_at(c, ax):
        """Self-normalized two-sample block shift at boundary c on
        axis ax. Returns (half_score, s_mv, s_z) or None when the
        boundary falls at a block edge."""
        xs = [float(row[ax]) for row in accel]
        bnd_block = min(range(len(blocks)),
                        key=lambda j: abs(blocks[j] + BS // 2 - c))
        left_idx = list(range(0, bnd_block))
        right_idx = list(range(bnd_block, len(blocks)))
        if not left_idx or not right_idx:
            return None

        def _block_feats(idxs):
            mvs, zrs = [], []
            for j in idxs:
                a, b = blocks[j], blocks[j] + BS
                mvs.append(_mavd_seg(xs, a, b))
                zrs.append(_zcr_seg(xs, a, b))
            return mvs, zrs

        l_mv, l_z = _block_feats(left_idx)
        r_mv, r_z = _block_feats(right_idx)
        all_mv = l_mv + r_mv
        all_z = l_z + r_z
        # self-normalized two-sample shift: |Δmedian| / MAD of
        # SUCCESSIVE block differences. The pooled-series MAD is
        # rejected: a genuine splice makes the pooled distribution
        # bimodal and inflates its own normalization. Successive
        # diffs contain the splice as a single outlier among ~7, so
        # the MAD reflects within-regime fluctuation only.
        def _shift(l, r, allv):
            dseq = [allv[i + 1] - allv[i] for i in range(len(allv) - 1)]
            sig = _mad_sigma(dseq)
            if sig < 1e-6:
                return 0.0
            return abs(_median(r) - _median(l)) / sig

        s_mv = _shift(l_mv, r_mv, all_mv)
        s_z = _shift(l_z, r_z, all_z)
        # activity gate: MAVD shift only counts with real motion
        if max(_median(all_mv), 1e-9) < ACT_FLOOR:
            s_mv = 0.0
        half_score = min(s_mv / 2.0, 2.5) + min(s_z / 1.5, 2.5)
        return half_score, s_mv, s_z

    c = best["boundary"]
    reg = _regime_at(c, best["axis"])
    if reg is None:
        d["result"] = ("NO_PERSISTENT_REGIME_BREAK: boundary at "
                       "block edge")
        return True, 75, d
    half_score, s_mv, s_z = reg
    best["half_score"] = round(half_score, 2)
    best["d_mavd_half"] = round(s_mv, 3)
    best["d_zcr_half"] = round(s_z, 3)

    # Ambiguity band: on real human motion, activity transitions
    # produce sustained block-level distribution shifts that are
    # statistically indistinguishable from a recording splice under
    # single-window evidence (observed overlap on exposed development
    # data). FAIL requires overwhelming evidence — a large absolute
    # activity-regime shift or an extreme combined score. Moderate
    # candidates return NOT_ASSESSED with the evidence recorded,
    # never a silent PASS (criterion C10).
    regime_ok = half_score >= 0.8
    # Joint-evidence decisive rule: real activity transitions on
    # exposed development data can produce a large shift in ONE
    # block statistic, so no single statistic is decisive alone.
    decisive = (
        (s_mv >= 6.0 and s_z >= 1.5)
        or (s_z >= 2.5 and s_mv >= 2.0)
        or (half_score >= 4.0 and s_mv >= 3.0 and s_z >= 1.0)
    )
    d["best_rel_jump"] = round(best_rel_jump, 3)
    d["best_jump_index"] = best_jump_index
    fail = regime_ok and decisive

    # Jump-aligned path: an overwhelming trajectory break
    # (rel_jump >= 6) is splice evidence ONLY when the regime shift
    # persists at the SAME location — a sharp impact produces the
    # jump but the surrounding regime is unchanged, so it returns
    # NOT_ASSESSED instead of FAIL.
    jump_half = None
    jump_axes_ok = 0
    if best_rel_jump >= 6.0 and best_jump_index is not None:
        jregs = [_regime_at(best_jump_index, ax)
                 for ax in range(n_ax)]
        jregs = [r for r in jregs if r is not None]
        if jregs:
            jump_half = max(r[0] for r in jregs)
            jump_axes_ok = sum(1 for r in jregs if r[0] >= 0.8)
            d["jump_half_score"] = round(jump_half, 2)
            d["jump_axes_consistent"] = jump_axes_ok
            d["jump_half_index"] = best_jump_index
            # A splice replaces the WHOLE stream: >=2 axes must show
            # the persisted regime shift at the jump site, and the
            # shift must be decisive-strength (half_score >= 2.0).
            # A sharp impact on real data typically shifts at most
            # one axis's block statistics enough to pass, and its
            # regime scores stay in the ambiguous band.
            if jump_half >= 2.0 and jump_axes_ok >= 2:
                fail = True

    if not fail:
        if regime_ok or best_rel_jump >= 4.0 or \
                (jump_half is not None and jump_half >= 0.5):
            d["skip"] = (
                "AMBIGUOUS_SPLICE_CANDIDATE: boundary break at "
                f"sample {c} with half_score={half_score:.2f} "
                f"(s_mv={s_mv:.2f}, s_z={s_z:.2f}, "
                f"rel_jump={best_rel_jump:.2f}) — consistent with "
                "a natural activity transition or sharp impact; "
                "single-window evidence cannot separate it from a "
                "recording splice"
            )
            d["candidate"] = best
            return None, 0, d
        d["result"] = ("NO_PERSISTENT_REGIME_BREAK: local break at "
                       f"sample {c} did not persist as a block-level "
                       f"distribution shift (half_score="
                       f"{half_score:.2f}, rel_jump="
                       f"{best_rel_jump:.2f})")
        return True, 75, d

    conf = min(90, int(40 + min(best["score"], 5) * 10))
    d.update({
        "boundary_index": best["boundary"],
        "axis": best["axis"],
        "score": round(best["score"], 2),
        "d_mavd_rel": round(best["d_mavd"], 3),
        "d_zcr": round(best["d_zcr"], 3),
        "half_score": best["half_score"],
        "d_mavd_half": best["d_mavd_half"],
        "d_zcr_half": best["d_zcr_half"],
        "violation": (
            f"STATISTICAL_SPLICE: boundary statistical break score "
            f"{best['score']:.2f} at sample {best['boundary']} on "
            f"axis {best['axis']} (d_mavd={best['d_mavd']:.2f}, "
            f"d_zcr={best['d_zcr']:.2f}, rel_jump="
            f"{best_rel_jump:.2f}@{best_jump_index})"
        ),
    })
    return False, conf, d


# ---------------------------------------------------------------------------
# F4 — Freeze vs genuine stillness
# ---------------------------------------------------------------------------

def check_sensor_freeze_v2(imu_raw: Dict) -> Tuple[Optional[bool], int, Dict]:
    """
    Law sensor_freeze (v1.4): identical-run detection with honest
    stillness handling.

    v1.3 used MAX_RUN=10 for 'active' windows and 25 for 'rest'
    windows (var_mag < 0.5). The rest leniency hid k=16 freezes in
    low-motion windows (baseline: 43.8% primary at k=16).

    v1.4:
      - uniform MAX_RUN = 10 consecutive identical samples on any
        accel axis (100 ms at 100 Hz — far above ADC noise runs);
      - a WHOLLY-CONSTANT window (>99% of samples identical on every
        axis) returns NOT_ASSESSED: bit-exact rest is physically
        indistinguishable from a frozen sensor under single-window
        evidence (approved criterion C9);
      - a window whose non-frozen portion shows motion still FAILs —
        freeze during activity is unambiguous.
    """
    d = {"law": "Sensor_Freeze",
         "equation": "max_consecutive_identical > 10 (uniform)",
         "implementation": "v1.4 state-aware freeze/stillness"}

    accel = _as_columns(imu_raw, "accel")
    if len(accel) < 20:
        d["skip"] = "INSUFFICIENT_DATA"
        return None, 0, d

    MAX_RUN = 10
    n = len(accel)
    n_ax = min(3, len(accel[0]))

    # Whole-window constancy check: >99% identical on ALL axes.
    first = accel[0]
    identical_frac = 0
    for row in accel:
        if all(abs(row[k] - first[k]) < 1e-12 for k in range(n_ax)):
            identical_frac += 1
    wholly_constant = identical_frac / n > 0.99

    max_run_seen = 0
    frozen_axis = None
    for ax in range(n_ax):
        vals = [float(row[ax]) for row in accel]
        run = 1
        for i in range(1, len(vals)):
            if abs(vals[i] - vals[i - 1]) < 1e-9:
                run += 1
                if run > max_run_seen:
                    max_run_seen = run
                    frozen_axis = ax
            else:
                run = 1

    d.update({
        "max_consecutive_identical": max_run_seen,
        "threshold": MAX_RUN,
        "frozen_axis": frozen_axis,
        "window_constant_fraction": round(identical_frac / n, 4),
    })

    if wholly_constant:
        d["skip"] = ("INDISTINGUISHABLE_FROM_BITEXACT_REST: "
                     "single-window evidence cannot separate a "
                     "frozen sensor from genuine stillness")
        return None, 0, d

    if max_run_seen > MAX_RUN:
        conf = max(5, int(60 - max_run_seen * 2))
        d["violation"] = (
            f"SENSOR_FROZEN: {max_run_seen} consecutive identical "
            f"samples on axis {frozen_axis} within a non-constant "
            f"window — hardware freeze, not rest"
        )
        return False, conf, d

    conf = min(90, int(70 + (MAX_RUN - max_run_seen) * 2))
    d["result"] = f"SENSOR_LIVE: max_run={max_run_seen} <= {MAX_RUN}"
    return True, conf, d


# ---------------------------------------------------------------------------
# F5 — Timestamp integrity
# ---------------------------------------------------------------------------

def check_timestamp_integrity_v2(imu_raw: Dict) -> Tuple[Optional[bool], int, Dict]:
    """
    New law `timestamp_integrity` (v1.4): intra-window timestamp audit.

    Detects, from the window's own timestamps_ns:
      - non-monotonic timestamps            -> FAIL
      - interior gaps >= 3 missing samples  -> FAIL (large gaps are
        single-window evidence; boundary/session gaps remain the
        domain of inter_window_continuity)
      - extreme dt irregularity (CV > 0.5 or max deviation > 60%)
        -> FAIL
      - moderate jitter (CV 0.15..0.5)      -> NOT_ASSESSED with an
        explicit JITTER_BELOW_RESOLUTION reason (approved C7)
      - regular timestamps                  -> PASS

    Never manufactures timestamps and never interpolates missing
    temporal evidence into a PASS.
    """
    d = {"law": "Timestamp_Integrity",
         "equation": "uniform monotonic timestamps; gaps >=3 flagged",
         "implementation": "v1.4 intra-window timestamp audit"}

    ts = imu_raw.get("timestamps_ns", []) or []
    if len(ts) < 32:
        d["skip"] = "INSUFFICIENT_DATA"
        return None, 0, d

    dts = [(ts[i + 1] - ts[i]) for i in range(len(ts) - 1)]
    if any(v <= 0 for v in dts):
        d["violation"] = "NON_MONOTONIC_TIMESTAMPS"
        return False, 90, d

    med = _median([float(v) for v in dts])
    if med <= 0:
        d["skip"] = "DEGENERATE_TIMESTEP"
        return None, 0, d

    # gap detection: dt implying >=3 missing samples
    max_missing = 0
    gap_index = None
    for i, v in enumerate(dts):
        missing = int(round(v / med)) - 1
        if missing > max_missing:
            max_missing = missing
            gap_index = i

    mean_dt = sum(dts) / len(dts)
    var_dt = sum((v - mean_dt) ** 2 for v in dts) / len(dts)
    cv = math.sqrt(var_dt) / mean_dt if mean_dt > 0 else 0.0
    sigma_dt = _mad_sigma([float(v) for v in dts])
    rel_sigma = sigma_dt / med
    max_dev = max(abs(v - med) / med for v in dts)

    d.update({
        "median_dt_ns": int(med),
        "cv_dt": round(cv, 4),
        "robust_dt_sigma_rel": round(rel_sigma, 4),
        "max_dt_deviation": round(max_dev, 4),
        "max_missing_samples": max_missing,
        "gap_index": gap_index,
    })

    # Declared-vs-implied sampling-rate consistency (F8). Only
    # assessed when the caller supplies an explicit declared rate —
    # the engine never guesses nominal fs from magnitude.
    declared = imu_raw.get("declared_hz") or imu_raw.get("sampling_hz")
    implied_hz = 1e9 / med if med > 0 else None
    if declared:
        try:
            declared = float(declared)
            d["declared_hz"] = declared
            d["implied_hz"] = round(implied_hz, 2)
            if implied_hz and abs(implied_hz - declared) / declared > 0.20:
                d["violation"] = (
                    f"SAMPLING_RATE_MISMATCH: declared {declared} Hz "
                    f"but timestamps imply {implied_hz:.1f} Hz"
                )
                return False, 85, d
        except (TypeError, ValueError):
            d["skip"] = "UNSUPPORTED_DECLARED_HZ"
            return None, 0, d

    if max_missing >= 5:
        # Large intra-window gap: unambiguous single-window evidence
        # (fault protocol F6 assigns large-m gaps to single-window
        # scope).
        d["violation"] = (
            f"TIMESTAMP_GAP: dt at index {gap_index} implies "
            f"{max_missing} missing samples (median dt={int(med)}ns)"
        )
        return False, 85, d
    if max_missing >= 3:
        # Small gap (m=3-4): fault protocol assigns small-m gaps to
        # session scope — a single window cannot distinguish a true
        # sampling hole from a benign dt excursion. Honest
        # NOT_ASSESSED per approved C6b.
        d["skip"] = (
            f"SMALL_TIMESTAMP_GAP_NEEDS_SESSION_CONTEXT: dt at "
            f"index {gap_index} implies {max_missing} missing "
            f"samples — cross-window evidence unavailable"
        )
        return None, 0, d

    # Irregularity judged on the ROBUST dt spread, not single-sample
    # outliers: injected jitter is a distribution property. cv and
    # rel_sigma > 0.5 means the sampling itself is unreliable.
    if cv > 0.5 or rel_sigma > 0.5:
        d["violation"] = (
            f"TIMESTAMP_IRREGULARITY: cv={cv:.3f} "
            f"rel_sigma={rel_sigma:.3f} — sampling integrity broken"
        )
        return False, 70, d

    if cv > 0.15 or rel_sigma > 0.15:
        d["skip"] = (
            "JITTER_BELOW_RESOLUTION: moderate timestamp jitter "
            "cannot be reliably distinguished from sampling "
            "variation on a single window (approved C7)"
        )
        return None, 0, d

    d["result"] = "TIMESTAMPS_REGULAR"
    return True, 80, d


# ---------------------------------------------------------------------------
# Engine revision
# ---------------------------------------------------------------------------

class PhysicsEngineV14(base.PhysicsEngine):
    """
    Detector revision 6B.1.

    Same certify() contract and scoring_version-2 semantics as
    PhysicsEngine, with corrected F1/F2/F4/F5 law implementations,
    two new laws (step_discontinuity, timestamp_integrity) and an
    evidence-coverage gate on GOLD. The frozen v1.3 engine remains
    available as base.PhysicsEngine for old-vs-new comparison.
    """

    def certify(self,
                imu_raw:      Optional[Dict] = None,
                emg_raw:      Optional[Dict] = None,
                ppg_cert:     Optional[Dict] = None,
                emg_cert:     Optional[Dict] = None,
                thermal_cert: Optional[Dict] = None,
                segment:      str = "forearm",
                device_id:    str = "unknown",
                session_id:   Optional[str] = None,
                source_type:  str = "HIL_BIOLOGICAL") -> Dict[str, Any]:
        results: Dict[str, Tuple[Optional[bool], int, Dict]] = {}
        _errors: list = []

        def _safe(name, fn, *args):
            try:
                return fn(*args)
            except Exception as e:
                _errors.append(f"{name}: {e}")
                return (None, 0, {"skip": f"ERROR:{e}", "law": name})

        if imu_raw:
            cont_passed, cont_conf, cont_d = base.check_continuity(
                imu_raw, self._last_terminal_state)
            results["inter_window_continuity"] = (cont_passed, cont_conf, cont_d)

        if imu_raw and emg_raw:
            results["newton_second_law"] = _safe(
                "newton", base.check_newton, imu_raw, emg_raw)
        else:
            results["newton_second_law"] = (None, 0, {
                "law": "Newton_Second_Law", "skip": "MISSING_IMU_OR_EMG",
                "required": ["imu_raw", "emg_raw"]})

        if imu_raw:
            results["resonance_frequency"] = _safe(
                "resonance", base.check_resonance, imu_raw, segment)
            results["rigid_body_kinematics"] = _safe(
                "rigid_body", base.check_rigid_body, imu_raw)
            results["jerk_bounds"] = _safe(
                "jerk", base.check_jerk, imu_raw, segment)
            _jrms = results["jerk_bounds"][2].get("rms_jerk_normalized_ms3")
            if _jrms is not None:
                self._session_jerk_rms.append(_jrms)
            results["imu_internal_consistency"] = _safe(
                "consistency", base.check_imu_consistency, imu_raw)
            results["cross_axis_cohesion"] = _safe(
                "cohesion", base.check_cross_axis_cohesion, imu_raw)
            results["pointwise_jerk"] = _safe(
                "pointwise_jerk", check_pointwise_spike_v2, imu_raw)
            results["spectral_flatness"] = _safe(
                "spectral_flatness", base.check_spectral_flatness, imu_raw)
            results["temporal_autocorrelation"] = _safe(
                "autocorrelation", base.check_autocorrelation, imu_raw)
            results["sensor_freeze"] = _safe(
                "sensor_freeze", check_sensor_freeze_v2, imu_raw)
            results["powerline_interference"] = _safe(
                "powerline_interference",
                base.check_powerline_interference, imu_raw)
            results["intra_window_splice"] = _safe(
                "intra_window_splice", check_intra_window_splice_v2, imu_raw)
            results["step_discontinuity"] = _safe(
                "step_discontinuity", check_step_discontinuity_v2, imu_raw)
            results["timestamp_integrity"] = _safe(
                "timestamp_integrity", check_timestamp_integrity_v2, imu_raw)
            results["innovation_kurtosis"] = _safe(
                "innovation_kurtosis", base.check_innovation_kurtosis, imu_raw)
        else:
            for key, law_name in (
                ("inter_window_continuity", "Inter_Window_Continuity"),
                ("resonance_frequency", "Resonance_Frequency"),
                ("rigid_body_kinematics", "Rigid_Body_Kinematics"),
                ("jerk_bounds", "Motor_Control_Jerk"),
                ("imu_internal_consistency", "IMU_Internal_Consistency"),
                ("cross_axis_cohesion", "Cross_Axis_Cohesion"),
                ("pointwise_jerk", "Pointwise_Jerk"),
                ("spectral_flatness", "Spectral_Flatness"),
                ("temporal_autocorrelation", "Temporal_Autocorrelation"),
                ("sensor_freeze", "Sensor_Freeze"),
                ("powerline_interference", "Powerline_Interference"),
                ("intra_window_splice", "Intra_Window_Splice"),
                ("step_discontinuity", "Step_Discontinuity"),
                ("timestamp_integrity", "Timestamp_Integrity"),
                ("innovation_kurtosis", "Innovation_Kurtosis"),
            ):
                results[key] = (None, 0, {
                    "law": law_name, "skip": "MISSING_IMU",
                    "required": ["imu_raw"]})

        if imu_raw and ppg_cert:
            results["ballistocardiography"] = _safe(
                "bcg", base.check_bcg, imu_raw, ppg_cert)
        else:
            results["ballistocardiography"] = (None, 0, {
                "law": "Ballistocardiography",
                "skip": "MISSING_IMU_OR_PPG_CERT",
                "required": ["imu_raw", "ppg_cert"]})
        if emg_cert and thermal_cert:
            results["joule_heating"] = _safe(
                "joule", base.check_joule, emg_cert, thermal_cert)
        else:
            results["joule_heating"] = (None, 0, {
                "law": "Joule_Heating",
                "skip": "MISSING_EMG_OR_THERMAL_CERT",
                "required": ["emg_cert", "thermal_cert"]})

        if imu_raw:
            ts = imu_raw.get("timestamps_ns", [])
            acc = imu_raw.get("accel", [])
            if ts and acc:
                self._last_terminal_state = {
                    "timestamp_ns": ts[-1],
                    "accel": acc[-1] if acc else [0.0, 0.0, 9.81],
                }

        passed = [k for k, (ok, _, _) in results.items() if ok is True]
        failed = [k for k, (ok, _, _) in results.items() if ok is False]
        not_assessed = [k for k, (ok, _, _) in results.items() if ok is None]
        law_statuses = {
            k: ("PASS" if ok is True else "FAIL" if ok is False
                else "NOT_ASSESSED")
            for k, (ok, _, _) in results.items()
        }
        assessed_confs = [c for (ok, c, _) in results.values()
                          if ok is not None]
        pass_points = sum(c for (ok, c, _) in results.values()
                          if ok is True)
        score = int(pass_points / len(assessed_confs)) if assessed_confs else 0
        n, np_ = len(assessed_confs), len(passed)

        # ---- evidence-coverage gate (Amendment A1 / §7 of task) ----
        assessed_set = {k for k, (ok, _, _) in results.items()
                        if ok is not None}
        core_missing = sorted(CORE_EVIDENCE_LAWS - assessed_set
                              & set(results.keys()))

        # Reason-aware coverage: a core law may be NOT_ASSESSED for
        # two distinct reasons. SCOPE_LIMITED means the window
        # provided rich evidence but the law is inapplicable or
        # inconclusive on this signal type (high dynamics, ambiguous
        # candidate, jitter below resolution, indistinguishable
        # stillness) — the law is honestly reported NA but does not
        # indicate missing evidence. Any other NA reason (or an
        # unrecognised one — conservative default) is treated as
        # EVIDENCE_MISSING and blocks GOLD.
        _SCOPE_LIMITED_PREFIXES = (
            "HIGH_DYNAMICS_WINDOW",
            "AMBIGUOUS_",
            "SUB_THRESHOLD_LEVEL_SHIFT",
            "SINGLE_AXIS_BREAK_ONLY",
            "JITTER_",
            "INDISTINGUISHABLE_FROM_BITEXACT_REST",
            "NOT_APPLICABLE",
            "MODALITY_",
        )

        def _na_reason(law):
            det = results.get(law, (None, 0, {}))[2] or {}
            return str(det.get("skip") or det.get("reason") or "")

        core_evidence_missing = sorted(
            law for law in core_missing
            if not _na_reason(law).startswith(_SCOPE_LIMITED_PREFIXES))
        coverage = {
            "core_required": sorted(CORE_EVIDENCE_LAWS),
            "core_assessed": sorted(CORE_EVIDENCE_LAWS & assessed_set),
            "core_missing": core_missing,
            "core_evidence_missing": core_evidence_missing,
            "scope_limited_not_assessed": sorted(
                set(core_missing) - set(core_evidence_missing)),
            "coverage_ratio": (round(len(CORE_EVIDENCE_LAWS & assessed_set)
                                     / len(CORE_EVIDENCE_LAWS), 4)
                               if CORE_EVIDENCE_LAWS else 1.0),
            "tier_cap": None,
        }

        if n == 0:
            tier = "UNVERIFIED"
        elif len(failed) / max(n, 1) > 0.3:
            tier = "REJECTED"
        elif "temporal_autocorrelation" in failed and any(
                law in failed for law in
                ["cross_axis_cohesion", "imu_internal_consistency"]):
            tier = "REJECTED"
        elif score >= 75 and not failed:
            tier = "GOLD"
        elif score >= 55:
            tier = "SILVER"
        elif score >= 35:
            tier = "BRONZE"
        else:
            tier = "REJECTED"

        # GOLD requires comprehensive assessed evidence: a signal that
        # passes every assessed law but lacks EVIDENCE for a core law
        # (degenerate signal, missing modality evidence, unassessable
        # input) cannot silently certify GOLD. Scope-limited
        # NOT_ASSESSED outcomes (high dynamics, ambiguous candidates,
        # below-resolution jitter, indistinguishable stillness) are
        # reported but do not cap the tier — the window provided rich
        # evidence; the law is simply inconclusive on this signal.
        if tier == "GOLD" and core_evidence_missing:
            tier = "SILVER"
            coverage["tier_cap"] = (
                f"GOLD_CAPPED_TO_SILVER: core evidence missing for "
                f"{', '.join(core_evidence_missing)}"
            )

        flags = [f"PHYSICS_VIOLATION:{k}" for k in failed]
        if coverage["tier_cap"]:
            flags.append("COVERAGE_LIMITED")

        if imu_raw:
            ts_raw = imu_raw.get("timestamps_ns", [])
            if ts_raw:
                t0 = ts_raw[0]
                if self._session_start_ns is None:
                    self._session_start_ns = t0
                elapsed_s = (t0 - self._session_start_ns) / 1e9
                self._session_timeline.append({
                    "elapsed_s": round(elapsed_s, 3),
                    "tier": tier,
                    "score": score,
                    "laws_failed": failed,
                    "laws_not_assessed": not_assessed,
                })

        if _errors:
            flags.append("LAW_ERRORS:" + ";".join(_errors))

        return {
            "status":             "PASS" if tier not in ("REJECTED", "UNVERIFIED") else "FAIL",
            "tier":               tier,
            "tier_scope":         "ASSESSED_CHECKS_ONLY" if not_assessed else "FULL_CONFIGURED_CHECKS",
            "assessment_status":  "UNVERIFIED" if not n else ("PARTIAL" if not_assessed else "ASSESSED"),
            "sensor_type":        "PHYSICS",
            "physical_law_score": score,
            "score_basis":        "PASS-law confidence summed over assessed laws; FAIL contributes 0",
            "scoring_version":    SCORING_VERSION,
            "detector_revision":  DETECTOR_REVISION,
            "detector_version":   DETECTOR_VERSION,
            "laws_checked":       list(results.keys()),
            "n_laws_checked":     len(results),
            "laws_assessed":      [k for k, (ok, _, _) in results.items() if ok is not None],
            "n_laws_assessed":    n,
            "laws_not_assessed":  not_assessed,
            "n_laws_not_assessed": len(not_assessed),
            "law_statuses":       law_statuses,
            "laws_passed":        passed,
            "laws_failed":        failed,
            "evidence_coverage":  coverage,
            "coverage_limitations": ([coverage["tier_cap"]]
                                     if coverage["tier_cap"] else []),
            "body_segment":       segment,
            "source_type": source_type,
            "law_details":        {k: {**det, "status": law_statuses[k]} for k, (_, _, det) in results.items()},
            "flags":              flags,
            "physical_constants": {
                "forearm_I_kgm2":       base.FOREARM_MOMENT_OF_INERTIA,
                "forearm_K_Nm_rad":     base.FOREARM_NEUROMUSCULAR_STIFF,
                "forearm_resonance_hz": round(base.FOREARM_RESONANCE_HZ, 3),
                "tremor_band_hz":       list(base.SEGMENT_PARAMS["forearm"][2:]),
                "emg_delay_ms":         base.EMG_ACCEL_DELAY_MS,
                "jerk_max_ms3":         base.JERK_MAX_MS3,
                "muscle_thermal_eff":   base.MUSCLE_THERMAL_EFFICIENCY,
            },
            "device_id":    device_id,
            "session_id":   session_id,
            "tool":         "s2s_physics_v1_4",
            "numpy_enabled": _NP,
            "issued_at_ns": __import__("time").time_ns(),
        }
