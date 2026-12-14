#!/usr/bin/env python3
"""
s2s_physics_v1_4_4.py — S2S Physical Law Engine, detector revision 6B.7

Versioned successor to s2s_physics_v1_4_3 (detector_revision "6b.4",
SHA-256 cf1f453f…). The 6B.1–6B.5 modules are FROZEN and remain
importable unchanged; this revision changes exactly two laws under
the Milestone 6B.7 mandate, targeting the two failure modes
established by the 6B.6 audit
(docs/research/DETECTOR_FAILURE_AUDIT_6B6.md):

  Spikes v4    check_pointwise_spike_v4 replaces the v3 impulse
               detector's two-sample isolation check with a
               time-based isolation requirement:

                 * FLANK QUIET (0.10 s each side): every sample in
                   the time neighbourhood must stay below
                   ISO_NEIGHBOR_FRAC * threshold. Injected
                   single-sample faults are temporally isolated;
                   genuine impacts inside vigorous movement are
                   embedded in a continuing excursion field.
                 * SPACING GUARD (0.10 s): no other excursion run
                   on the same axis may overlap the guarded zone.
                 * DENSITY GATE: when excursion coverage exceeds
                   30% of samples (or >10 runs/s with unassessable
                   runs), isolation is unmeasurable and the law
                   returns NOT_ASSESSED instead of guessing.

               Non-isolated excursions below the density gate keep
               v3 PASS semantics, so injected faults are never
               silently excluded from the locked C1 denominator.

  Splice v5    check_intra_window_splice_v5 replaces the fixed
               sample grid (W=32, BS=32, STRIDE=8, tuned at ~50 Hz)
               with a time-based grid anchored to the window's own
               timestamps: 0.64 s local window / regime block,
               0.16 s stride, stride additionally capped for full
               boundary coverage. At 25 Hz this yields W=16/BS=16/
               STRIDE=4 instead of the structurally unresolvable
               32-sample grid that forced n=105 windows into a
               silent "too few blocks" PASS. Windows with fewer
               than 4 regime blocks now return NOT_ASSESSED
               INSUFFICIENT_RESOLUTION — never a silent PASS.

  step_discontinuity is unchanged; its NOT_ASSESSED/coverage-cap
  semantics are documented separately in
  docs/research/STEP_DISCONTINUITY_COVERAGE_DECISION_6B7.md.

All other laws, scoring semantics, the evidence-coverage gate and
the session-state contract are inherited unchanged.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

try:  # package import
    from . import s2s_physics_v1_4_3 as m143
    from . import s2s_physics_v1_4_2 as m142
    from . import s2s_physics_v1_4_1 as m141
    from . import s2s_physics_v1_4 as m14
    from . import s2s_physics_v1_3 as base
except ImportError:  # flat import (tests / scripts)
    import s2s_physics_v1_4_3 as m143
    import s2s_physics_v1_4_2 as m142
    import s2s_physics_v1_4_1 as m141
    import s2s_physics_v1_4 as m14
    import s2s_physics_v1_3 as base

_NP = base._NP
np = base.np if _NP else None

__all__ = [
    "PhysicsEngineV144",
    "check_pointwise_spike_v3",
    "check_pointwise_spike_v4",
    "check_intra_window_splice_v3",
    "check_intra_window_splice_v4",
    "check_intra_window_splice_v5",
    "check_timestamp_integrity_v3",
    "CORE_EVIDENCE_LAWS",
]

DETECTOR_REVISION = "6b.5"
DETECTOR_VERSION = "s2s_physics_v1_4_4"
SCORING_VERSION = 2  # unchanged scoring semantics
CORE_EVIDENCE_LAWS = m142.CORE_EVIDENCE_LAWS

# Re-export the frozen 6b.2 laws so callers can reach every law
# implementation through this module without silent reimplementation.
check_intra_window_splice_v3 = m141.check_intra_window_splice_v3
def check_intra_window_splice_v4(
        imu_raw: Dict) -> Tuple[Optional[bool], int, Dict]:
    """
    Law intra_window_splice (v1.4.3 / 6b.4).

    Identical evidence model to v2 (adjacent-window MAVD/ZCR breaks,
    regime persistence, trajectory jump) with three corrections:

      * ZCR terms are gated by the MAVD activity floor — ZCR on a
        noise-floor signal measures noise bandwidth, not regime.
      * FAIL requires a decisive LOCAL break (score >= 2.0) plus the
        regime shift; gradual real transitions produce regime drift
        without a local discontinuity and become NOT_ASSESSED.
      * The jump path requires rel_jump >= 10 AND a local statistical
        break at the jump site — a sharp impact with regime
        persistence but no boundary break becomes NOT_ASSESSED.
    """
    d = {"law": "Intra_Window_Splice",
         "equation": "boundary |Δmavd|+|Δzcr| statistical break",
         "implementation": "v1.4.3 adjacent-window mavd/zcr break "
                           "+ activity-gated zcr + local-break/jump-site "
                           "coincidence + trajectory-discontinuity "
                           "gate on the main FAIL path"}

    accel = m141._as_columns(imu_raw, "accel")
    n = len(accel)
    W, STRIDE = 32, 8
    if n < 2 * W + 16:
        d["skip"] = "INSUFFICIENT_DATA"
        return None, 0, d

    n_ax = min(3, len(accel[0]))
    MAVD_FLOOR = 0.60   # relative MAVD break
    ZCR_FLOOR = 0.40    # absolute ZCR break
    ACT_FLOOR = 0.05    # min MAVD for the relative term to count
    LOCAL_FAIL_MIN = 2.0   # local break strength required for FAIL
    JUMP_REL_MIN = 10.0    # rel_jump entry threshold for jump path
    JUMP_LOCAL_MIN = 1.0   # local break required AT the jump site

    axis_bests = []

    # Trajectory-jump feature (unchanged from v2): j[i] = max-axis
    # |Δx| at sample i; scale = median of j in a ±24-sample
    # neighbourhood. rel_jump is splice evidence only when a
    # persistent regime shift coincides at the SAME location.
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
        scale = m141._median(win)
        if scale <= 1e-9:
            continue
        rel = jmp[c - 1] / scale
        if rel > best_rel_jump:
            best_rel_jump = rel
            best_jump_index = c

    def _local_score_at(c, ax):
        """Adjacent-window MAVD/ZCR break score at boundary c on
        axis ax — the same statistic used for candidate scanning,
        with the v3 ZCR activity gate applied."""
        xs = [float(row[ax]) for row in accel]
        if c - W < 0 or c + W > n:
            return 0.0
        a_mv = m141._mavd_seg(xs, c - W, c)
        b_mv = m141._mavd_seg(xs, c, c + W)
        act = max(a_mv, b_mv) > ACT_FLOOR
        d_mavd = (abs(b_mv - a_mv) / (a_mv + 0.05)
                  if act else 0.0)
        d_zcr = 0.0
        if act:
            d_zcr = abs(m141._zcr_seg(xs, c, c + W)
                        - m141._zcr_seg(xs, c - W, c))
        return (min(d_mavd / MAVD_FLOOR, 2.5)
                + min(d_zcr / ZCR_FLOOR, 2.5))

    for ax in range(n_ax):
        xs = [float(row[ax]) for row in accel]
        ax_best = None
        for c in range(W, n - W + 1, STRIDE):
            a_mv = m141._mavd_seg(xs, c - W, c)
            b_mv = m141._mavd_seg(xs, c, c + W)
            act = max(a_mv, b_mv) > ACT_FLOOR
            # relative MAVD break only counts when there is real
            # activity — near-zero MAVD makes the ratio explode on
            # meaningless absolute differences. The ZCR term is
            # gated identically (6b.2): on a noise-floor signal ZCR
            # measures noise bandwidth, not motion regime.
            d_mavd = (abs(b_mv - a_mv) / (a_mv + 0.05)
                      if act else 0.0)
            d_zcr = (abs(m141._zcr_seg(xs, c, c + W)
                         - m141._zcr_seg(xs, c - W, c))
                     if act else 0.0)
            score = (min(d_mavd / MAVD_FLOOR, 2.5)
                     + min(d_zcr / ZCR_FLOOR, 2.5))
            if score <= 0.0:
                continue
            if ax_best is None or score > ax_best["score"]:
                ax_best = {"score": score, "axis": ax, "boundary": c,
                           "d_mavd": d_mavd, "d_zcr": d_zcr,
                           "mavd_l": a_mv, "mavd_r": b_mv,
                           "zcr_l": m141._zcr_seg(xs, c - W, c),
                           "zcr_r": m141._zcr_seg(xs, c, c + W)}
        if ax_best is not None:
            axis_bests.append(ax_best)

    firing = [b for b in axis_bests if b["score"] >= 1.0]
    if not firing:
        d["result"] = "NO_STATISTICAL_BREAK"
        return True, 75, d

    # Multi-axis consistency: a splice replaces the WHOLE sensor
    # stream, so >=2 axes must show a local break. A single-axis
    # break is consistent with a localized motion artifact and is
    # AMBIGUOUS — NOT_ASSESSED, never a silent PASS.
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

    # Regime-persistence gate (unchanged from v2): block-level
    # MAVD/ZCR distributions on the two SIDES of the boundary must
    # differ as distributions, self-normalized by successive-
    # difference MAD.
    BS = 32
    blocks = [j for j in range(0, n - BS + 1, BS)]
    if len(blocks) < 4:
        d["result"] = "NO_PERSISTENT_REGIME_BREAK: too few blocks"
        return True, 75, d

    def _regime_at(c, ax):
        """Self-normalized two-sample block shift at boundary c on
        axis ax. Returns (half_score, s_mv, s_z) or None."""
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
                mvs.append(m141._mavd_seg(xs, a, b))
                zrs.append(m141._zcr_seg(xs, a, b))
            return mvs, zrs

        l_mv, l_z = _block_feats(left_idx)
        r_mv, r_z = _block_feats(right_idx)
        all_mv = l_mv + r_mv
        all_z = l_z + r_z

        def _shift(l, r, allv):
            dseq = [allv[i + 1] - allv[i] for i in range(len(allv) - 1)]
            sig = m141._mad_sigma(dseq)
            if sig < 1e-6:
                return 0.0
            return abs(m141._median(r) - m141._median(l)) / sig

        s_mv = _shift(l_mv, r_mv, all_mv)
        s_z = _shift(l_z, r_z, all_z)
        # activity gate (6b.2): BOTH regime statistics require real
        # motion. On a noise-floor window the ZCR series is dominated
        # by sensor noise bandwidth; a "shift" in it is not a motion
        # regime change.
        act = max(m141._median(all_mv), 1e-9) >= ACT_FLOOR
        if not act:
            s_mv = 0.0
            s_z = 0.0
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
    # single-window evidence. FAIL requires overwhelming evidence.
    regime_ok = half_score >= 0.8
    decisive = (
        (s_mv >= 6.0 and s_z >= 1.5)
        or (s_z >= 2.5 and s_mv >= 2.0)
        or (half_score >= 4.0 and s_mv >= 3.0 and s_z >= 1.0)
    )
    d["best_rel_jump"] = round(best_rel_jump, 3)
    d["best_jump_index"] = best_jump_index
    # 6b.2 (b): a splice is an INSTANTANEOUS boundary break — the
    # local statistical discontinuity must itself be decisive
    # (score >= LOCAL_FAIL_MIN). A gradual real transition can shift
    # the block-level regime while producing only a weak local
    # break; it is NOT_ASSESSED, not FAIL.
    local_fail_ok = best["score"] >= LOCAL_FAIL_MIN
    # 6b.4 trajectory-continuity gate: a recording splice joins two
    # independent signal phases and MUST produce a per-sample
    # trajectory jump far above the local motion scale. Natural
    # posture/activity transitions preserve trajectory continuity —
    # on the consumed Opportunity holdout every natural-transition
    # false positive had best_rel_jump < ~4 while donor splices
    # median ~18. Without this evidence the regime+local break is
    # consistent with a continuous transition -> NOT_ASSESSED.
    traj_ok = best_rel_jump >= JUMP_REL_MIN
    fail = (regime_ok and decisive and local_fail_ok and traj_ok)

    # Jump-aligned path (6b.2 (c)): rel_jump >= JUMP_REL_MIN is
    # splice evidence ONLY when (i) a decisive-strength regime shift
    # persists at the SAME location on >=2 axes AND (ii) a local
    # statistical break exists at the jump site itself. A sharp
    # impact produces the jump and can shift block statistics, but
    # does not create a splice-like boundary break — it returns
    # NOT_ASSESSED. Evidence assembled from unrelated events in the
    # window (jump site far from the statistical break) cannot
    # combine into a FAIL.
    jump_half = None
    jump_axes_ok = 0
    jump_local = 0.0
    if best_rel_jump >= JUMP_REL_MIN and best_jump_index is not None:
        jregs = [_regime_at(best_jump_index, ax)
                 for ax in range(n_ax)]
        jregs = [r for r in jregs if r is not None]
        if jregs:
            jump_half = max(r[0] for r in jregs)
            jump_axes_ok = sum(1 for r in jregs if r[0] >= 0.8)
            jump_local = max(_local_score_at(best_jump_index, ax)
                             for ax in range(n_ax))
            d["jump_half_score"] = round(jump_half, 2)
            d["jump_axes_consistent"] = jump_axes_ok
            d["jump_half_index"] = best_jump_index
            d["jump_local_score"] = round(jump_local, 2)
            if (jump_half >= 2.0 and jump_axes_ok >= 2
                    and jump_local >= JUMP_LOCAL_MIN):
                fail = True

    if not fail:
        if regime_ok or best_rel_jump >= 4.0 or \
                (jump_half is not None and jump_half >= 0.5):
            d["skip"] = (
                "AMBIGUOUS_SPLICE_CANDIDATE: boundary break at "
                f"sample {c} with half_score={half_score:.2f} "
                f"(s_mv={s_mv:.2f}, s_z={s_z:.2f}, "
                f"rel_jump={best_rel_jump:.2f}, "
                f"local_score={best['score']:.2f}, "
                f"jump_local={jump_local:.2f}) — consistent with "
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
        "local_fail_ok": local_fail_ok,
        "traj_discontinuity_ok": traj_ok,
        "traj_jump_min": JUMP_REL_MIN,
        "violation": (
            f"STATISTICAL_SPLICE: boundary statistical break score "
            f"{best['score']:.2f} at sample {best['boundary']} on "
            f"axis {best['axis']} (d_mavd={best['d_mavd']:.2f}, "
            f"d_zcr={best['d_zcr']:.2f}, rel_jump="
            f"{best_rel_jump:.2f}@{best_jump_index}, "
            f"jump_local={jump_local:.2f})"
        ),
    })
    return False, conf, d

def check_intra_window_splice_v5(
        imu_raw: Dict) -> Tuple[Optional[bool], int, Dict]:
    """
    Law intra_window_splice (v1.4.4 / 6b.5).

    Same evidence model as v4 (adjacent-window MAVD/ZCR breaks,
    regime persistence, trajectory jump, activity-gated ZCR,
    local-break/jump-site coincidence) with a resolution-aware
    temporal grid replacing the fixed sample grid:

      * W / BS / STRIDE are derived from the window's own
        timestamps: 0.64 s local window, 0.64 s regime block,
        0.16 s stride — the physical durations the v3/v4 sample
        grid (32/32/8) implemented at ~50 Hz. At 25 Hz this yields
        W=16/BS=16/STRIDE=4 instead of an unresolvable 32-sample
        grid; at 50 Hz it reproduces v4 exactly.
      * The stride is additionally capped so the local scan covers
        the full supported window with >=16 candidate positions.
      * A window with fewer than 4 regime blocks can no longer
        return PASS "too few blocks": it returns NOT_ASSESSED
        INSUFFICIENT_RESOLUTION.
    """
    d = {"law": "Intra_Window_Splice",
         "equation": "boundary |Δmavd|+|Δzcr| statistical break",
         "implementation": "v1.4.4 time-based adjacent-window mavd/zcr break "
                           "+ activity-gated zcr + local-break/jump-site "
                           "coincidence + trajectory-discontinuity "
                           "gate on the main FAIL path"}

    accel = m141._as_columns(imu_raw, "accel")
    n = len(accel)

    # Time-based grid (6b.5): anchor the physical durations the
    # ~50 Hz-tuned sample grid implemented to the window's own
    # timestamps. Falls back to 50 Hz (= legacy params) when
    # timestamps are unusable.
    dt_s = _median_dt_s(imu_raw)
    fs_eff = (1.0 / dt_s) if dt_s else 50.0
    W = max(8, min(128, int(round(0.64 * fs_eff))))
    BS_GRID = W
    STRIDE = max(1, min(16, int(round(0.16 * fs_eff))))
    STRIDE = min(STRIDE, max(1, (n - 2 * W) // 16))
    d["grid"] = {"fs_eff_hz": round(fs_eff, 2),
                 "W": W, "BS": BS_GRID, "stride": STRIDE,
                 "n_samples": n}
    if n < 2 * W + 16:
        d["skip"] = "INSUFFICIENT_DATA"
        return None, 0, d

    n_ax = min(3, len(accel[0]))
    MAVD_FLOOR = 0.60   # relative MAVD break
    ZCR_FLOOR = 0.40    # absolute ZCR break
    ACT_FLOOR = 0.05    # min MAVD for the relative term to count
    LOCAL_FAIL_MIN = 2.0   # local break strength required for FAIL
    JUMP_REL_MIN = 10.0    # rel_jump entry threshold for jump path
    JUMP_LOCAL_MIN = 1.0   # local break required AT the jump site

    axis_bests = []

    # Trajectory-jump feature (unchanged from v2): j[i] = max-axis
    # |Δx| at sample i; scale = median of j in a ±24-sample
    # neighbourhood. rel_jump is splice evidence only when a
    # persistent regime shift coincides at the SAME location.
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
        scale = m141._median(win)
        if scale <= 1e-9:
            continue
        rel = jmp[c - 1] / scale
        if rel > best_rel_jump:
            best_rel_jump = rel
            best_jump_index = c

    def _local_score_at(c, ax):
        """Adjacent-window MAVD/ZCR break score at boundary c on
        axis ax — the same statistic used for candidate scanning,
        with the v3 ZCR activity gate applied."""
        xs = [float(row[ax]) for row in accel]
        if c - W < 0 or c + W > n:
            return 0.0
        a_mv = m141._mavd_seg(xs, c - W, c)
        b_mv = m141._mavd_seg(xs, c, c + W)
        act = max(a_mv, b_mv) > ACT_FLOOR
        d_mavd = (abs(b_mv - a_mv) / (a_mv + 0.05)
                  if act else 0.0)
        d_zcr = 0.0
        if act:
            d_zcr = abs(m141._zcr_seg(xs, c, c + W)
                        - m141._zcr_seg(xs, c - W, c))
        return (min(d_mavd / MAVD_FLOOR, 2.5)
                + min(d_zcr / ZCR_FLOOR, 2.5))

    for ax in range(n_ax):
        xs = [float(row[ax]) for row in accel]
        ax_best = None
        for c in range(W, n - W + 1, STRIDE):
            a_mv = m141._mavd_seg(xs, c - W, c)
            b_mv = m141._mavd_seg(xs, c, c + W)
            act = max(a_mv, b_mv) > ACT_FLOOR
            # relative MAVD break only counts when there is real
            # activity — near-zero MAVD makes the ratio explode on
            # meaningless absolute differences. The ZCR term is
            # gated identically (6b.2): on a noise-floor signal ZCR
            # measures noise bandwidth, not motion regime.
            d_mavd = (abs(b_mv - a_mv) / (a_mv + 0.05)
                      if act else 0.0)
            d_zcr = (abs(m141._zcr_seg(xs, c, c + W)
                         - m141._zcr_seg(xs, c - W, c))
                     if act else 0.0)
            score = (min(d_mavd / MAVD_FLOOR, 2.5)
                     + min(d_zcr / ZCR_FLOOR, 2.5))
            if score <= 0.0:
                continue
            if ax_best is None or score > ax_best["score"]:
                ax_best = {"score": score, "axis": ax, "boundary": c,
                           "d_mavd": d_mavd, "d_zcr": d_zcr,
                           "mavd_l": a_mv, "mavd_r": b_mv,
                           "zcr_l": m141._zcr_seg(xs, c - W, c),
                           "zcr_r": m141._zcr_seg(xs, c, c + W)}
        if ax_best is not None:
            axis_bests.append(ax_best)

    firing = [b for b in axis_bests if b["score"] >= 1.0]
    if not firing:
        d["result"] = "NO_STATISTICAL_BREAK"
        return True, 75, d

    # Multi-axis consistency: a splice replaces the WHOLE sensor
    # stream, so >=2 axes must show a local break. A single-axis
    # break is consistent with a localized motion artifact and is
    # AMBIGUOUS — NOT_ASSESSED, never a silent PASS.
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

    # Regime-persistence gate (unchanged from v2): block-level
    # MAVD/ZCR distributions on the two SIDES of the boundary must
    # differ as distributions, self-normalized by successive-
    # difference MAD.
    BS = BS_GRID
    blocks = [j for j in range(0, n - BS + 1, BS)]
    d["n_regime_blocks"] = len(blocks)
    if len(blocks) < 4:
        d["result"] = ("NOT_ASSESSED: INSUFFICIENT_RESOLUTION — "
                       f"{len(blocks)} regime blocks of {BS} samples "
                       f"at ~{fs_eff:.1f} Hz cannot support the "
                       ">=4-block splice regime assessment")
        return None, 0, d

    def _regime_at(c, ax):
        """Self-normalized two-sample block shift at boundary c on
        axis ax. Returns (half_score, s_mv, s_z) or None."""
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
                mvs.append(m141._mavd_seg(xs, a, b))
                zrs.append(m141._zcr_seg(xs, a, b))
            return mvs, zrs

        l_mv, l_z = _block_feats(left_idx)
        r_mv, r_z = _block_feats(right_idx)
        all_mv = l_mv + r_mv
        all_z = l_z + r_z

        def _shift(l, r, allv):
            dseq = [allv[i + 1] - allv[i] for i in range(len(allv) - 1)]
            sig = m141._mad_sigma(dseq)
            if sig < 1e-6:
                return 0.0
            return abs(m141._median(r) - m141._median(l)) / sig

        s_mv = _shift(l_mv, r_mv, all_mv)
        s_z = _shift(l_z, r_z, all_z)
        # activity gate (6b.2): BOTH regime statistics require real
        # motion. On a noise-floor window the ZCR series is dominated
        # by sensor noise bandwidth; a "shift" in it is not a motion
        # regime change.
        act = max(m141._median(all_mv), 1e-9) >= ACT_FLOOR
        if not act:
            s_mv = 0.0
            s_z = 0.0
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
    # single-window evidence. FAIL requires overwhelming evidence.
    regime_ok = half_score >= 0.8
    decisive = (
        (s_mv >= 6.0 and s_z >= 1.5)
        or (s_z >= 2.5 and s_mv >= 2.0)
        or (half_score >= 4.0 and s_mv >= 3.0 and s_z >= 1.0)
    )
    d["best_rel_jump"] = round(best_rel_jump, 3)
    d["best_jump_index"] = best_jump_index
    # 6b.2 (b): a splice is an INSTANTANEOUS boundary break — the
    # local statistical discontinuity must itself be decisive
    # (score >= LOCAL_FAIL_MIN). A gradual real transition can shift
    # the block-level regime while producing only a weak local
    # break; it is NOT_ASSESSED, not FAIL.
    local_fail_ok = best["score"] >= LOCAL_FAIL_MIN
    # 6b.4 trajectory-continuity gate: a recording splice joins two
    # independent signal phases and MUST produce a per-sample
    # trajectory jump far above the local motion scale. Natural
    # posture/activity transitions preserve trajectory continuity —
    # on the consumed Opportunity holdout every natural-transition
    # false positive had best_rel_jump < ~4 while donor splices
    # median ~18. Without this evidence the regime+local break is
    # consistent with a continuous transition -> NOT_ASSESSED.
    traj_ok = best_rel_jump >= JUMP_REL_MIN
    fail = (regime_ok and decisive and local_fail_ok and traj_ok)

    # Jump-aligned path (6b.2 (c)): rel_jump >= JUMP_REL_MIN is
    # splice evidence ONLY when (i) a decisive-strength regime shift
    # persists at the SAME location on >=2 axes AND (ii) a local
    # statistical break exists at the jump site itself. A sharp
    # impact produces the jump and can shift block statistics, but
    # does not create a splice-like boundary break — it returns
    # NOT_ASSESSED. Evidence assembled from unrelated events in the
    # window (jump site far from the statistical break) cannot
    # combine into a FAIL.
    jump_half = None
    jump_axes_ok = 0
    jump_local = 0.0
    if best_rel_jump >= JUMP_REL_MIN and best_jump_index is not None:
        jregs = [_regime_at(best_jump_index, ax)
                 for ax in range(n_ax)]
        jregs = [r for r in jregs if r is not None]
        if jregs:
            jump_half = max(r[0] for r in jregs)
            jump_axes_ok = sum(1 for r in jregs if r[0] >= 0.8)
            jump_local = max(_local_score_at(best_jump_index, ax)
                             for ax in range(n_ax))
            d["jump_half_score"] = round(jump_half, 2)
            d["jump_axes_consistent"] = jump_axes_ok
            d["jump_half_index"] = best_jump_index
            d["jump_local_score"] = round(jump_local, 2)
            if (jump_half >= 2.0 and jump_axes_ok >= 2
                    and jump_local >= JUMP_LOCAL_MIN):
                fail = True

    if not fail:
        if regime_ok or best_rel_jump >= 4.0 or \
                (jump_half is not None and jump_half >= 0.5):
            d["skip"] = (
                "AMBIGUOUS_SPLICE_CANDIDATE: boundary break at "
                f"sample {c} with half_score={half_score:.2f} "
                f"(s_mv={s_mv:.2f}, s_z={s_z:.2f}, "
                f"rel_jump={best_rel_jump:.2f}, "
                f"local_score={best['score']:.2f}, "
                f"jump_local={jump_local:.2f}) — consistent with "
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
        "local_fail_ok": local_fail_ok,
        "traj_discontinuity_ok": traj_ok,
        "traj_jump_min": JUMP_REL_MIN,
        "violation": (
            f"STATISTICAL_SPLICE: boundary statistical break score "
            f"{best['score']:.2f} at sample {best['boundary']} on "
            f"axis {best['axis']} (d_mavd={best['d_mavd']:.2f}, "
            f"d_zcr={best['d_zcr']:.2f}, rel_jump="
            f"{best_rel_jump:.2f}@{best_jump_index}, "
            f"jump_local={jump_local:.2f})"
        ),
    })
    return False, conf, d


check_timestamp_integrity_v3 = m142.check_timestamp_integrity_v3


def _median_dt_s(imu_raw: Dict) -> Optional[float]:
    """Median positive timestamp delta in seconds, or None when the
    window does not carry usable timing evidence."""
    ts = imu_raw.get("timestamps_ns", []) or []
    diffs = []
    prev = None
    for t in ts:
        try:
            v = float(t)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(v):
            return None
        if prev is not None and v > prev:
            diffs.append((v - prev) * 1e-9)
        prev = v
    if len(diffs) < 8:
        return None
    diffs.sort()
    dt = diffs[len(diffs) // 2]
    return dt if dt > 0 and math.isfinite(dt) else None




def check_pointwise_spike_v4(imu_raw: Dict) -> Tuple[Optional[bool], int, Dict]:
    """
    Law pointwise_jerk (v1.4.4 / 6b.5): excursion-density-aware
    impulsive spike detection.

    Inherits the v3 rate-aware robust excursion detector verbatim
    (rolling median window 11, threshold max(3*sigma_MAD, 15.0 m/s^2),
    SPIKE_MAX_DURATION_S time cap, legacy 4-sample upper bound) and
    replaces the two-sample isolation check with a physically
    motivated temporal isolation requirement:

      * FLANK QUIET (FLANK_QUIET_S = 0.10 s each side): every sample
        in the time neighbourhood must remain below
        ISO_NEIGHBOR_FRAC * thr. A single-sample injected fault is
        temporally isolated; a genuine impact inside vigorous
        movement is embedded in a continuing excursion field.
      * SPACING GUARD (SPACING_GUARD_S = 0.10 s): no other excursion
        run on the same axis may overlap the guarded zone — two
        excursions closer than two impulse durations cannot be
        individually attributed.
      * DENSITY GATE (DENSE_COVERAGE = 0.30): when more than 30% of
        the window's samples exceed the excursion threshold, the
        excursion/baseline distinction is not measurable and the
        law returns NOT_ASSESSED instead of guessing.

    NOT_ASSESSED is reserved for windows where excursion density
    makes isolation unmeasurable; windows with sub-threshold
    density but non-isolated excursions keep v3 PASS semantics so
    injected faults are never silently excluded from the locked
    C1 denominator.
    """
    d = {"law": "Pointwise_Jerk",
         "equation": "isolated impulsive |a_i - rolling_median| > "
                     "robust threshold with 0.1 s flank-quiet and "
                     "spacing isolation",
         "implementation": "v1.4.4 excursion-density-aware robust "
                           "impulse detector"}

    accel = m14._as_columns(imu_raw, "accel")
    if len(accel) < 16:
        d["skip"] = "INSUFFICIENT_DATA"
        return None, 0, d

    dt_s = _median_dt_s(imu_raw)
    if dt_s is None:
        d["skip"] = "RATE_UNKNOWN: no usable timestamps_ns"
        d["result"] = "NOT_ASSESSED"
        return None, 0, d

    n_ax = min(3, len(accel[0]))
    SPIKE_FLOOR = 15.0
    SIGMA_MULT = 3.0
    MED_WIN = 11
    SPIKE_MAX_DURATION_S = 0.05
    MAX_SPIKE_RUN_LEGACY = 4
    ISO_NEIGHBOR_FRAC = 0.15
    FLANK_QUIET_S = 0.10
    SPACING_GUARD_S = 0.10
    DENSE_COVERAGE = 0.30

    max_run = min(MAX_SPIKE_RUN_LEGACY,
                  max(1, int(SPIKE_MAX_DURATION_S / dt_s)))
    implied_hz = 1.0 / dt_s
    flank_q = max(1, int(round(FLANK_QUIET_S / dt_s)))
    guard_g = max(1, int(round(SPACING_GUARD_S / dt_s)))

    worst = {"dev": 0.0, "axis": None, "index": None}
    total_spikes = 0
    n_excursions = 0
    n_isolated = 0
    n_unassessable = 0
    dense_axis = None
    max_coverage = 0.0
    max_runs_per_s = 0.0

    for ax in range(n_ax):
        xs = [float(row[ax]) for row in accel]
        med = m14._rolling_median(xs, MED_WIN)
        resid = [abs(xs[i] - med[i]) for i in range(len(xs))]
        sigma = m14._mad_sigma([xs[i] - xs[i - 1]
                                for i in range(1, len(xs))])
        thr = max(SIGMA_MULT * sigma, SPIKE_FLOOR)

        # Collect all excursion runs on this axis once.
        runs = []
        i = 0
        while i < len(resid):
            if resid[i] > thr:
                j = i
                while j < len(resid) and resid[j] > thr:
                    j += 1
                runs.append((i, j))
                i = j
            else:
                i += 1

        n_excursions += len(runs)
        coverage = len([r for r in resid if r > thr]) / len(resid)
        duration_s = (len(resid) - 1) * dt_s
        runs_per_s = len(runs) / duration_s if duration_s > 0 else 0.0
        if coverage > max_coverage:
            max_coverage = coverage
        if runs_per_s > max_runs_per_s:
            max_runs_per_s = runs_per_s

        for k, (i, j) in enumerate(runs):
            run = j - i
            peak = max(resid[i:j])
            # Temporal flank-quiet: every sample within +/- flank_q
            # of the run must stay below the isolation fraction.
            # Out-of-range samples count as quiet (same convention
            # as v3's missing-neighbour = 0.0).
            flank_ok = True
            for kx in range(max(0, i - flank_q), min(len(resid), j + flank_q)):
                if kx < i or kx >= j:
                    if resid[kx] >= ISO_NEIGHBOR_FRAC * thr:
                        flank_ok = False
                        break
            # Spacing guard: no OTHER excursion run may overlap the
            # guarded zone around this run.
            spacing_ok = True
            for m, (a, b) in enumerate(runs):
                if m == k:
                    continue
                if a < j + guard_g and b > i - guard_g:
                    spacing_ok = False
                    break
            isolated = (run <= max_run and flank_ok and spacing_ok)
            if run <= max_run and not isolated:
                n_unassessable += 1
            if isolated:
                n_isolated += 1
                total_spikes += run
                if peak > worst["dev"]:
                    worst = {"dev": peak, "axis": ax, "index": i}

    d.update({
        "spike_count": total_spikes,
        "worst_deviation_ms2": round(worst["dev"], 3),
        "worst_axis": worst["axis"],
        "worst_index": worst["index"],
        "threshold_floor_ms2": SPIKE_FLOOR,
        "median_dt_ms": round(dt_s * 1000.0, 3),
        "implied_hz": round(implied_hz, 2),
        "max_spike_run_samples": max_run,
        "max_spike_run_ms": round(max_run * dt_s * 1000.0, 1),
        "iso_neighbor_frac": ISO_NEIGHBOR_FRAC,
        "flank_quiet_ms": round(FLANK_QUIET_S * 1000.0, 1),
        "flank_quiet_samples": flank_q,
        "spacing_guard_ms": round(SPACING_GUARD_S * 1000.0, 1),
        "spacing_guard_samples": guard_g,
        "dense_coverage_threshold": DENSE_COVERAGE,
        "excursion_coverage": round(max_coverage, 4),
        "max_excursions_per_s": round(max_runs_per_s, 3),
        "n_excursions": n_excursions,
        "n_isolated_excursions": n_isolated,
        "n_unassessable_runs": n_unassessable,
    })

    if total_spikes > 0:
        conf = max(5, int(60 - min(total_spikes, 10) * 5))
        d["violation"] = (
            f"IMPULSIVE_SPIKE: {total_spikes} isolated sample(s) "
            f"deviate {worst['dev']:.2f} m/s^2 from local median on "
            f"axis {worst['axis']} at ~{implied_hz:.1f} Hz — "
            f"physically impossible for tissue"
        )
        return False, conf, d

    if (n_unassessable > 0
            and (max_coverage > DENSE_COVERAGE
                 or max_runs_per_s > 10.0)):
        d["skip"] = (
            "DENSE_EXCURSION_REGIME: excursion coverage "
            f"{max_coverage:.2f} / {max_runs_per_s:.1f} runs/s — "
            "isolation cannot be established; natural impacts and "
            "sensor faults are not separable at this density"
        )
        d["result"] = "NOT_ASSESSED"
        return None, 0, d

    d["result"] = "NO_IMPULSIVE_SPIKES"
    return True, 80, d


# pointwise_jerk is inherited byte-for-byte from the frozen 6B.4
# candidate — same function object, no reimplementation.
check_pointwise_spike_v3 = m142.check_pointwise_spike_v3



# ---------------------------------------------------------------------------
# Engine revision
# ---------------------------------------------------------------------------

class PhysicsEngineV144(m143.PhysicsEngineV143):
    """
    Detector revision 6B.7 (module detector_revision "6b.5").

    Same certify() contract and scoring_version-2 semantics as
    PhysicsEngineV143, with check_pointwise_spike_v4 and
    check_intra_window_splice_v5 replacing their predecessors. All
    other laws are inherited unchanged.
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
            cont_passed, cont_conf, cont_d = m142.base.check_continuity(
                imu_raw, self._last_terminal_state)
            results["inter_window_continuity"] = (cont_passed, cont_conf, cont_d)

        if imu_raw and emg_raw:
            results["newton_second_law"] = _safe(
                "newton", m142.base.check_newton, imu_raw, emg_raw)
        else:
            results["newton_second_law"] = (None, 0, {
                "law": "Newton_Second_Law", "skip": "MISSING_IMU_OR_EMG",
                "required": ["imu_raw", "emg_raw"]})

        if imu_raw:
            results["resonance_frequency"] = _safe(
                "resonance", m142.base.check_resonance, imu_raw, segment)
            results["rigid_body_kinematics"] = _safe(
                "rigid_body", m142.base.check_rigid_body, imu_raw)
            results["jerk_bounds"] = _safe(
                "jerk", m142.base.check_jerk, imu_raw, segment)
            _jrms = results["jerk_bounds"][2].get("rms_jerk_normalized_ms3")
            if _jrms is not None:
                self._session_jerk_rms.append(_jrms)
            results["imu_internal_consistency"] = _safe(
                "consistency", m142.base.check_imu_consistency, imu_raw)
            results["cross_axis_cohesion"] = _safe(
                "cohesion", m142.base.check_cross_axis_cohesion, imu_raw)
            results["pointwise_jerk"] = _safe(
                "pointwise_jerk", check_pointwise_spike_v4, imu_raw)
            results["spectral_flatness"] = _safe(
                "spectral_flatness", m142.base.check_spectral_flatness, imu_raw)
            results["temporal_autocorrelation"] = _safe(
                "autocorrelation", m142.base.check_autocorrelation, imu_raw)
            results["sensor_freeze"] = _safe(
                "sensor_freeze", m142.m14.check_sensor_freeze_v2, imu_raw)
            results["powerline_interference"] = _safe(
                "powerline_interference",
                m142.base.check_powerline_interference, imu_raw)
            results["intra_window_splice"] = _safe(
                "intra_window_splice", check_intra_window_splice_v5,
                imu_raw)
            results["step_discontinuity"] = _safe(
                "step_discontinuity", m142.m14.check_step_discontinuity_v2, imu_raw)
            _ts_ctx = dict(imu_raw)
            _prev = self._last_terminal_state
            if _prev and _prev.get("timestamp_ns") is not None:
                _ts_ctx["_session_prev_ts_ns"] = _prev["timestamp_ns"]
            results["timestamp_integrity"] = _safe(
                "timestamp_integrity", check_timestamp_integrity_v3,
                _ts_ctx)
            results["innovation_kurtosis"] = _safe(
                "innovation_kurtosis", m142.base.check_innovation_kurtosis, imu_raw)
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
                "bcg", m142.base.check_bcg, imu_raw, ppg_cert)
        else:
            results["ballistocardiography"] = (None, 0, {
                "law": "Ballistocardiography",
                "skip": "MISSING_IMU_OR_PPG_CERT",
                "required": ["imu_raw", "ppg_cert"]})
        if emg_cert and thermal_cert:
            results["joule_heating"] = _safe(
                "joule", m142.base.check_joule, emg_cert, thermal_cert)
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

        # ---- evidence-coverage gate (inherited from 6b.1) ----
        assessed_set = {k for k, (ok, _, _) in results.items()
                        if ok is not None}
        core_missing = sorted(CORE_EVIDENCE_LAWS - assessed_set
                              & set(results.keys()))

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
                "forearm_I_kgm2":       m142.base.FOREARM_MOMENT_OF_INERTIA,
                "forearm_K_Nm_rad":     m142.base.FOREARM_NEUROMUSCULAR_STIFF,
                "forearm_resonance_hz": round(m142.base.FOREARM_RESONANCE_HZ, 3),
                "tremor_band_hz":       list(m142.base.SEGMENT_PARAMS["forearm"][2:]),
                "emg_delay_ms":         m142.base.EMG_ACCEL_DELAY_MS,
                "jerk_max_ms3":         m142.base.JERK_MAX_MS3,
                "muscle_thermal_eff":   m142.base.MUSCLE_THERMAL_EFFICIENCY,
            },
            "device_id":    device_id,
            "session_id":   session_id,
            "tool":         "s2s_physics_v1_4_3",
            "numpy_enabled": _NP,
            "issued_at_ns": __import__("time").time_ns(),
        }
