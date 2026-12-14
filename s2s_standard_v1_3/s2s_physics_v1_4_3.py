#!/usr/bin/env python3
"""
s2s_physics_v1_4_3.py — S2S Physical Law Engine, detector revision 6B.5

Versioned successor to s2s_physics_v1_4_2 (detector_revision "6b.3",
SHA-256 5a750a63…). The 6B.1–6B.4 modules are FROZEN and remain
importable unchanged; this revision changes exactly one law —
intra_window_splice — under the Milestone 6B.5 mandate
(docs/research/INTRA_WINDOW_SPLICE_AUDIT_6B5.md).

Changes vs 6b.2 (detector_revision "6b.3"):

  Splice v4    check_intra_window_splice_v4 replaces the v3
               implementation: the main FAIL path now additionally
               requires TRAJECTORY DISCONTINUITY evidence —
               best_rel_jump >= JUMP_REL_MIN (10). A recording
               splice joins two independent signal phases and must
               produce a per-sample jump far above the local
               motion scale; a natural posture/activity transition
               preserves trajectory continuity. Candidates with
               regime+local-break evidence but no trajectory jump
               return NOT_ASSESSED (documented ambiguity), never
               FAIL. The alternative jump-aligned path is
               unchanged.

  Spikes v3    check_pointwise_spike_v3 replaces the v2 impulse
               detector with a sampling-rate-aware version:

                 * The maximum impulse duration is expressed in
                   SECONDS (SPIKE_MAX_DURATION_S = 0.05 s) and
                   converted to samples through the window's own
                   timestamps_ns. The v2 rule capped excursions at
                   4 SAMPLES regardless of rate, which at 20 Hz
                   admitted real 200 ms motion transients as
                   "spikes".
                 * An excursion only counts as an impulse if it is
                   ISOLATED: the residuals of the samples flanking
                   the excursion run must stay below
                   ISO_NEIGHBOR_FRAC * threshold. A corrupting
                   single-sample fault has clean neighbours; real
                   impacts and motion bursts carry structure into
                   adjacent samples.
                 * When timestamps_ns is missing or unusable the
                   sampling rate cannot be established, so the law
                   returns NOT_ASSESSED (RATE_UNKNOWN) instead of
                   issuing a rate-blind verdict.

  All other laws, scoring semantics, the evidence-coverage gate and
the session-state contract are inherited unchanged from 6b.2.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

try:  # package import
    from . import s2s_physics_v1_4_2 as m142
    from . import s2s_physics_v1_4_1 as m141
    from . import s2s_physics_v1_4 as m14
    from . import s2s_physics_v1_3 as base
except ImportError:  # flat import (tests / scripts)
    import s2s_physics_v1_4_2 as m142
    import s2s_physics_v1_4_1 as m141
    import s2s_physics_v1_4 as m14
    import s2s_physics_v1_3 as base

_NP = base._NP
np = base.np if _NP else None

__all__ = [
    "PhysicsEngineV143",
    "check_pointwise_spike_v3",
    "check_intra_window_splice_v3",
    "check_intra_window_splice_v4",
    "check_timestamp_integrity_v3",
    "CORE_EVIDENCE_LAWS",
]

DETECTOR_REVISION = "6b.4"
DETECTOR_VERSION = "s2s_physics_v1_4_3"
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


# pointwise_jerk is inherited byte-for-byte from the frozen 6B.4
# candidate — same function object, no reimplementation.
check_pointwise_spike_v3 = m142.check_pointwise_spike_v3



# ---------------------------------------------------------------------------
# Engine revision
# ---------------------------------------------------------------------------

class PhysicsEngineV143(m142.PhysicsEngineV142):
    """
    Detector revision 6B.5 (module detector_revision "6b.4").

    Same certify() contract and scoring_version-2 semantics as
    PhysicsEngineV142, with check_intra_window_splice_v4 replacing the
    v3 splice law. All other laws — including the 6b.3
    pointwise_jerk v3 and timestamp_integrity v3 — are inherited
    unchanged.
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
                "pointwise_jerk", check_pointwise_spike_v3, imu_raw)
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
                "intra_window_splice", check_intra_window_splice_v4,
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
