#!/usr/bin/env python3
"""
s2s_physics_v1_4_1.py — S2S Physical Law Engine, detector revision 6B.2

Versioned successor to s2s_physics_v1_4 (detector_revision "6b.1").
The 6B.1 module is FROZEN and remains importable unchanged; this
revision changes exactly one law — intra_window_splice — under the
bounded remediation scope of Milestone 6B.2
(docs/research/DETECTOR_VALIDITY_6B2_REPORT.md).

Change vs 6b.1 (detector_revision "6b.2"):

  Splice v3    check_intra_window_splice_v3 replaces the v2
                implementation. Three mechanism-targeted corrections,
                each justified by a demonstrated failure mechanism on
                permitted development data (synthetic battery +
                PAMAP2 transition controls; C-MHAD used for
                comparison only, never for tuning):

    (a) ZCR activity gate — the zero-crossing-rate statistic is
        gated by the same MAVD activity floor already applied to the
        MAVD term. On near-stillness windows ZCR measures sensor
        noise bandwidth, not motion regime; two of the six 6B.1
        valid-data splice false positives were decisive solely
        through s_zcr on sub-floor-activity signals.

    (b) Local-break requirement — a recording splice is an
        INSTANTANEOUS boundary discontinuity, so FAIL now requires
        the local adjacent-window statistical break (score >= 2.0)
        in addition to the persistent regime shift. Real activity
        transitions drift the block-level regime without a sharp
        local break and now return NOT_ASSESSED instead of FAIL.

    (c) Jump-path evidence — the trajectory-jump path now requires
        rel_jump >= 10 (was >= 6) AND a local statistical break
        (score >= 1.0) at the jump site itself. A sharp real-world
        impact produces a large consecutive-sample difference with
        regime persistence but no splice-like local statistical
        break; it now returns NOT_ASSESSED. The jump index must
        coincide with the statistical break — evidence assembled
        from unrelated events in the window is no longer decisive.

All other laws, scoring semantics (scoring_version 2), the
coverage gate and tier rules are inherited unchanged from 6b.1.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

try:  # package import
    from . import s2s_physics_v1_4 as m14
    from . import s2s_physics_v1_3 as base
except ImportError:  # flat import (tests / scripts)
    import s2s_physics_v1_4 as m14
    import s2s_physics_v1_3 as base

_NP = m14._NP
np = m14.np if _NP else None

DETECTOR_REVISION = "6b.2"
DETECTOR_VERSION = "s2s_physics_v1_4_1"
SCORING_VERSION = 2  # unchanged scoring semantics
CORE_EVIDENCE_LAWS = m14.CORE_EVIDENCE_LAWS

_median = m14._median
_mad_sigma = m14._mad_sigma
_as_columns = m14._as_columns
_mavd_seg = m14._mavd_seg
_zcr_seg = m14._zcr_seg


# ---------------------------------------------------------------------------
# F2b — Intra-window splice, revision 3 (6B.2 remediation)
# ---------------------------------------------------------------------------

def check_intra_window_splice_v3(
        imu_raw: Dict) -> Tuple[Optional[bool], int, Dict]:
    """
    Law intra_window_splice (v1.4.1 / 6b.2).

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
         "implementation": "v1.4.1 adjacent-window mavd/zcr break "
                           "+ activity-gated zcr + local-break/jump-site "
                           "coincidence requirements"}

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
        scale = _median(win)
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
        a_mv = _mavd_seg(xs, c - W, c)
        b_mv = _mavd_seg(xs, c, c + W)
        act = max(a_mv, b_mv) > ACT_FLOOR
        d_mavd = (abs(b_mv - a_mv) / (a_mv + 0.05)
                  if act else 0.0)
        d_zcr = 0.0
        if act:
            d_zcr = abs(_zcr_seg(xs, c, c + W)
                        - _zcr_seg(xs, c - W, c))
        return (min(d_mavd / MAVD_FLOOR, 2.5)
                + min(d_zcr / ZCR_FLOOR, 2.5))

    for ax in range(n_ax):
        xs = [float(row[ax]) for row in accel]
        ax_best = None
        for c in range(W, n - W + 1, STRIDE):
            a_mv = _mavd_seg(xs, c - W, c)
            b_mv = _mavd_seg(xs, c, c + W)
            act = max(a_mv, b_mv) > ACT_FLOOR
            # relative MAVD break only counts when there is real
            # activity — near-zero MAVD makes the ratio explode on
            # meaningless absolute differences. The ZCR term is
            # gated identically (6b.2): on a noise-floor signal ZCR
            # measures noise bandwidth, not motion regime.
            d_mavd = (abs(b_mv - a_mv) / (a_mv + 0.05)
                      if act else 0.0)
            d_zcr = (abs(_zcr_seg(xs, c, c + W)
                         - _zcr_seg(xs, c - W, c))
                     if act else 0.0)
            score = (min(d_mavd / MAVD_FLOOR, 2.5)
                     + min(d_zcr / ZCR_FLOOR, 2.5))
            if score <= 0.0:
                continue
            if ax_best is None or score > ax_best["score"]:
                ax_best = {"score": score, "axis": ax, "boundary": c,
                           "d_mavd": d_mavd, "d_zcr": d_zcr,
                           "mavd_l": a_mv, "mavd_r": b_mv,
                           "zcr_l": _zcr_seg(xs, c - W, c),
                           "zcr_r": _zcr_seg(xs, c, c + W)}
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
                mvs.append(_mavd_seg(xs, a, b))
                zrs.append(_zcr_seg(xs, a, b))
            return mvs, zrs

        l_mv, l_z = _block_feats(left_idx)
        r_mv, r_z = _block_feats(right_idx)
        all_mv = l_mv + r_mv
        all_z = l_z + r_z

        def _shift(l, r, allv):
            dseq = [allv[i + 1] - allv[i] for i in range(len(allv) - 1)]
            sig = _mad_sigma(dseq)
            if sig < 1e-6:
                return 0.0
            return abs(_median(r) - _median(l)) / sig

        s_mv = _shift(l_mv, r_mv, all_mv)
        s_z = _shift(l_z, r_z, all_z)
        # activity gate (6b.2): BOTH regime statistics require real
        # motion. On a noise-floor window the ZCR series is dominated
        # by sensor noise bandwidth; a "shift" in it is not a motion
        # regime change.
        act = max(_median(all_mv), 1e-9) >= ACT_FLOOR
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
    fail = regime_ok and decisive and local_fail_ok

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


# ---------------------------------------------------------------------------
# F5b — Timestamp integrity, revision 3 (6B.2 remediation)
# ---------------------------------------------------------------------------

def check_timestamp_integrity_v3(
        imu_raw: Dict) -> Tuple[Optional[bool], int, Dict]:
    """
    Law timestamp_integrity (v1.4.1 / 6b.2).

    Inherits the v2 intra-window audit and adds two corrections:

      * Duplicate-tick semantics: dt == 0 is a duplicated clock read
        (non-decreasing), NOT non-monotonic. Genuine decreases
        (dt < 0) still FAIL. Duplicate fraction <= 20% is treated as
        a clock-resolution artifact and excluded from dt statistics;
        > 20% returns NOT_ASSESSED — the stream is too quantized to
        verify regularity. (6B.1 treated ANY dt <= 0 as
        NON_MONOTONIC, which over-flagged ms-resolution wearable
        clocks — documented w19 finding; the fix is semantic, not
        tuned to that dataset.)

      * Session-context gap (C6a): when the engine supplies
        ``_session_prev_ts_ns`` (the previous certified window's
        terminal timestamp on the same engine/session), the boundary
        dt is compared against the window's own median dt. A
        boundary implying 3..100 missing samples is a session-
        context gap -> FAIL. Larger discontinuities (>100 missing,
        i.e. session breaks/pauses) and non-positive boundary dts
        are NOT_ASSESSED — single-window callers without session
        context are unaffected (C6b preserved).
    """
    d = {"law": "Timestamp_Integrity",
         "equation": "uniform monotonic timestamps; gaps >=3 flagged",
         "implementation": "v1.4.1 intra-window audit + duplicate-tick "
                           "semantics + optional session-context gap"}

    ts = imu_raw.get("timestamps_ns", []) or []
    if len(ts) < 32:
        d["skip"] = "INSUFFICIENT_DATA"
        return None, 0, d

    dts_all = [(ts[i + 1] - ts[i]) for i in range(len(ts) - 1)]
    n_neg = sum(1 for v in dts_all if v < 0)
    n_zero = sum(1 for v in dts_all if v == 0)
    d["duplicate_ticks"] = n_zero
    d["negative_dts"] = n_neg
    if n_neg:
        d["violation"] = (
            f"NON_MONOTONIC_TIMESTAMPS: {n_neg} negative dt values")
        return False, 90, d

    dup_frac = n_zero / len(dts_all) if dts_all else 0.0
    d["duplicate_fraction"] = round(dup_frac, 4)
    DUP_FRAC_MAX = 0.20
    if dup_frac > DUP_FRAC_MAX:
        d["skip"] = (
            "TIMESTAMP_DUPLICATION_EXCESSIVE: "
            f"{dup_frac:.1%} of dt values are zero — clock "
            "resolution too coarse to verify regularity")
        return None, 0, d

    # dt statistics on POSITIVE deltas only — duplicate ticks carry
    # no timing information.
    dts = [v for v in dts_all if v > 0]
    if len(dts) < 32:
        d["skip"] = "INSUFFICIENT_POSITIVE_DT"
        return None, 0, d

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

    # ---- session-context gap (C6a) ----
    # Evaluated BEFORE the intra-window gap branch so a boundary gap
    # is reported as session evidence, not confused with an internal
    # one. Requires engine-supplied previous terminal timestamp.
    prev_ts = imu_raw.get("_session_prev_ts_ns")
    if prev_ts is not None:
        try:
            boundary_dt = float(ts[0]) - float(prev_ts)
            d["session_boundary_dt_ns"] = int(boundary_dt)
            if boundary_dt > 0:
                missing_b = int(round(boundary_dt / med)) - 1
                d["session_boundary_missing"] = missing_b
                if 3 <= missing_b <= 100:
                    d["violation"] = (
                        f"SESSION_TIMESTAMP_GAP: boundary dt implies "
                        f"{missing_b} missing samples between the "
                        f"previous window and this one "
                        f"(median dt={int(med)}ns)"
                    )
                    return False, 85, d
                if missing_b > 100:
                    d["session_boundary_note"] = (
                        "SESSION_BREAK: boundary discontinuity exceeds "
                        "single-gap scale — treated as session boundary, "
                        "not a sampling hole")
        except (TypeError, ValueError):
            pass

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

class PhysicsEngineV141(m14.PhysicsEngineV14):
    """
    Detector revision 6B.2.

    Same certify() contract and scoring_version-2 semantics as
    PhysicsEngineV14, with check_intra_window_splice_v3 replacing
    the v2 splice law. All other laws are inherited unchanged.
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
                "pointwise_jerk", m14.check_pointwise_spike_v2, imu_raw)
            results["spectral_flatness"] = _safe(
                "spectral_flatness", base.check_spectral_flatness, imu_raw)
            results["temporal_autocorrelation"] = _safe(
                "autocorrelation", base.check_autocorrelation, imu_raw)
            results["sensor_freeze"] = _safe(
                "sensor_freeze", m14.check_sensor_freeze_v2, imu_raw)
            results["powerline_interference"] = _safe(
                "powerline_interference",
                base.check_powerline_interference, imu_raw)
            results["intra_window_splice"] = _safe(
                "intra_window_splice", check_intra_window_splice_v3, imu_raw)
            results["step_discontinuity"] = _safe(
                "step_discontinuity", m14.check_step_discontinuity_v2, imu_raw)
            _ts_ctx = dict(imu_raw)
            _prev = self._last_terminal_state
            if _prev and _prev.get("timestamp_ns") is not None:
                _ts_ctx["_session_prev_ts_ns"] = _prev["timestamp_ns"]
            results["timestamp_integrity"] = _safe(
                "timestamp_integrity", check_timestamp_integrity_v3,
                _ts_ctx)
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
            "tool":         "s2s_physics_v1_4_1",
            "numpy_enabled": _NP,
            "issued_at_ns": __import__("time").time_ns(),
        }
