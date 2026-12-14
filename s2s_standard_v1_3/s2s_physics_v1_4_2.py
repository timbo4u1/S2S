#!/usr/bin/env python3
"""
s2s_physics_v1_4_2.py — S2S Physical Law Engine, detector revision 6B.4

Versioned successor to s2s_physics_v1_4_1 (detector_revision "6b.2",
SHA-256 9f2465e8…). The 6B.1/6B.2 modules are FROZEN and remain
importable unchanged; this revision changes exactly one law —
pointwise_jerk — under the Milestone 6B.4 mandate
(docs/research/POINTWISE_JERK_RATE_AUDIT_6B4.md).

Changes vs 6b.2 (detector_revision "6b.3"):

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
    from . import s2s_physics_v1_4_1 as m141
    from . import s2s_physics_v1_4 as m14
    from . import s2s_physics_v1_3 as base
except ImportError:  # flat import (tests / scripts)
    import s2s_physics_v1_4_1 as m141
    import s2s_physics_v1_4 as m14
    import s2s_physics_v1_3 as base

_NP = base._NP
np = base.np if _NP else None

__all__ = [
    "PhysicsEngineV142",
    "check_pointwise_spike_v3",
    "check_intra_window_splice_v3",
    "check_timestamp_integrity_v3",
    "CORE_EVIDENCE_LAWS",
]

DETECTOR_REVISION = "6b.3"
DETECTOR_VERSION = "s2s_physics_v1_4_2"
SCORING_VERSION = 2  # unchanged scoring semantics
CORE_EVIDENCE_LAWS = m141.CORE_EVIDENCE_LAWS

# Re-export the frozen 6b.2 laws so callers can reach every law
# implementation through this module without silent reimplementation.
check_intra_window_splice_v3 = m141.check_intra_window_splice_v3
check_timestamp_integrity_v3 = m141.check_timestamp_integrity_v3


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


def check_pointwise_spike_v3(imu_raw: Dict) -> Tuple[Optional[bool], int, Dict]:
    """
    Law pointwise_jerk (v1.4.2 / 6b.3 implementation): rate-aware
    impulsive spike detection.

    Inherits the v2 robust median/MAD excursion detector verbatim
    (rolling median window 11, threshold max(3*sigma_MAD, 15.0 m/s²),
    SPIKE_FLOOR unchanged) and adds two physically motivated
    constraints demonstrated necessary by the 6B.3 WISDM holdout:

      1. TIME-CAPPED RUN: an impulse cannot exceed
         SPIKE_MAX_DURATION_S seconds. The cap is applied in the
         time domain via the window's own timestamps, so the same
         physical event is judged identically at 20 Hz and 200 Hz.
         Legacy sample cap (4) is retained as an upper bound so
         behaviour at >=80 Hz is unchanged.

      2. ISOLATION: the samples immediately flanking an excursion
         run must have residuals below ISO_NEIGHBOR_FRAC * thr.
         Injected single-sample faults are temporally isolated;
         genuine impacts and motion bursts are not.

    If timestamps_ns is absent or degenerate the sampling rate is
    unknown and the law returns NOT_ASSESSED — it never issues a
    rate-blind FAIL.
    """
    d = {"law": "Pointwise_Jerk",
         "equation": "isolated impulsive |a_i - rolling_median| > "
                     "robust threshold, duration-capped in seconds",
         "implementation": "v1.4.2 rate-aware robust impulse detector"}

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
    SPIKE_FLOOR = 15.0      # m/s^2 — unchanged from v2 (physical floor)
    SIGMA_MULT = 3.0        # unchanged from v2
    MED_WIN = 11            # unchanged from v2
    SPIKE_MAX_DURATION_S = 0.05   # physical impulse duration bound
    MAX_SPIKE_RUN_LEGACY = 4      # v2 sample cap, kept as upper bound
    ISO_NEIGHBOR_FRAC = 0.15      # flank residuals < frac*thr

    max_run = min(MAX_SPIKE_RUN_LEGACY,
                  max(1, int(SPIKE_MAX_DURATION_S / dt_s)))
    implied_hz = 1.0 / dt_s

    worst = {"dev": 0.0, "axis": None, "index": None}
    total_spikes = 0
    n_excursions = 0
    n_isolated = 0

    for ax in range(n_ax):
        xs = [float(row[ax]) for row in accel]
        med = m14._rolling_median(xs, MED_WIN)
        resid = [abs(xs[i] - med[i]) for i in range(len(xs))]
        sigma = m14._mad_sigma([xs[i] - xs[i - 1]
                                for i in range(1, len(xs))])
        thr = max(SIGMA_MULT * sigma, SPIKE_FLOOR)

        i = 0
        while i < len(resid):
            if resid[i] > thr:
                j = i
                while j < len(resid) and resid[j] > thr:
                    j += 1
                run = j - i
                n_excursions += 1
                peak = max(resid[i:j])
                left = resid[i - 1] if i > 0 else 0.0
                right = resid[j] if j < len(resid) else 0.0
                isolated = (left < ISO_NEIGHBOR_FRAC * thr
                            and right < ISO_NEIGHBOR_FRAC * thr)
                if run <= max_run and isolated:
                    n_isolated += 1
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
        "median_dt_ms": round(dt_s * 1000.0, 3),
        "implied_hz": round(implied_hz, 2),
        "max_spike_run_samples": max_run,
        "max_spike_run_ms": round(max_run * dt_s * 1000.0, 1),
        "iso_neighbor_frac": ISO_NEIGHBOR_FRAC,
        "n_excursions": n_excursions,
        "n_isolated_excursions": n_isolated,
    })

    if total_spikes == 0:
        conf = 80
        d["result"] = "NO_IMPULSIVE_SPIKES"
        return True, conf, d

    conf = max(5, int(60 - min(total_spikes, 10) * 5))
    d["violation"] = (
        f"IMPULSIVE_SPIKE: {total_spikes} isolated sample(s) deviate "
        f"{worst['dev']:.2f} m/s^2 from local median on axis "
        f"{worst['axis']} at ~{implied_hz:.1f} Hz — physically "
        f"impossible for tissue"
    )
    return False, conf, d


# ---------------------------------------------------------------------------
# Engine revision
# ---------------------------------------------------------------------------

class PhysicsEngineV142(m141.PhysicsEngineV141):
    """
    Detector revision 6B.4 (module detector_revision "6b.3").

    Same certify() contract and scoring_version-2 semantics as
    PhysicsEngineV141, with check_pointwise_spike_v3 replacing the
    v2 pointwise_jerk law. All other laws — including the 6b.2
    intra_window_splice v3 and timestamp_integrity v3 — are
    inherited unchanged.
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
                "pointwise_jerk", check_pointwise_spike_v3, imu_raw)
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
                "intra_window_splice", m141.check_intra_window_splice_v3,
                imu_raw)
            results["step_discontinuity"] = _safe(
                "step_discontinuity", m14.check_step_discontinuity_v2, imu_raw)
            _ts_ctx = dict(imu_raw)
            _prev = self._last_terminal_state
            if _prev and _prev.get("timestamp_ns") is not None:
                _ts_ctx["_session_prev_ts_ns"] = _prev["timestamp_ns"]
            results["timestamp_integrity"] = _safe(
                "timestamp_integrity", m141.check_timestamp_integrity_v3,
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
            "tool":         "s2s_physics_v1_4_2",
            "numpy_enabled": _NP,
            "issued_at_ns": __import__("time").time_ns(),
        }
