"""Six-dimension evidence assessment for 3G.1.

Each function returns a passport `dimension(...)` entry. Statuses follow
the plan: PASS / WARNING / REJECTED / NOT_ASSESSED. NOT_ASSESSED is never
converted to PASS. Physical validity is derived strictly from the current
engine's law-level tri-state output.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from experiments.cross_embodiment.milestone_3g import pamap2, passport, \
    spec, temporal_audit

LOW_CONFIDENCE_THRESHOLD = 60  # law PASS below this confidence -> WARNING


def dim_provenance(sd, dev: str, s: int, e: int) -> Dict[str, Any]:
    return passport.dimension(
        "PASS", "segment",
        {"artifact": sd.path, "sha256": sd.sha256,
         "adapter": "milestone_3g.pamap2",
         "adapter_version": spec.SPEC_VERSION,
         "units_provenance": spec.UNITS_PROVENANCE["source"]},
        evidence_refs=["source:sha256", "spec:column_map",
                       "spec:units_provenance"])


def dim_temporal(sd, dev: str, s: int, e: int) -> Dict[str, Any]:
    """Temporal integrity from the FULL interval distribution.

    Phase 2: every inter-sample interval is inspected — an isolated
    long gap, duplicate or reversed timestamp can no longer hide
    behind a ~10 ms median. Source-row provenance is included when
    available so dropped rows inside the window are visible.
    """
    ts = sd.timestamps_s[s:e]
    src_info = pamap2.window_source_rows(sd, s, e)
    audit = temporal_audit.assess_window_temporal(ts, src_info)
    return passport.dimension(
        audit["status"], "segment",
        {**audit["details"],
         "reasons": audit["reasons"],
         "assessment_version": "phase2.interval_audit",
         "stream_audit_inherited": sd.timestamp_audit},
        inherited_from="stream:timestamp_audit",
        evidence_refs=["ts:window_all_intervals",
                       "ts:source_row_provenance",
                       "audit:merged_100hz_caveat"])


def dim_physical(engine_result: Optional[Dict[str, Any]],
                 nan_in_window: bool) -> Dict[str, Any]:
    """Physical validity from law-level tri-state (never collapsed to a
    score for gating; engine tier retained as reference detail)."""
    if nan_in_window:
        return passport.dimension(
            "NOT_ASSESSED", "segment",
            {"reason": "INVALID_INPUT_PRESENT",
             "detail": "NaN in accel/gyro window; engine not run"},
            evidence_refs=["input:nan_check"])
    if engine_result is None:
        return passport.dimension(
            "NOT_ASSESSED", "segment",
            {"reason": "ENGINE_NOT_RUN"}, evidence_refs=[])

    statuses = engine_result.get("law_statuses", {})
    assessed = {k: v for k, v in statuses.items() if v != "NOT_ASSESSED"}
    failed = [k for k, v in assessed.items() if v == "FAIL"]
    low_conf_pass = []
    for k, v in assessed.items():
        if v == "PASS":
            det = engine_result.get("law_details", {}).get(k, {})
            conf = det.get("confidence")
            if conf is not None and conf < LOW_CONFIDENCE_THRESHOLD:
                low_conf_pass.append(k)

    if not assessed:
        status = "NOT_ASSESSED"
    elif failed:
        status = "REJECTED"
    elif low_conf_pass:
        status = "WARNING"
    else:
        status = "PASS"

    not_assessed = sorted(k for k, v in statuses.items()
                          if v == "NOT_ASSESSED")
    skip_reasons = {}
    for k in not_assessed:
        det = engine_result.get("law_details", {}).get(k, {})
        skip = det.get("skip") or det.get("required") or "unspecified"
        skip_reasons[k] = skip

    return passport.dimension(
        status, "segment",
        {
            "n_laws_assessed": len(assessed),
            "n_laws_failed": len(failed),
            "laws_failed": sorted(failed),
            "low_confidence_passes": sorted(low_conf_pass),
            "laws_not_assessed": not_assessed,
            "not_assessed_reasons": skip_reasons,
            "engine_tier_reference": engine_result.get("tier"),
            "engine_score_reference": engine_result.get(
                "physical_law_score"),
            "assessment_status_reference": engine_result.get(
                "assessment_status"),
        },
        evidence_refs=["engine:law_statuses", "engine:law_details"])


def dim_semantic(act: Dict[str, Any]) -> Dict[str, Any]:
    aid = act["activity_id"]
    mapped = spec.ACTIVITY_MAP.get(aid)
    if aid == spec.ACTIVITY_ID_NONE:
        status, detail = "NOT_ASSESSED", "UNLABELED_ACTIVITY_ID_0"
    else:
        status = "WARNING"
        detail = ("PROTOCOL_LABEL_UNVERIFIED"
                  + ("" if mapped else ":UNMAPPED_ACTIVITY_ID"))
    return passport.dimension(
        status, "segment",
        {"activity_id": aid,
         "activity_name_mapped": mapped,
         "activity_purity": act["activity_purity"],
         "n_distinct_activity_ids": act["n_distinct_activity_ids"],
         "label_provenance": "experimenter GUI labeling during protocol "
                             "(documented); boundaries = activityID "
                             "transitions; not independently verified",
         "reason": detail},
        evidence_refs=["label:activity_id_col1"])


def dim_compositional(sd) -> Dict[str, Any]:
    """PAMAP2 provides session ordering + activity boundaries only.
    Preconditions/end-conditions/object-state/contact evidence absent."""
    return passport.dimension(
        "WARNING", "segment",
        {
            "level1_measurement_continuity": "ASSESSED_VIA_TEMPORAL",
            "level2_temporal_sequence": "SUPPORTED_SESSION_ORDERED",
            "level3_action_segment_composability":
                "PARTIAL_ACTIVITY_BOUNDARIES_ONLY",
            "level4_cross_embodiment_correspondence": "NOT_ASSESSED",
            "transition_edge_support": "NOT_ASSESSED",
            "missing": ["preconditions", "end_conditions", "object_state",
                        "contact_mode", "phase_labels", "outcome"],
            "reason": "ordering and activityID boundaries exist; "
                      "composition context does not",
        },
        evidence_refs=["seq:session_order", "label:activity_boundaries"])


def dim_uncertainty(sd, dev: str, nan_counts: Dict[str, int],
                    engine_result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    missing_laws = []
    degraded = []
    if engine_result is not None:
        missing_laws = sorted(
            k for k, v in engine_result.get("law_statuses", {}).items()
            if v == "NOT_ASSESSED")
    unassessed_modalities = ["acc6g", "mag", "temp", "orientation",
                             "hr_session"]
    degraded.append("merged_timestamps_per_device_rates_approx")
    if any(v for v in nan_counts.values()):
        degraded.append("nan_values_in_device_block")
    details = {
        "missing_information": {
            "laws_not_assessed": missing_laws,
            "modalities_present_but_unassessed": unassessed_modalities,
            "companion_modalities_absent": ["emg", "ppg", "thermal"],
        },
        "degraded": degraded,
        "nan_counts_device_block": nan_counts,
        "bounded_uncertainty": {
            "timestamp_association": "merged 100 Hz timeline; per-IMU "
                                     "real rates differ <0.4%",
            "derived_vs_raw": "all engine inputs are raw recorded "
                              "channels; no derived signals used",
        },
        "excluded_reasons": [],
    }
    status = "WARNING" if (missing_laws or degraded) else "PASS"
    return passport.dimension(
        status, "segment", details,
        evidence_refs=["audit:completeness", "engine:law_statuses"])
