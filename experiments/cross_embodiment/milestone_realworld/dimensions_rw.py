"""Six-dimension evidence assessment for RealWorld HAR streams.

Mirrors milestone_3g/dimensions.py logic exactly; dataset-specific
provenance text and modality lists only. Statuses follow the same
vocabulary: PASS / WARNING / REJECTED / NOT_ASSESSED.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from experiments.cross_embodiment.milestone_realworld import (
    passport_rw as passport, realworld,
    spec_rw as spec, temporal_audit_rw as temporal_audit)

LOW_CONFIDENCE_THRESHOLD = 60


def dim_provenance(sd: realworld.StreamData, dev: str,
                   s: int, e: int) -> Dict[str, Any]:
    return passport.dimension(
        "PASS", "segment",
        {"artifact": sd.artifact, "sha256": sd.sha256,
         "container_zip": sd.zip_artifact,
         "container_member": sd.zip_member,
         "adapter": "milestone_realworld.realworld",
         "adapter_version": spec.SPEC_VERSION,
         "units_provenance": spec.UNITS_PROVENANCE["source"]},
        evidence_refs=["source:sha256", "spec:csv_map",
                       "spec:units_provenance"])


def dim_temporal(sd: realworld.StreamData, dev: str, s: int,
                 e: int) -> Dict[str, Any]:
    ts = sd.timestamps_s[s:e]
    src_info = realworld.window_source_rows(sd, s, e)
    audit = temporal_audit.assess_window_temporal(ts, src_info)
    return passport.dimension(
        audit["status"], "segment",
        {**audit["details"],
         "reasons": audit["reasons"],
         "assessment_version": "phase2.interval_audit",
         "stream_audit_inherited": sd.timestamp_audit},
        inherited_from="stream:timestamp_audit",
        evidence_refs=["ts:window_all_intervals",
                       "ts:source_row_provenance"])


def dim_physical(engine_result: Optional[Dict[str, Any]],
                 nan_in_window: bool) -> Dict[str, Any]:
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
    assessed = {k: v for k, v in statuses.items()
                if v != "NOT_ASSESSED"}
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
            "gyro_units_caveat":
                "gyro units unverified; engine law outcomes carry "
                "this caveat",
        },
        evidence_refs=["engine:law_statuses", "engine:law_details"])


def dim_semantic(sd: realworld.StreamData) -> Dict[str, Any]:
    """Session label: each (subject, activity) CSV set is a single
    protocol activity with video recording; purity is 1.0 by
    construction (no mixed-activity windows exist)."""
    aid = realworld.session_activity_id(sd.session)
    mapped = spec.ACTIVITY_MAP.get(aid)
    return passport.dimension(
        "WARNING", "segment",
        {"activity_id": aid,
         "activity_name_mapped": mapped,
         "activity_purity": 1.0,
         "n_distinct_activity_ids": 1,
         "session": sd.session,
         "label_provenance": "experimenter protocol session label "
                             "(activity-dedicated recording, video-"
                             "recorded); not independently verified",
         "reason": "PROTOCOL_LABEL_UNVERIFIED"},
        evidence_refs=["label:session_protocol"])


def dim_compositional(sd: realworld.StreamData) -> Dict[str, Any]:
    return passport.dimension(
        "WARNING", "segment",
        {
            "level1_measurement_continuity": "ASSESSED_VIA_TEMPORAL",
            "level2_temporal_sequence": "SUPPORTED_SESSION_ORDERED",
            "level3_action_segment_composability":
                "PARTIAL_ACTIVITY_BOUNDARIES_ONLY",
            "level4_cross_embodiment_correspondence": "NOT_ASSESSED",
            "transition_edge_support": "NOT_ASSESSED",
            "missing": ["preconditions", "end_conditions",
                        "object_state", "contact_mode",
                        "phase_labels", "outcome"],
            "reason": "activity-dedicated sessions provide ordering "
                      "only; composition context does not",
        },
        evidence_refs=["seq:session_order"])


def dim_uncertainty(sd: realworld.StreamData, dev: str,
                    nan_counts: Dict[str, int],
                    engine_result: Optional[Dict[str, Any]]
                    ) -> Dict[str, Any]:
    missing_laws = []
    degraded = []
    if engine_result is not None:
        missing_laws = sorted(
            k for k, v in engine_result.get("law_statuses", {}).items()
            if v == "NOT_ASSESSED")
    unassessed_modalities = ["mag", "light", "gps", "sound"]
    degraded.append("per_position_device_clocks_not_shared")
    degraded.append("gyro_units_unverified")
    if any(v for v in nan_counts.values()):
        degraded.append("nan_values_in_stream")
    details = {
        "missing_information": {
            "laws_not_assessed": missing_laws,
            "modalities_present_but_unassessed":
                unassessed_modalities,
            "companion_modalities_absent": ["emg", "ppg", "thermal"],
        },
        "degraded": degraded,
        "nan_counts_stream": nan_counts,
        "bounded_uncertainty": {
            "timestamp_association": "per-position clocks; windows "
                                     "aligned by session ordinal, "
                                     "not shared timestamps",
            "gyro_units": "as recorded; undocumented by dataset",
            "derived_vs_raw": "all engine inputs are raw recorded "
                              "channels; no derived signals used",
        },
        "excluded_reasons": [],
    }
    status = "WARNING" if (missing_laws or degraded) else "PASS"
    return passport.dimension(
        status, "segment", details,
        evidence_refs=["audit:completeness", "engine:law_statuses"])
