"""Milestone 3D generic robot assessment report builder.

Consumes normalized robot evidence and generic diagnostic findings only.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import quality_schema as qs  # noqa: E402
import evidence_contract as ec  # noqa: E402
import generic_checks  # noqa: E402

CHECK_VERSION = "3d.0.0"
PROFILE_NAME = "generic_robot_diagnostics"
PROFILE_VERSION = "3d.0.0"
ADAPTER_NAME = "milestone_3d_robot_assessment"
ADAPTER_VERSION = "0.1.0"
_DOMAIN_BY_PREFIX = {
    "ROBOT_CONTAINER_INTEGRITY": "COMMON", "ROBOT_NUMERIC_FINITE": "COMMON",
    "ROBOT_SCHEMA_DIMENSIONS": "COMMON", "ROBOT_SEQUENCE_LENGTH_COMPATIBILITY": "COMMON",
    "ROBOT_STATE_AVAILABILITY": "ROBOT", "ROBOT_TIMESTAMP_DOMAIN_INTEGRITY": "ROBOT",
    "ROBOT_CAMERA_TIMESTAMP_INTEGRITY": "ROBOT", "ROBOT_SAMPLING_INTERVAL": "ROBOT",
    "ROBOT_JOINT_CARTESIAN_CONTINUITY": "ROBOT", "ROBOT_JOINT_STATE_SEGMENT_PLATEAU": "ROBOT",
}
_SORTED_LIST_KEYS = {
    "camera_clock_domains", "clock_domains", "allowed_deltas", "limitations", "modalities",
    "required", "present", "missing", "optional_present", "verified_relationships",
    "unresolved_relationships", "source_refs",
}


def _canon_value(value, key=None):
    if isinstance(value, dict):
        return {str(k): _canon_value(v, str(k)) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        items = [_canon_value(v) for v in value]
        if key in _SORTED_LIST_KEYS:
            return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, default=str))
        return items
    return value


def _canonical_evidence(ev):
    return {str(k): _canon_value(v, str(k)) for k, v in sorted(ev.items(), key=lambda kv: str(kv[0]))}


def _source_reference(src):
    out = {"adapter": src.get("adapter"), "adapter_version": src.get("adapter_version"), "dataset_id": src.get("dataset_id")}
    for k in ("path", "uri", "source_id"):
        if isinstance(src.get(k), str) and src.get(k):
            out[k] = src[k]
            break
    if isinstance(src.get("sha256"), str) and src.get("sha256"):
        out["sha256"] = src["sha256"]
    return out


def _fail(msg):
    raise qs.SchemaValidationError(msg)


def _jsonable(value):
    import numpy as np
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _locators_for_segment_finding(check_id, evidence):
    out = []
    if check_id == "ROBOT_JOINT_STATE_SEGMENT_PLATEAU":
        for seg in evidence.get("segments") or []:
            s, e = seg.get("start"), seg.get("end")
            if s is None or e is None:
                continue
            corroborated = bool(seg.get("command_changes") or seg.get("independent_channel_changes"))
            out.append((f"steps_{s}_{e}", {"segment": seg, "corroborated": corroborated}))
        return out
    for p in evidence.get("plateaus") or []:
        s, e = p.get("start"), p.get("end")
        if s is None or e is None:
            continue
        out.append((f"steps_{s}_{e}", {"plateau": p}))
    return out


def _status_for_locator(base_status, check_id, seg_ev):
    if check_id == "ROBOT_JOINT_STATE_SEGMENT_PLATEAU" and seg_ev.get("corroborated") is False:
        return "NOT_ASSESSED"
    return base_status


def _make_check(*, check_id, domain, scope, status, subject, evidence, limitations, clock_domain,
                not_assessed_reason, source_ref, expected_steps, segment_evidence=None):
    if status == "NOT_ASSESSED" and not not_assessed_reason:
        not_assessed_reason = limitations[0] if limitations else "NOT_ASSESSED"
    explanation = "; ".join(limitations) if limitations else f"{check_id} diagnostic {status}"
    if segment_evidence is not None:
        evidence = dict(evidence); evidence["segment_locator"] = segment_evidence
    return qs.CheckResult(
        check_id=check_id, check_version=CHECK_VERSION, domain=domain, scope=scope, status=status,
        reason_code=status if status != "NOT_ASSESSED" else "NOT_ASSESSED", explanation=explanation,
        threshold_source="NOT_APPLICABLE", observed_value=evidence or None, unit=None, expected_bounds=None,
        evidence_refs=({"kind": "normalized_robot_evidence", **source_ref,
                        "episode_id": subject["episode_id"], **({"clock_domain": clock_domain} if clock_domain else {})},),
        limitations=tuple(limitations), not_assessed_reason=not_assessed_reason if status == "NOT_ASSESSED" else None,
        clock_domain=clock_domain, subject=subject)


def _check_result(finding, *, episode_id, source_ref, expected_steps):
    check_id = finding["check_id"]; domain = _DOMAIN_BY_PREFIX.get(check_id)
    if domain is None:
        _fail(f"unsupported robot check_id {check_id!r}")
    scope = finding.get("scope", "EPISODE"); status = finding.get("status", "NOT_ASSESSED")
    if status == "INCONCLUSIVE":
        status = "NOT_ASSESSED"
    if status not in qs.CHECK_STATUSES:
        _fail(f"unsupported diagnostic status {status!r}")
    subject = {"episode_id": str(episode_id)}
    evidence = _jsonable(finding.get("evidence") or {}); limitations = list(finding.get("limitations") or [])
    clock_domain = finding.get("clock_domain")
    if scope == "SEGMENT":
        locators = _locators_for_segment_finding(check_id, finding.get("evidence") or {})
        if not locators:
            episode_level_failure = status == "FAIL" and check_id in {"ROBOT_TIMESTAMP_DOMAIN_INTEGRITY", "ROBOT_CAMERA_TIMESTAMP_INTEGRITY"} and bool((evidence or {}).get("decreases") or (evidence or {}).get("nonfinite_values") or (evidence or {}).get("nonfinite_intervals"))
            if episode_level_failure:
                return [_make_check(check_id=check_id, domain=domain, scope="EPISODE", status="FAIL", subject=subject, evidence=evidence, limitations=limitations + ["SEGMENT finding lacked a valid segment locator; reported at EPISODE scope"], clock_domain=clock_domain, not_assessed_reason=None, source_ref=source_ref, expected_steps=expected_steps)]
            return [_make_check(check_id=check_id, domain=domain, scope="EPISODE", status="NOT_ASSESSED", subject=subject, evidence=evidence, limitations=limitations + ["SEGMENT finding lacked a valid segment locator; preserved as NOT_ASSESSED"], clock_domain=clock_domain, not_assessed_reason="UNRESOLVED_SEGMENT_LOCATOR", source_ref=source_ref, expected_steps=expected_steps)]
        results = []
        for sid, seg_ev in locators:
            st = _status_for_locator(status, check_id, seg_ev)
            results.append(_make_check(check_id=check_id, domain=domain, scope="SEGMENT", status=st,
                                       subject={**subject, "segment_id": sid}, evidence={}, limitations=limitations,
                                       clock_domain=clock_domain,
                                       not_assessed_reason=finding.get("not_assessed_reason") or ("INCONCLUSIVE" if st == "NOT_ASSESSED" and finding.get("status") == "INCONCLUSIVE" else None),
                                       source_ref=source_ref, expected_steps=expected_steps,
                                       segment_evidence=_jsonable(seg_ev)))
        return results
    return [_make_check(check_id=check_id, domain=domain, scope=scope, status=status, subject=subject,
                        evidence=evidence, limitations=limitations, clock_domain=clock_domain,
                        not_assessed_reason=finding.get("not_assessed_reason") or ("INCONCLUSIVE" if status == "NOT_ASSESSED" and finding.get("status") == "INCONCLUSIVE" else None),
                        source_ref=source_ref, expected_steps=expected_steps)]


def _modalities(ev):
    out = []
    for sec in ("observations", "commands", "controller_info", "action_eligibility"):
        if ev.get(sec):
            out.append(sec.rstrip("s") if sec != "action_eligibility" else "action_eligibility")
    if ev.get("timestamp_domains"):
        out.append("timestamp")
    if ev.get("camera_clock_domains"):
        out.append("camera_timestamp")
    return sorted(set(out))


def _source_type(ev):
    has_obs = bool(ev.get("observations")); has_cmd = bool(ev.get("commands"))
    if has_obs and has_cmd:
        return "ROBOT_MIXED_OBSERVATION_COMMAND"
    if has_obs:
        return "ROBOT_OBSERVATION_ONLY"
    if has_cmd:
        return "ROBOT_COMMAND_ONLY"
    return "ROBOT_NO_OBSERVATION_OR_COMMAND"


def _dataset_record(ev, dataset_id):
    n = int(ev.get("n_steps") or 0); src = ev.get("source") or {}
    clock_domains = (ev.get("field_semantics") or {}).get("clock_domains")
    if clock_domains is None:
        clock_domains = {d: {"units": "UNKNOWN", "source": "normalized_robot_evidence", "sync_mapping": "NONE_VERIFIED"} for d in (ev.get("clock_domains") or [])}
    return qs.DatasetRecord(
        record_id=f"{src.get('adapter', 'generic')}_ep{int(ev.get('episode_id')):03d}", dataset_id=dataset_id,
        embodiment="ROBOT", source_type=_source_type(ev), sample_count=n,
        episode_id=str(ev.get("episode_id")), modalities_present=_modalities(ev),
        original_index_range=[0, max(0, n - 1)] if n else None,
        provenance={"source": _jsonable(src), "field_semantics": _jsonable({k: v for k, v in (ev.get("field_semantics") or {}).items() if not k.startswith("_")}),
                    "field_descriptors": _jsonable(ev.get("field_descriptors") or {}),
                    "relationships": _jsonable(ev.get("relationships") or {}),
                    "modality_availability": _jsonable(ev.get("modality_availability") or {}),
                    "expected_steps": ev.get("expected_steps"), "milestone": "3D.1"},
        clock_domains=clock_domains)


def _modality_availability(ev, modality_names):
    provided = ev.get("modality_availability") or {}
    if provided:
        return dict(provided)
    names = list(modality_names or ("source",))
    return {names[0]: ev.get("acquisition_state") or ("AVAILABLE" if ev.get("available") else "RAW_UNAVAILABLE")}


def _correspondence_metadata(ev):
    rel = ev.get("relationships") or {}
    corr = {k: v for k, v in rel.items() if k != "sequence_compatibility"}
    verified = sorted(k for k, v in corr.items() if isinstance(v, dict) and v.get("verified"))
    unresolved = sorted(k for k, v in corr.items() if isinstance(v, dict) and not v.get("verified"))
    return {"relationships": rel, "verified_relationships": verified, "unresolved_relationships": unresolved,
            "expected_steps": ev.get("expected_steps")}


def assess_evidence(ev, *, dataset_id="generic_robot", modality_names=("source",), report_id=None):
    ec.validate_normalized_evidence(ev)
    ev = _canonical_evidence(ev)
    ep = int(ev.get("episode_id")); src = ev.get("source") or {}; source_ref = _source_reference(src)
    record = _dataset_record(ev, dataset_id)
    if not ev.get("available"):
        check = qs.CheckResult(check_id="ROBOT_CONTAINER_INTEGRITY", check_version=CHECK_VERSION, domain="COMMON", scope="EPISODE", status="NOT_ASSESSED", reason_code="RAW_UNAVAILABLE", explanation="Evidence acquisition unavailable or unreadable; acquisition state is not a quality rejection", threshold_source="NOT_APPLICABLE", observed_value={"error": src.get("error")}, evidence_refs=({"kind": "normalized_robot_evidence", **source_ref, "episode_id": str(ep)},), limitations=("Acquisition unavailable; quality checks not assessed",), not_assessed_reason="RAW_UNAVAILABLE", clock_domain=None, subject={"episode_id": str(ep)})
        return qs.AssessmentReport(report_id=report_id or f"robot_assess_ep{ep:03d}", record=record, profile_name=PROFILE_NAME, profile_version=PROFILE_VERSION, adapter_name=ADAPTER_NAME, adapter_version=ADAPTER_VERSION, acquisition_availability="RAW_UNAVAILABLE", checks=(check,), modality_availability=_modality_availability(ev, modality_names), metadata={"native_diagnostic": {"available": False, "error": src.get("error")}, "correspondence": _correspondence_metadata(ev)})
    findings = generic_checks.run_generic_checks(ev)
    checks = []
    for f in findings:
        checks.extend(_check_result(f, episode_id=ep, source_ref=source_ref, expected_steps=ev.get("expected_steps")))
    acquisition = ev.get("acquisition_state") or ("AVAILABLE" if ev.get("n_steps") else "PARTIAL")
    return qs.AssessmentReport(report_id=report_id or f"robot_assess_ep{ep:03d}", record=record, profile_name=PROFILE_NAME, profile_version=PROFILE_VERSION, adapter_name=ADAPTER_NAME, adapter_version=ADAPTER_VERSION, acquisition_availability=acquisition, checks=tuple(checks), modality_availability=_modality_availability(ev, modality_names), metadata={"native_diagnostic": {"available": True, "n_steps": int(ev.get("n_steps") or 0), "n_checks": len(checks), "n_timestamp_domains": len(ev.get("timestamp_domains") or [])}, "correspondence": _correspondence_metadata(ev)})


def episode_report_status(report):
    if report.acquisition_availability == "RAW_UNAVAILABLE":
        return "RAW_UNAVAILABLE"
    statuses = {c.status for c in report.checks}
    if "FAIL" in statuses:
        return "FAIL"
    if "WARNING" in statuses:
        return "WARNING"
    substantive_pass = any(c.status == "PASS" and c.check_id != "ROBOT_CONTAINER_INTEGRITY" for c in report.checks)
    return "PASS" if substantive_pass else "NOT_ASSESSED"
