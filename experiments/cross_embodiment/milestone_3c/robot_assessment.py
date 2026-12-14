"""Milestone 3C robot diagnostic assessment layer.

Converts Milestone 3B/3C diagnostic findings into the shared cross-embodiment
AssessmentReport schema. Research diagnostics only; no score, tier, or
certification decision is produced.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / "milestone_3b")):
    if p not in sys.path:
        sys.path.insert(0, p)

import quality_schema as qs  # noqa: E402
import robot_checks  # noqa: E402

CHECK_VERSION = "3c.0.0"
PROFILE_NAME = "droid_robot_diagnostics"
PROFILE_VERSION = "3c.0.0"
ADAPTER_NAME = "milestone_3c_robot_assessment"
ADAPTER_VERSION = "0.1.0"

_DOMAIN_BY_PREFIX = {
    "ROBOT_CONTAINER_INTEGRITY": "COMMON",
    "ROBOT_NUMERIC_FINITE": "COMMON",
    "ROBOT_SCHEMA_DIMENSIONS": "COMMON",
    "ROBOT_SEQUENCE_LENGTH_COMPATIBILITY": "COMMON",
    "ROBOT_STATE_AVAILABILITY": "ROBOT",
    "ROBOT_TIMESTAMP_DOMAIN_INTEGRITY": "ROBOT",
    "ROBOT_CAMERA_TIMESTAMP_INTEGRITY": "ROBOT",
    "ROBOT_SAMPLING_INTERVAL": "ROBOT",
    "ROBOT_JOINT_CARTESIAN_CONTINUITY": "ROBOT",
    "ROBOT_JOINT_STATE_SEGMENT_PLATEAU": "ROBOT",
}


def _fail(msg: str) -> None:
    raise qs.SchemaValidationError(msg)


def _jsonable(value: Any) -> Any:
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


def _segment_id_from_evidence(check_id: str, evidence: Dict[str, Any]) -> Optional[str]:
    if check_id == "ROBOT_JOINT_STATE_SEGMENT_PLATEAU":
        segs = evidence.get("segments") or []
        if segs:
            s, e = segs[0].get("start"), segs[0].get("end")
            if s is not None and e is not None:
                return f"steps_{s}_{e}"
    plateaus = evidence.get("plateaus") or []
    if plateaus:
        p = plateaus[0]
        s, e = p.get("start"), p.get("end")
        if s is not None and e is not None:
            return f"steps_{s}_{e}"
    return None


def _locators_for_segment_finding(check_id: str, evidence: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Return (segment_id, per-segment evidence) locators for SEGMENT findings."""
    out: List[Tuple[str, Dict[str, Any]]] = []
    if check_id == "ROBOT_JOINT_STATE_SEGMENT_PLATEAU":
        for seg in evidence.get("segments") or []:
            s, e = seg.get("start"), seg.get("end")
            if s is None or e is None:
                continue
            sid = f"steps_{s}_{e}"
            corroborated = bool(seg.get("command_changes") or seg.get("independent_channel_changes"))
            out.append((sid, {"segment": seg, "corroborated": corroborated}))
        return out
    for p in evidence.get("plateaus") or []:
        s, e = p.get("start"), p.get("end")
        if s is None or e is None:
            continue
        out.append((f"steps_{s}_{e}", {"plateau": p}))
    if not out:
        sid = _segment_id_from_evidence(check_id, evidence)
        if sid:
            out.append((sid, {"unlocalized": True}))
    return out


def _status_for_locator(base_status: str, check_id: str, seg_ev: Dict[str, Any]) -> str:
    if check_id == "ROBOT_JOINT_STATE_SEGMENT_PLATEAU" and seg_ev.get("corroborated") is False:
        return "NOT_ASSESSED"
    return base_status


def _check_result(finding: Dict[str, Any], *, episode_id: int, h5_path: str, sha256: str,
                  expected_rlds_steps: Optional[int], locator: Optional[Tuple[str, Dict[str, Any]]] = None) -> List[qs.CheckResult]:
    check_id = finding["check_id"]
    domain = _DOMAIN_BY_PREFIX.get(check_id)
    if domain is None:
        _fail(f"unsupported robot check_id {check_id!r}")
    scope = finding.get("scope", "EPISODE")
    status = finding.get("status", "NOT_ASSESSED")
    if status == "INCONCLUSIVE":
        status = "NOT_ASSESSED"
    if status not in qs.CHECK_STATUSES:
        _fail(f"unsupported diagnostic status {status!r}")

    subject: Dict[str, Any] = {"episode_id": str(episode_id)}
    evidence = _jsonable(finding.get("evidence") or {})
    limitations = list(finding.get("limitations") or [])
    clock_domain = finding.get("clock_domain")

    if scope == "SEGMENT":
        locators = _locators_for_segment_finding(check_id, finding.get("evidence") or {}) if locator is None else [locator]
        if not locators:
            episode_level_failure = (
                status == "FAIL" and check_id in {"ROBOT_TIMESTAMP_DOMAIN_INTEGRITY", "ROBOT_CAMERA_TIMESTAMP_INTEGRITY"}
                and bool((evidence or {}).get("decreases") or (evidence or {}).get("nonfinite_values") or (evidence or {}).get("nonfinite_intervals"))
            )
            if episode_level_failure:
                return [_make_check(
                    check_id=check_id, domain=domain, scope="EPISODE", status="FAIL",
                    subject=subject, evidence=evidence,
                    limitations=limitations + ["SEGMENT finding lacked a valid segment locator; reported at EPISODE scope"],
                    clock_domain=clock_domain, not_assessed_reason=None,
                    h5_path=h5_path, sha256=sha256, expected_rlds_steps=expected_rlds_steps,
                )]
            return [_make_check(
                check_id=check_id, domain=domain, scope="EPISODE", status="NOT_ASSESSED",
                subject=subject, evidence=evidence,
                limitations=limitations + ["SEGMENT finding lacked a valid segment locator; preserved as NOT_ASSESSED"],
                clock_domain=clock_domain, not_assessed_reason="UNRESOLVED_SEGMENT_LOCATOR",
                h5_path=h5_path, sha256=sha256, expected_rlds_steps=expected_rlds_steps,
            )]
        results = []
        for sid, seg_ev in locators:
            st = _status_for_locator(status, check_id, seg_ev)
            results.append(_make_check(
                check_id=check_id, domain=domain, scope="SEGMENT", status=st,
                subject={**subject, "segment_id": sid}, evidence={},
                limitations=limitations, clock_domain=clock_domain,
                not_assessed_reason=finding.get("not_assessed_reason") or ("INCONCLUSIVE" if st == "NOT_ASSESSED" and finding.get("status") == "INCONCLUSIVE" else None),
                h5_path=h5_path, sha256=sha256, expected_rlds_steps=expected_rlds_steps,
                segment_evidence=_jsonable(seg_ev),
            ))
        return results

    return [_make_check(
        check_id=check_id, domain=domain, scope=scope, status=status,
        subject=subject, evidence=evidence, limitations=limitations,
        clock_domain=clock_domain,
        not_assessed_reason=finding.get("not_assessed_reason") or ("INCONCLUSIVE" if status == "NOT_ASSESSED" and finding.get("status") == "INCONCLUSIVE" else None),
        h5_path=h5_path, sha256=sha256, expected_rlds_steps=expected_rlds_steps,
    )]


def _make_check(*, check_id: str, domain: str, scope: str, status: str, subject: Dict[str, Any],
                evidence: Dict[str, Any], limitations: List[str], clock_domain: Optional[str],
                not_assessed_reason: Optional[str], h5_path: str, sha256: str,
                expected_rlds_steps: Optional[int], segment_evidence: Optional[Dict[str, Any]] = None) -> qs.CheckResult:
    if status == "NOT_ASSESSED" and not not_assessed_reason:
        not_assessed_reason = limitations[0] if limitations else "NOT_ASSESSED"
    explanation = "; ".join(limitations) if limitations else f"{check_id} diagnostic {status}"
    if segment_evidence is not None:
        evidence = dict(evidence)
        evidence["segment_locator"] = segment_evidence
    return qs.CheckResult(
        check_id=check_id,
        check_version=CHECK_VERSION,
        domain=domain,
        scope=scope,
        status=status,
        reason_code=status if status != "NOT_ASSESSED" else "NOT_ASSESSED",
        explanation=explanation,
        threshold_source="NOT_APPLICABLE",
        observed_value=evidence or None,
        unit=None,
        expected_bounds=None,
        evidence_refs=({"kind": "hdf5", "path": h5_path, "sha256": sha256, "episode_id": subject["episode_id"],
                        **({"clock_domain": clock_domain} if clock_domain else {})},),
        limitations=tuple(limitations),
        not_assessed_reason=not_assessed_reason if status == "NOT_ASSESSED" else None,
        clock_domain=clock_domain,
        subject=subject,
    )


def _dataset_record(*, episode_id: int, ev: Dict[str, Any], h5_path: str, sha256: str,
                    expected_rlds_steps: Optional[int], dataset_id: str,
                    rlds_available: Optional[bool] = None,
                    rlds_correspondence_verified: Optional[bool] = None) -> qs.DatasetRecord:
    n = int(ev.get("n_steps") or 0)
    modalities = []
    ds = ev.get("datasets") or {}
    if any(k.startswith("observation/robot_state") for k in ds):
        modalities.append("robot_state")
    if any(k.startswith("action/") for k in ds):
        modalities.append("action")
    if ev.get("timestamp_domains"):
        modalities.append("timestamp")
    if ev.get("camera_timestamp_domains"):
        modalities.append("camera_timestamp")
    clock_domains = {d: {"units": "UNKNOWN", "source": "hdf5:observation/timestamp", "sync_mapping": "NONE_VERIFIED"}
                     for d in (ev.get("clock_domains") or [])}
    return qs.DatasetRecord(
        record_id=f"droid_ep{episode_id:03d}_h5",
        dataset_id=dataset_id,
        embodiment="ROBOT",
        source_type="ROBOT_MIXED_OBSERVATION_COMMAND",
        sample_count=n,
        episode_id=str(episode_id),
        modalities_present=modalities,
        original_index_range=[0, max(0, n - 1)] if n else None,
        provenance={
            "h5_path": h5_path,
            "sha256": sha256,
            "rlds_steps": expected_rlds_steps,
            "h5_minus_rlds_steps": (n - expected_rlds_steps) if expected_rlds_steps is not None else None,
            "rlds_available": rlds_available,
            "rlds_correspondence_verified": rlds_correspondence_verified,
            "field_semantics": {
                "observation/robot_state/*": "reported_or_estimated_robot_state; direct sensor measurement not assumed; units UNKNOWN",
                "action/*": "command_derived_controller_or_policy_target; not measured state",
                "observation/timestamp/*": "clock_metadata; units UNKNOWN; no cross-domain sync assumed",
                "cameras/*": "camera_metadata; image-motion quality not inferred from timestamps",
            },
            "milestone": "3C.2",
        },
        clock_domains=clock_domains,
    )


def _h5_modality_state(ev: Dict[str, Any]) -> str:
    if not ev.get("available"):
        return "RAW_UNAVAILABLE"
    return "AVAILABLE" if ev.get("n_steps") else "PARTIAL"


def _modality_availability(ev: Dict[str, Any], expected_rlds_steps: Optional[int],
                           rlds_available: Optional[bool]) -> Dict[str, str]:
    out = {"hdf5": _h5_modality_state(ev)}
    if rlds_available is True or (rlds_available is None and expected_rlds_steps is not None):
        out["rlds"] = "AVAILABLE"
    elif rlds_available is False:
        out["rlds"] = "RAW_UNAVAILABLE"
    return out


def _correspondence_metadata(expected_rlds_steps: Optional[int], rlds_correspondence_verified: Optional[bool]) -> Dict[str, Any]:
    verified = bool(rlds_correspondence_verified)
    return {"rlds_h5_verified": verified, "unresolved_correspondence": not verified,
            "expected_rlds_steps": expected_rlds_steps}


def assess_episode(ev: Dict[str, Any], *, episode_id: int, h5_path: str, sha256: str = "",
                   expected_rlds_steps: Optional[int] = None, dataset_id: str = "droid_raw_pilot",
                   rlds_available: Optional[bool] = None,
                   rlds_correspondence_verified: Optional[bool] = None,
                   report_id: Optional[str] = None) -> qs.AssessmentReport:
    """Assess one loaded HDF5 episode evidence dict."""
    if not ev.get("available"):
        record = _dataset_record(episode_id=episode_id, ev=ev, h5_path=h5_path, sha256=sha256,
                                 expected_rlds_steps=expected_rlds_steps, dataset_id=dataset_id,
                                 rlds_available=rlds_available, rlds_correspondence_verified=rlds_correspondence_verified)
        check = qs.CheckResult(
            check_id="ROBOT_CONTAINER_INTEGRITY", check_version=CHECK_VERSION, domain="COMMON",
            scope="EPISODE", status="NOT_ASSESSED", reason_code="RAW_UNAVAILABLE",
            explanation="HDF5 acquisition container unavailable or unreadable; acquisition state is not a quality rejection",
            threshold_source="NOT_APPLICABLE", observed_value={"error": ev.get("error")},
            evidence_refs=({"kind": "hdf5", "path": h5_path, "sha256": sha256, "episode_id": str(episode_id)},),
            limitations=("Acquisition unavailable; quality checks not assessed",),
            not_assessed_reason="RAW_UNAVAILABLE", clock_domain=None,
            subject={"episode_id": str(episode_id)},
        )
        return qs.AssessmentReport(
            report_id=report_id or f"robot_assess_ep{episode_id:03d}", record=record,
            profile_name=PROFILE_NAME, profile_version=PROFILE_VERSION,
            adapter_name=ADAPTER_NAME, adapter_version=ADAPTER_VERSION,
            acquisition_availability="RAW_UNAVAILABLE", checks=(check,),
            modality_availability=_modality_availability(ev, expected_rlds_steps, rlds_available),
            metadata={"native_diagnostic": {"available": False, "error": ev.get("error")},
                      "correspondence": _correspondence_metadata(expected_rlds_steps, rlds_correspondence_verified)},
        )

    findings = robot_checks.run_robot_checks(ev)
    checks: List[qs.CheckResult] = []
    for f in findings:
        checks.extend(_check_result(f, episode_id=episode_id, h5_path=h5_path, sha256=sha256,
                                    expected_rlds_steps=expected_rlds_steps))
    record = _dataset_record(episode_id=episode_id, ev=ev, h5_path=h5_path, sha256=sha256,
                             expected_rlds_steps=expected_rlds_steps, dataset_id=dataset_id,
                             rlds_available=rlds_available, rlds_correspondence_verified=rlds_correspondence_verified)
    acquisition = "AVAILABLE" if ev.get("n_steps") else "PARTIAL"
    return qs.AssessmentReport(
        report_id=report_id or f"robot_assess_ep{episode_id:03d}", record=record,
        profile_name=PROFILE_NAME, profile_version=PROFILE_VERSION,
        adapter_name=ADAPTER_NAME, adapter_version=ADAPTER_VERSION,
        acquisition_availability=acquisition, checks=tuple(checks),
        modality_availability=_modality_availability(ev, expected_rlds_steps, rlds_available),
        metadata={"native_diagnostic": {"available": True, "n_steps": int(ev.get("n_steps") or 0),
                                        "n_checks": len(checks), "n_timestamp_domains": len(ev.get("clock_domains") or [])},
                  "correspondence": _correspondence_metadata(expected_rlds_steps, rlds_correspondence_verified)},
    )


def episode_report_status(report: qs.AssessmentReport) -> str:
    """Derive reproduction baseline status without creating a quality score."""
    if report.acquisition_availability == "RAW_UNAVAILABLE":
        return "RAW_UNAVAILABLE"
    statuses = {c.status for c in report.checks}
    if "FAIL" in statuses:
        return "FAIL"
    if "WARNING" in statuses:
        return "WARNING"
    substantive_pass = any(c.status == "PASS" and c.check_id != "ROBOT_CONTAINER_INTEGRITY" for c in report.checks)
    return "PASS" if substantive_pass else "NOT_ASSESSED"
