"""Milestone 3B evaluation metrics for robot-data testbench.

Confusion accounting is paired: each corrupted episode is a positive and its
uncorrupted counterpart is a negative. A pair can contribute one TP and one TN.
Unsupported experiments are UNSCORABLE and excluded from confusion metrics.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

DETECTION_STATUSES = {"FAIL", "WARNING"}


def wilson_interval(k: int, n: int, z: float = 1.96) -> List[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [max(0.0, center - margin), min(1.0, center + margin)]


def confusion(tp: int, fp: int, tn: int, fn: int) -> Dict[str, Any]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall, "specificity": specificity,
        "precision_wilson": wilson_interval(tp, tp + fp) if tp + fp else None,
        "recall_wilson": wilson_interval(tp, tp + fn) if tp + fn else None,
        "specificity_wilson": wilson_interval(tn, tn + fp) if tn + fp else None,
    }


def probe_map(findings: List[Dict[str, Any]]) -> Dict[str, str]:
    """Backward-compatible check_id -> worst status map for controls."""
    rank = {"FAIL": 4, "WARNING": 3, "INCONCLUSIVE": 2, "NOT_ASSESSED": 1, "PASS": 0}
    out: Dict[str, str] = {}
    for f in findings:
        cid = f.get("check_id")
        if not cid:
            continue
        st = f.get("status", "NOT_ASSESSED")
        if cid not in out or rank.get(st, 0) > rank.get(out[cid], 0):
            out[cid] = st
    return out


def probe_details(findings: List[Dict[str, Any]], check_id: str) -> List[Dict[str, Any]]:
    """Preserve every per-clock/per-scope finding for a check id."""
    return [
        {k: f.get(k) for k in ("check_id", "status", "scope", "clock_domain", "evidence", "limitations", "units", "threshold_source")}
        for f in findings if f.get("check_id") == check_id
    ]


def detected(findings: List[Dict[str, Any]], check_id: str, warn_counts: bool = True) -> bool:
    statuses = {f.get("status") for f in findings if f.get("check_id") == check_id}
    if "FAIL" in statuses:
        return True
    return warn_counts and "WARNING" in statuses


def triggering_domains(findings: List[Dict[str, Any]], check_id: str) -> List[str]:
    return sorted({str(f.get("clock_domain")) for f in findings if f.get("check_id") == check_id and f.get("status") in DETECTION_STATUSES and f.get("clock_domain")})


def scorable(findings: List[Dict[str, Any]], check_id: Optional[str]) -> bool:
    if not check_id:
        return False
    matches = [f for f in findings if f.get("check_id") == check_id]
    if not matches:
        return False
    # A check is scorable only if at least one finding has an assessed status.
    return any(f.get("status") in {"PASS", "FAIL", "WARNING"} for f in matches)


def _assessed(findings: List[Dict[str, Any]], check_id: str) -> bool:
    matches = [f for f in findings if f.get("check_id") == check_id]
    return any(f.get("status") in {"PASS", "FAIL", "WARNING"} for f in matches)


def evaluate_fault_run(clean_findings: List[Dict[str, Any]], corrupted_findings: List[Dict[str, Any]], expected_check: Optional[str]) -> Dict[str, Any]:
    """Return paired corrupted-positive and clean-negative outcomes."""
    base = {"expected_check": expected_check}
    if not expected_check or not _assessed(clean_findings, expected_check) or not _assessed(corrupted_findings, expected_check):
        return {**base, "scorable": False, "corrupted_outcome": "UNSCORABLE", "clean_outcome": "UNSCORABLE", "reason": "expected check absent, NOT_ASSESSED, or unsupported on either side"}
    c_det = detected(corrupted_findings, expected_check)
    n_det = detected(clean_findings, expected_check)
    return {
        **base,
        "scorable": True,
        "corrupted_outcome": "TP" if c_det else "FN",
        "clean_outcome": "FP" if n_det else "TN",
        "triggering_domains": triggering_domains(corrupted_findings, expected_check),
        "clean_triggering_domains": triggering_domains(clean_findings, expected_check),
        "corrupted_details": probe_details(corrupted_findings, expected_check),
        "clean_details": probe_details(clean_findings, expected_check),
    }
