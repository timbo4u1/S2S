"""Milestone 3C robot diagnostic checks.

Runs the validated Milestone 3B probes and adapts their findings for the
Milestone 3C assessment layer. No production certification logic.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

M3B = Path(__file__).resolve().parents[1] / "milestone_3b"
if str(M3B) not in sys.path:
    sys.path.insert(0, str(M3B))

import robot_probes as m3b_probes  # noqa: E402

SUPPORTED_CHECK_IDS = frozenset({
    "ROBOT_CONTAINER_INTEGRITY",
    "ROBOT_NUMERIC_FINITE",
    "ROBOT_SCHEMA_DIMENSIONS",
    "ROBOT_SEQUENCE_LENGTH_COMPATIBILITY",
    "ROBOT_STATE_AVAILABILITY",
    "ROBOT_TIMESTAMP_DOMAIN_INTEGRITY",
    "ROBOT_CAMERA_TIMESTAMP_INTEGRITY",
    "ROBOT_SAMPLING_INTERVAL",
    "ROBOT_JOINT_CARTESIAN_CONTINUITY",
    "ROBOT_JOINT_STATE_SEGMENT_PLATEAU",
})

_TIMESTAMP_CHECK_IDS = {"ROBOT_TIMESTAMP_DOMAIN_INTEGRITY", "ROBOT_CAMERA_TIMESTAMP_INTEGRITY"}


def _mark_not_assessed(f: Dict[str, Any], reason: str) -> None:
    f["status"] = "NOT_ASSESSED"
    f["not_assessed_reason"] = reason
    f["evidence"] = dict(f.get("evidence") or {})
    f["evidence"]["guard"] = reason
    f["limitations"] = list(f.get("limitations") or []) + ["Empty or insufficient input; diagnostic not assessed"]


def run_robot_checks(ev: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return internal diagnostic findings for one HDF5 episode evidence dict."""
    findings = m3b_probes.run_h5_probes(ev)
    out: List[Dict[str, Any]] = []
    for f in findings:
        f = dict(f)
        cid = f.get("check_id")
        if cid == "ROBOT_TIMESTAMP_DOMAIN_INTEGRITY" and str(f.get("clock_domain") or "").startswith("cameras/"):
            f["check_id"] = "ROBOT_CAMERA_TIMESTAMP_INTEGRITY"
        if f.get("status") == "INCONCLUSIVE":
            f["status"] = "NOT_ASSESSED"
            f["not_assessed_reason"] = "INCONCLUSIVE"
        if cid in SUPPORTED_CHECK_IDS or f.get("check_id") in SUPPORTED_CHECK_IDS:
            out.append(f)

    n_steps = int(ev.get("n_steps") or 0)
    datasets = ev.get("datasets") or {}
    ts_domains = ev.get("timestamp_domains") or {}
    empty_episode = (not ev.get("available")) or n_steps == 0 or not datasets
    inspected_numeric = sum(1 for a in datasets.values() if np.issubdtype(np.asarray(a).dtype, np.floating))
    inspected_schema = sum(1 for name in m3b_probes.EXACT_TAIL if name in datasets)
    any_timestamp_samples = any(len(np.asarray(a)) > 0 for a in ts_domains.values())

    for f in out:
        cid = f["check_id"]
        if cid == "ROBOT_CONTAINER_INTEGRITY":
            continue
        if empty_episode:
            _mark_not_assessed(f, "EMPTY_OR_INSUFFICIENT_INPUT")
            continue
        if cid == "ROBOT_NUMERIC_FINITE" and inspected_numeric == 0:
            _mark_not_assessed(f, "NO_INSPECTED_NUMERIC_FIELDS")
        elif cid == "ROBOT_SCHEMA_DIMENSIONS" and inspected_schema == 0:
            _mark_not_assessed(f, "NO_INSPECTED_SCHEMA_FIELDS")
        elif cid == "ROBOT_SEQUENCE_LENGTH_COMPATIBILITY" and n_steps == 0:
            _mark_not_assessed(f, "EMPTY_OR_ZERO_SAMPLE_EPISODE")
        elif cid in _TIMESTAMP_CHECK_IDS:
            n = (f.get("evidence") or {}).get("n")
            if n is None or int(n) < 2:
                _mark_not_assessed(f, "INSUFFICIENT_TIMESTAMP_SAMPLES")
        elif cid == "ROBOT_SAMPLING_INTERVAL" and not any_timestamp_samples:
            _mark_not_assessed(f, "NO_TIMESTAMP_SAMPLES")
    return out
