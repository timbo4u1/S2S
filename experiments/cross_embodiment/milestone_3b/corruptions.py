"""Milestone 3B deterministic in-memory corruptions for robot-data testbench.

All corruptions operate on deep-copied episode evidence dicts. Original HDF5
files are never modified.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple

import numpy as np

FAULT_TYPES = [
    "missing_samples", "nan_inf", "duplicate_timestamp", "timestamp_reorder",
    "sampling_interval_distortion", "joint_state_segment_plateau", "unit_scaling",
    "abrupt_discontinuity", "sequence_truncation", "camera_timestamp_offset",
    "camera_timestamp_duplicate",
]
SEVERITIES = ["low", "medium", "high"]


def _clone(ev: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy({k: v for k, v in ev.items() if k not in {"datasets", "timestamp_domains", "camera_timestamp_domains"}})
    out["datasets"] = {k: np.array(v, copy=True) for k, v in ev.get("datasets", {}).items()}
    out["timestamp_domains"] = {k: np.array(v, copy=True) for k, v in ev.get("timestamp_domains", {}).items()}
    out["camera_timestamp_domains"] = {k: np.array(v, copy=True) for k, v in ev.get("camera_timestamp_domains", {}).items()}
    return out


def _row_indices(ev, n):
    return np.arange(n)


def _resize_rows(ev: Dict[str, Any], keep: np.ndarray):
    for d in (ev.get("datasets", {}),):
        for k, v in list(d.items()):
            if v.ndim and v.shape[0] == len(keep) or (v.ndim and v.shape[0] == (ev.get("n_steps") or 0)):
                pass
    # Rebuild consistently: all per-step arrays share first axis n_steps.
    n_old = ev.get("n_steps") or 0
    for k, v in list(ev["datasets"].items()):
        if v.ndim and v.shape and v.shape[0] == n_old:
            ev["datasets"][k] = v[keep]
    for k, v in list(ev["timestamp_domains"].items()):
        if v.ndim and v.shape and v.shape[0] == n_old:
            ev["timestamp_domains"][k] = v[keep]
    for k, v in list(ev["camera_timestamp_domains"].items()):
        if v.ndim and v.shape and v.shape[0] == n_old:
            ev["camera_timestamp_domains"][k] = v[keep]
    ev["n_steps"] = int(len(keep))


def corrupt(ev: Dict[str, Any], fault: str, severity: str = "medium", seed: int = 0) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    out = _clone(ev)
    n = int(out.get("n_steps") or 0)
    meta = {"fault": fault, "severity": severity, "seed": seed, "modified_fields": [], "indices": []}
    if n < 3:
        meta["skipped"] = "episode too short"
        return out, meta
    sev_n = {"low": 1, "medium": max(1, n // 20), "high": max(2, n // 5)}[severity]
    mid = n // 2

    if fault == "missing_samples":
        idx = np.sort(rng.choice(np.arange(1, n - 1), size=min(sev_n, n - 2), replace=False))
        keep = np.ones(n, dtype=bool); keep[idx] = False
        _resize_rows(out, np.flatnonzero(keep))
        meta["indices"] = idx.tolist(); meta["modified_fields"] = ["all_per_step_arrays"]
    elif fault == "nan_inf":
        field = "observation/robot_state/joint_positions"
        arr = out["datasets"].get(field)
        if arr is None:
            meta["skipped"] = "field missing"; return out, meta
        idx = rng.choice(np.arange(n), size=min(sev_n, n), replace=False)
        arr[idx, 0] = np.nan if severity != "high" else np.inf
        meta["modified_fields"] = [field]; meta["indices"] = idx.tolist()
    elif fault in {"duplicate_timestamp", "timestamp_reorder", "sampling_interval_distortion"}:
        if not out.get("timestamp_domains"):
            meta["skipped"] = "no timestamp domains"; return out, meta
        domain = "robot_state/read_end" if "robot_state/read_end" in out["timestamp_domains"] else sorted(out["timestamp_domains"])[0]
        arr = out["timestamp_domains"][domain]
        if fault == "duplicate_timestamp":
            for i in range(mid, min(mid + sev_n, n - 1)):
                arr[i + 1] = arr[i]
            meta["modified_fields"] = [f"timestamp_domains/{domain}"]; meta["indices"] = list(range(mid, min(mid + sev_n, n - 1)))
        elif fault == "timestamp_reorder":
            i = min(mid, n - 2); j = min(mid + sev_n, n - 1)
            arr[i], arr[j] = arr[j], arr[i]
            meta["modified_fields"] = [f"timestamp_domains/{domain}"]; meta["indices"] = [i, j]
        else:
            i = min(mid, n - 2); span = min(sev_n, n - 1 - i)
            arr[i + 1:i + 1 + span] = arr[i] + (arr[i + 1:i + 1 + span] - arr[i]) * (10 if severity == "high" else 3)
            meta["modified_fields"] = [f"timestamp_domains/{domain}"]; meta["indices"] = list(range(i, i + 1 + span))
    elif fault == "joint_state_segment_plateau":
        field = "observation/robot_state/joint_positions"
        arr = out["datasets"].get(field)
        if arr is None:
            meta["skipped"] = "field missing"; return out, meta
        i0 = max(0, mid - sev_n); i1 = min(n, mid + sev_n)
        arr[i0:i1] = arr[i0]
        # keep commands/timestamps changing so freeze is corroborated
        meta["modified_fields"] = [field]; meta["indices"] = list(range(i0, i1))
    elif fault == "unit_scaling":
        field = "observation/robot_state/cartesian_position"
        arr = out["datasets"].get(field)
        if arr is None:
            meta["skipped"] = "field missing"; return out, meta
        factor = {"low": 1.01, "medium": 1.1, "high": 1000.0}[severity]
        arr[:] = arr * factor
        meta["modified_fields"] = [field, "scale_factor"]; meta["indices"] = []
    elif fault == "abrupt_discontinuity":
        field = "observation/robot_state/joint_positions"
        arr = out["datasets"].get(field)
        if arr is None:
            meta["skipped"] = "field missing"; return out, meta
        jump = {"low": 0.05, "medium": 0.3, "high": 2.0}[severity]
        i = min(mid, n - 1); arr[i:] = arr[i:] + jump
        meta["modified_fields"] = [field]; meta["indices"] = list(range(i, n))
    elif fault == "sequence_truncation":
        keep_n = max(3, n - {"low": 1, "medium": max(2, n // 10), "high": max(3, n // 2)}[severity])
        _resize_rows(out, np.arange(keep_n))
        meta["modified_fields"] = ["all_per_step_arrays"]; meta["indices"] = list(range(keep_n, n))
    elif fault == "camera_timestamp_offset":
        if not out.get("camera_timestamp_domains"):
            meta["skipped"] = "no camera timestamp domains"; return out, meta
        domain = sorted(out["camera_timestamp_domains"])[0]
        offset = {"low": 1_000_000, "medium": 1_000_000_000, "high": 60_000_000_000}[severity]
        out["camera_timestamp_domains"][domain] = out["camera_timestamp_domains"][domain] + offset
        if domain in out.get("timestamp_domains", {}):
            out["timestamp_domains"][domain] = out["timestamp_domains"][domain] + offset
        meta["modified_fields"] = [f"camera_timestamp_domains/{domain}"]; meta["indices"] = []
    elif fault == "camera_timestamp_duplicate":
        if not out.get("camera_timestamp_domains"):
            meta["skipped"] = "no camera timestamp domains"; return out, meta
        domain = sorted(out["camera_timestamp_domains"])[0]
        for i in range(mid, min(mid + sev_n, n - 1)):
            out["camera_timestamp_domains"][domain][i + 1] = out["camera_timestamp_domains"][domain][i]
            if domain in out.get("timestamp_domains", {}):
                out["timestamp_domains"][domain][i + 1] = out["timestamp_domains"][domain][i]
        meta["modified_fields"] = [f"camera_timestamp_domains/{domain}"]; meta["indices"] = list(range(mid, min(mid + sev_n, n - 1)))
    else:
        raise ValueError(f"unknown fault {fault}")
    return out, meta


def expected_probe_for_fault(fault: str) -> str:
    return {
        "missing_samples": "ROBOT_SEQUENCE_LENGTH_COMPATIBILITY",
        "nan_inf": "ROBOT_NUMERIC_FINITE",
        "duplicate_timestamp": "ROBOT_TIMESTAMP_DOMAIN_INTEGRITY",
        "timestamp_reorder": "ROBOT_TIMESTAMP_DOMAIN_INTEGRITY",
        "sampling_interval_distortion": "",
        "joint_state_segment_plateau": "ROBOT_JOINT_STATE_SEGMENT_PLATEAU",
        "unit_scaling": "",
        "abrupt_discontinuity": "",
        "sequence_truncation": "ROBOT_SEQUENCE_LENGTH_COMPATIBILITY",
        "camera_timestamp_offset": "",
        "camera_timestamp_duplicate": "ROBOT_TIMESTAMP_DOMAIN_INTEGRITY",
    }.get(fault, "")
