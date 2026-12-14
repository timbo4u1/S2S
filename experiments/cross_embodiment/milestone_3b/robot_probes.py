"""Milestone 3B robot-data probes.

Diagnostic only. No universal robot score/tier. Internal status INCONCLUSIVE is
used for freeze-like observations that lack corroboration; it maps to
NOT_ASSESSED if later represented in the shared schema.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

try:
    import h5py
except ImportError:  # optional: HDF5 episode loading unavailable without it
    h5py = None

import numpy as np

SUSTAINED_PLATEAU_MIN_LEN = 5
FREEZE_RUN_MIN_LEN = 5

STATE_DATASETS = [
    "observation/robot_state/joint_positions",
    "observation/robot_state/joint_velocities",
    "observation/robot_state/cartesian_position",
    "observation/robot_state/gripper_position",
    "observation/robot_state/motor_torques_measured",
    "observation/robot_state/joint_torques_computed",
    "observation/controller_info/controller_on",
    "observation/controller_info/failure",
    "observation/controller_info/movement_enabled",
    "observation/controller_info/success",
    "observation/timestamp/skip_action",
]
COMMAND_DATASETS = [
    "action/cartesian_position",
    "action/cartesian_velocity",
    "action/gripper_position",
    "action/gripper_velocity",
    "action/joint_position",
    "action/joint_velocity",
]
EXACT_TAIL = {
    "observation/robot_state/joint_positions": 7,
    "observation/robot_state/joint_velocities": 7,
    "observation/robot_state/cartesian_position": 6,
    "observation/robot_state/gripper_position": 1,
    "observation/robot_state/motor_torques_measured": 7,
    "observation/robot_state/joint_torques_computed": 7,
    "action/cartesian_position": 6,
    "action/cartesian_velocity": 6,
    "action/gripper_position": 1,
    "action/gripper_velocity": 1,
    "action/joint_position": 7,
    "action/joint_velocity": 7,
}


def _load_dataset(f: h5py.File, path: str):
    if path in f:
        return np.asarray(f[path][()])
    return None


def load_h5_episode(path: str) -> Dict[str, Any]:
    ev = {"h5_path": path, "available": False, "error": None}
    if h5py is None:
        ev["error"] = "h5py_not_installed"
        return ev
    try:
        with h5py.File(path, "r") as f:
            datasets = {}
            for name in STATE_DATASETS + COMMAND_DATASETS:
                arr = _load_dataset(f, name)
                if arr is not None:
                    datasets[name] = arr
            ts = {}
            if "observation/timestamp" in f:
                def visit(name, obj):
                    if not isinstance(obj, h5py.Dataset):
                        return
                    if name == "skip_action" or name in {"robot_state/robot_timestamp_seconds", "robot_state/robot_timestamp_nanos"}:
                        return
                    ts[name] = np.asarray(obj[()])
                f["observation/timestamp"].visititems(visit)
            n = None
            for arr in datasets.values():
                if arr.ndim and arr.shape[0]:
                    n = int(arr.shape[0]); break
            if n is None and ts:
                for arr in ts.values():
                    if arr.ndim and arr.shape[0]:
                        n = int(arr.shape[0]); break
            ev.update({
                "available": True,
                "n_steps": n or 0,
                "datasets": datasets,
                "timestamp_domains": ts,
                "camera_timestamp_domains": {k: v for k, v in ts.items() if k.startswith("cameras/")},
                "clock_domains": sorted(ts.keys()),
            })
    except Exception as e:
        ev["error"] = f"{type(e).__name__}: {e}"
    return ev


def _finding(rule: str, status: str, scope: str, evidence: Dict[str, Any], limitations: List[str], clock_domain: Optional[str] = None):
    return {
        "check_id": rule,
        "status": status,
        "scope": scope,
        "evidence": evidence,
        "limitations": limitations,
        "clock_domain": clock_domain,
        "units": "UNKNOWN",
        "threshold_source": "NOT_ESTABLISHED",
    }


def probe_container(ev: Dict[str, Any]) -> Dict[str, Any]:
    if not ev.get("available"):
        return _finding("ROBOT_CONTAINER_INTEGRITY", "RAW_UNAVAILABLE", "EPISODE", {"error": ev.get("error")}, ["Acquisition container unavailable; not a quality rejection"])
    return _finding("ROBOT_CONTAINER_INTEGRITY", "PASS", "EPISODE", {"n_steps": ev.get("n_steps")}, ["Container validity does not establish motion quality"])


def probe_numeric_finite(ev: Dict[str, Any]) -> Dict[str, Any]:
    if not ev.get("available"):
        return _finding("ROBOT_NUMERIC_FINITE", "NOT_ASSESSED", "EPISODE", {}, ["HDF5 unavailable"])
    bad = []
    for name, arr in ev.get("datasets", {}).items():
        if np.issubdtype(arr.dtype, np.floating):
            n_bad = int(np.sum(~np.isfinite(arr)))
            if n_bad:
                bad.append({"field": name, "nonfinite": n_bad})
    for domain, arr in ev.get("timestamp_domains", {}).items():
        arr = np.asarray(arr)
        if np.issubdtype(arr.dtype, np.floating):
            n_bad = int(np.sum(~np.isfinite(arr)))
            if n_bad:
                bad.append({"field": f"timestamp_domains/{domain}", "nonfinite": n_bad})
    status = "FAIL" if bad else "PASS"
    return _finding("ROBOT_NUMERIC_FINITE", status, "EPISODE", {"nonfinite_fields": bad}, ["Finite check does not detect wrong-but-finite values"])


def probe_schema_dimensions(ev: Dict[str, Any]) -> Dict[str, Any]:
    if not ev.get("available"):
        return _finding("ROBOT_SCHEMA_DIMENSIONS", "NOT_ASSESSED", "EPISODE", {}, ["HDF5 unavailable"])
    n = ev.get("n_steps") or 0
    mism = []
    for name, arr in ev.get("datasets", {}).items():
        exp = EXACT_TAIL.get(name)
        if exp is None:
            continue
        if arr.ndim == 1:
            if exp != 1 or arr.shape[0] != n:
                mism.append({"field": name, "shape": list(arr.shape), "expected_tail": exp})
        elif arr.ndim == 2:
            if arr.shape[0] != n or arr.shape[1] != exp:
                mism.append({"field": name, "shape": list(arr.shape), "expected": [n, exp]})
        else:
            mism.append({"field": name, "shape": list(arr.shape), "ndim": arr.ndim})
    return _finding("ROBOT_SCHEMA_DIMENSIONS", "FAIL" if mism else "PASS", "EPISODE", {"mismatches": mism[:20]}, ["Checks inspected fields only; does not prove semantic correctness"])


def probe_sequence_alignment(ev: Dict[str, Any]) -> Dict[str, Any]:
    if not ev.get("available"):
        return _finding("ROBOT_SEQUENCE_LENGTH_COMPATIBILITY", "NOT_ASSESSED", "EPISODE", {}, ["HDF5 unavailable"])
    expected = ev.get("expected_rlds_steps")
    n = ev.get("n_steps")
    if expected is None or n is None:
        return _finding("ROBOT_SEQUENCE_LENGTH_COMPATIBILITY", "NOT_ASSESSED", "EPISODE", {}, ["RLDS step count unavailable"])
    delta = int(n) - int(expected)
    # Observed DROID contract: HDF5 may have one terminal row absent from RLDS.
    # Length compatibility is not proof of per-sample alignment.
    status = "PASS" if delta in (0, 1) else "WARNING"
    return _finding("ROBOT_SEQUENCE_LENGTH_COMPATIBILITY", status, "EPISODE", {"h5_steps": int(n), "rlds_steps": int(expected), "delta": delta}, ["Length compatibility only; does not prove sample-level alignment", "Per-sample RLDS/HDF5 alignment remains NOT_ASSESSED without verified mapping", "Unmatched trailing rows excluded from BC eligibility without correspondence"])


def _integer_diff_source(a: np.ndarray):
    """Return an exact integer differencing source, widening only when required."""
    if a.dtype.kind == "u":
        if len(a) and int(a.max()) <= np.iinfo(np.int64).max:
            return a.astype(np.int64)
        return a.astype(object)
    if a.dtype.kind == "i":
        info = np.iinfo(a.dtype)
        if len(a) and (int(a.min()) < info.min // 2 or int(a.max()) > info.max // 2):
            return a.astype(object)
        return a
    return a.astype(np.float64)


def _classify_domain(arr: np.ndarray):
    a = np.asarray(arr)
    # Timestamps are analyzed in raw stored units; do not assume nanoseconds.
    # Integer timestamps use exact comparisons/differences; object dtype is used
    # only for values that cannot be represented safely in int64.
    src = _integer_diff_source(a) if a.dtype.kind in "iuf" else a.astype(np.float64)
    if src.dtype == object:
        d = np.array([int(src[i + 1]) - int(src[i]) for i in range(len(src) - 1)], dtype=object) if len(src) > 1 else np.array([], dtype=object)
    else:
        d = np.diff(src) if len(src) > 1 else np.array([], dtype=np.float64 if src.dtype.kind == "f" else src.dtype)
    finite_d = d[np.isfinite(d)] if len(d) and d.dtype.kind == "f" else d
    nonfinite_intervals = int(np.sum(~np.isfinite(d))) if len(d) and d.dtype.kind == "f" else 0
    out = {"n": int(len(a)), "decreases": int(np.sum(d < 0)) if len(d) else 0,
           "duplicate_transitions": int(np.sum(d == 0)) if len(d) else 0,
           "max_delta": float(np.max(finite_d)) if len(finite_d) else None,
           "min_delta": float(np.min(finite_d)) if len(finite_d) else None,
           "nonfinite_intervals": nonfinite_intervals,
           "plateaus": []}
    if len(a) and np.issubdtype(a.dtype, np.number):
        s = 0
        for i in range(1, len(a) + 1):
            if i == len(a) or a[i] != a[s]:
                L = i - s
                if L >= 2:
                    out["plateaus"].append({"start": s, "end": i - 1, "length": L, "value": a[s].item() if hasattr(a[s], "item") else a[s]})
                s = i
    return out, d


def probe_timestamps(ev: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not ev.get("available"):
        return [_finding("ROBOT_TIMESTAMP_DOMAIN_INTEGRITY", "NOT_ASSESSED", "EPISODE", {}, ["HDF5 unavailable"])]
    findings = []
    for domain, arr in ev.get("timestamp_domains", {}).items():
        a = np.asarray(arr)
        if a.size == 0 or a.ndim != 1 or a.dtype.kind not in "iuf":
            findings.append(_finding("ROBOT_TIMESTAMP_DOMAIN_INTEGRITY", "NOT_ASSESSED", "EPISODE", {"domain": domain, "shape": list(a.shape), "dtype": str(a.dtype), "units": "UNKNOWN"}, ["Empty, multidimensional, or unsupported timestamp domain; no interval calculation performed"], clock_domain=domain))
            continue
        if np.issubdtype(a.dtype, np.floating) and np.any(~np.isfinite(a)):
            findings.append(_finding("ROBOT_TIMESTAMP_DOMAIN_INTEGRITY", "FAIL", "EPISODE", {"domain": domain, "nonfinite_values": int(np.sum(~np.isfinite(a))), "units": "UNKNOWN"}, ["Non-finite timestamp domain rejected before differencing"], clock_domain=domain))
            continue
        stats, d = _classify_domain(a)
        scope = "SEGMENT" if stats["plateaus"] or stats["duplicate_transitions"] or stats["decreases"] else "EPISODE"
        status = "PASS"
        evidence = {"domain": domain, **{k: v for k, v in stats.items() if k != "plateaus"}, "plateau_count": len(stats["plateaus"]), "plateaus": stats["plateaus"][:10], "units": "UNKNOWN"}
        if stats["decreases"] or stats["nonfinite_intervals"]:
            status = "FAIL"
        elif stats["plateaus"]:
            sustained = any(p["length"] >= SUSTAINED_PLATEAU_MIN_LEN for p in stats["plateaus"])
            status = "WARNING"  # severity-aware; sustained plateau remains review, not rejection
            evidence["sustained_plateau"] = sustained
        elif stats["duplicate_transitions"]:
            status = "WARNING"
        findings.append(_finding("ROBOT_TIMESTAMP_DOMAIN_INTEGRITY", status, scope, evidence, ["Domains are independent clocks; no cross-domain comparison without sync mapping", "Raw-domain deltas only; absolute units not assumed"], clock_domain=domain))
    return findings or [_finding("ROBOT_TIMESTAMP_DOMAIN_INTEGRITY", "NOT_ASSESSED", "EPISODE", {}, ["No timestamp domains present"])]


def probe_sampling_intervals(ev: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    if not ev.get("available"):
        return [_finding("ROBOT_SAMPLING_INTERVAL", "NOT_ASSESSED", "EPISODE", {}, ["HDF5 unavailable"])]
    for domain, arr in ev.get("timestamp_domains", {}).items():
        if "robot_state" not in domain and "control" not in domain:
            continue
        a = np.asarray(arr)
        if a.size == 0 or a.ndim != 1 or a.dtype.kind not in "iuf":
            out.append(_finding("ROBOT_SAMPLING_INTERVAL", "NOT_ASSESSED", "EPISODE", {"domain": domain, "shape": list(a.shape), "dtype": str(a.dtype), "units": "UNKNOWN"}, ["Empty, multidimensional, or unsupported timestamp domain; no interval calculation performed"], clock_domain=domain))
            continue
        if np.issubdtype(a.dtype, np.floating) and np.any(~np.isfinite(a)):
            continue
        _, d = _classify_domain(a)
        if len(d) == 0:
            continue
        finite_d = d[np.isfinite(d)] if d.dtype.kind == "f" else d
        stats = {"domain": domain, "n_intervals": int(len(d)), "positive_intervals": int(np.sum(finite_d > 0)),
                 "min_delta": float(np.min(finite_d)) if len(finite_d) else None,
                 "max_delta": float(np.max(finite_d)) if len(finite_d) else None,
                 "median_delta": float(np.median(finite_d)) if len(finite_d) else None,
                 "p95_delta": float(np.percentile(finite_d, 95)) if len(finite_d) else None,
                 "cv": float(np.std(finite_d) / np.mean(finite_d)) if len(finite_d) and np.mean(finite_d) else None,
                 "units": "UNKNOWN"}
        out.append(_finding("ROBOT_SAMPLING_INTERVAL", "NOT_ASSESSED", "EPISODE", stats, ["Descriptive interval statistics only; no defensible pass/fail criterion or time unit established"], clock_domain=domain))
    return out or [_finding("ROBOT_SAMPLING_INTERVAL", "NOT_ASSESSED", "EPISODE", {}, ["No robot/control timestamp domains"])]


def probe_state_availability(ev: Dict[str, Any]) -> Dict[str, Any]:
    if not ev.get("available"):
        return _finding("ROBOT_STATE_AVAILABILITY", "NOT_ASSESSED", "EPISODE", {}, ["HDF5 unavailable"])
    ds = ev.get("datasets", {})
    present = [k for k in STATE_DATASETS if k in ds]
    missing = [k for k in STATE_DATASETS if k not in ds]
    status = "PASS" if all(k in ds for k in ["observation/robot_state/joint_positions", "observation/robot_state/joint_velocities", "observation/robot_state/cartesian_position", "observation/robot_state/gripper_position"]) else ("WARNING" if present else "NOT_ASSESSED")
    return _finding("ROBOT_STATE_AVAILABILITY", status, "EPISODE", {"present": present, "missing": missing}, ["Availability does not establish correctness or units"])


def probe_joint_cartesian_continuity(ev: Dict[str, Any]) -> Dict[str, Any]:
    if not ev.get("available"):
        return _finding("ROBOT_JOINT_CARTESIAN_CONTINUITY", "NOT_ASSESSED", "EPISODE", {}, ["HDF5 unavailable"])
    ds = ev.get("datasets", {})
    jp = ds.get("observation/robot_state/joint_positions")
    cp = ds.get("observation/robot_state/cartesian_position")
    if jp is None or cp is None or len(jp) < 2:
        return _finding("ROBOT_JOINT_CARTESIAN_CONTINUITY", "NOT_ASSESSED", "EPISODE", {}, ["Required state fields missing or too short"])
    bad = []
    for name, arr in (("joint_positions", jp), ("cartesian_position", cp)):
        if np.issubdtype(np.asarray(arr).dtype, np.floating) and np.any(~np.isfinite(arr)):
            bad.append({"field": name, "nonfinite": int(np.sum(~np.isfinite(arr)))})
    if bad:
        return _finding("ROBOT_JOINT_CARTESIAN_CONTINUITY", "NOT_ASSESSED", "EPISODE", {"nonfinite_fields": bad}, ["Non-finite state values make delta/percentile statistics misleading; see ROBOT_NUMERIC_FINITE"])
    dj = np.linalg.norm(np.diff(jp, axis=0), axis=1) if jp.ndim == 2 else np.array([])
    dc = np.linalg.norm(np.diff(cp, axis=0), axis=1) if cp.ndim == 2 else np.array([])
    evd = {"max_joint_l2_delta": float(np.max(dj)) if len(dj) else None, "max_cartesian_l2_delta": float(np.max(dc)) if len(dc) else None,
           "joint_delta_p95": float(np.percentile(dj, 95)) if len(dj) else None, "cartesian_delta_p95": float(np.percentile(dc, 95)) if len(dc) else None,
           "units": "UNKNOWN"}
    return _finding("ROBOT_JOINT_CARTESIAN_CONTINUITY", "NOT_ASSESSED", "EPISODE", evd, ["Descriptive continuity only; no robot threshold established", "Stationary repeats are legitimate", "No validated pass/fail criterion"])


def _constant_runs(arr: np.ndarray, min_len: int = FREEZE_RUN_MIN_LEN):
    if arr is None or arr.ndim != 2 or len(arr) < min_len:
        return []
    runs = []
    s = 0
    for i in range(1, len(arr)):
        if not np.array_equal(arr[i], arr[s]):
            if i - s >= min_len:
                runs.append((s, i - 1))
            s = i
    if len(arr) - s >= min_len:
        runs.append((s, len(arr) - 1))
    return runs


def _changes_in_slice(arr: Optional[np.ndarray], s: int, e: int) -> bool:
    if arr is None or len(arr) < 2:
        return False
    seg = arr[s:e + 1]
    return bool(len(seg) >= 2 and np.any(np.diff(seg, axis=0) != 0))


def probe_freeze_suspect(ev: Dict[str, Any]) -> Dict[str, Any]:
    if not ev.get("available"):
        return _finding("ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "NOT_ASSESSED", "EPISODE", {}, ["HDF5 unavailable"])
    ds = ev.get("datasets", {})
    jp = ds.get("observation/robot_state/joint_positions")
    jt = ds.get("action/joint_position")
    if jt is None:
        jt = ds.get("action/joint_velocity")
    if jp is None:
        return _finding("ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "NOT_ASSESSED", "EPISODE", {}, ["Joint-position field missing; no plateau assessment possible"])
    if len(jp) == 0:
        return _finding("ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "NOT_ASSESSED", "EPISODE", {}, ["Joint-position data empty; no plateau assessment possible"])
    if jp.ndim != 2:
        return _finding("ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "NOT_ASSESSED", "EPISODE", {"shape": list(jp.shape)}, ["Unsupported joint-position shape; expected 2D samples x joints"])
    if np.issubdtype(jp.dtype, np.floating) and np.any(~np.isfinite(jp)):
        return _finding("ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "NOT_ASSESSED", "EPISODE", {"nonfinite": int(np.sum(~np.isfinite(jp)))}, ["Non-finite joint-position values prevent reliable plateau assessment; see ROBOT_NUMERIC_FINITE"])
    evidence = {"segments_examined": 0, "constant_segments": 0, "corroborated_segments": 0, "inconclusive_segments": 0, "segments": []}
    runs = _constant_runs(jp)
    evidence["segments_examined"] = len(runs)
    evidence["constant_segments"] = len(runs)
    corroborated = []
    inconclusive = []
    command_field = "action/joint_position" if ds.get("action/joint_position") is not None else ("action/joint_velocity" if jt is not None else None)
    independent_channel_names = (
        "observation/robot_state/joint_velocities", "observation/robot_state/cartesian_position",
        "observation/robot_state/motor_torques_measured", "observation/robot_state/joint_torques_computed")
    for s, e in runs:
        seg_ev = {"start": s, "end": e, "length": e - s + 1,
                  "assessed_field": "observation/robot_state/joint_positions",
                  "command_field": command_field}
        command_changes = _changes_in_slice(jt, s, e)
        independent_changed = [name for name in independent_channel_names if _changes_in_slice(ds.get(name), s, e)]
        independent_changes = bool(independent_changed)
        seg_ev.update({"command_changes": command_changes, "command_changes_field": command_field if command_changes else None,
                       "independent_fields": independent_changed, "independent_channel_changes": independent_changes})
        if command_changes or independent_changes:
            corroborated.append(seg_ev)
        else:
            inconclusive.append(seg_ev)
    evidence["segments"] = (corroborated + inconclusive)[:20]
    evidence["corroborated_segments"] = len(corroborated)
    evidence["inconclusive_segments"] = len(inconclusive)
    if corroborated:
        return _finding("ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "WARNING", "SEGMENT", evidence, ["Constant measured-state segment with changing command/independent-channel evidence; review required, not automatic rejection"])
    if inconclusive:
        return _finding("ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "INCONCLUSIVE", "SEGMENT", evidence, ["Constant measured-state segment without corroboration; stationary behavior is legitimate and freeze is not established"])
    return _finding("ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "PASS", "EPISODE", evidence, ["No constant-state segment meeting minimum run length detected"])


def run_h5_probes(ev: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = [probe_container(ev), probe_numeric_finite(ev), probe_schema_dimensions(ev), probe_sequence_alignment(ev), probe_state_availability(ev), probe_joint_cartesian_continuity(ev), probe_freeze_suspect(ev)]
    out.extend(probe_timestamps(ev))
    out.extend(probe_sampling_intervals(ev))
    return out
