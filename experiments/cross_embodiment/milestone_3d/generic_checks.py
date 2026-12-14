"""Milestone 3D generic robot diagnostic checks.

Consumes only the normalized robot evidence contract. No dataset loader,
HDF5/RLDS path, or source-specific field name is used here.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

SUSTAINED_PLATEAU_MIN_LEN = 5
FREEZE_RUN_MIN_LEN = 5
INDEPENDENT_OBSERVATION_FIELDS = (
    "joint_velocities", "cartesian_position", "motor_torques", "joint_torques")


def _finding(rule: str, status: str, scope: str, evidence: Dict[str, Any], limitations: List[str], clock_domain: Optional[str] = None):
    return {"check_id": rule, "status": status, "scope": scope, "evidence": evidence,
            "limitations": limitations, "clock_domain": clock_domain, "units": "UNKNOWN",
            "threshold_source": "NOT_ESTABLISHED"}


def _arrays(ev):
    out = {}
    for section in ("observations", "commands", "controller_info", "action_eligibility"):
        for k, v in (ev.get(section) or {}).items():
            out[f"{section}/{k}"] = v
    for k, v in (ev.get("timestamp_domains") or {}).items():
        out[f"timestamp_domains/{k}"] = v
    return out


def _numeric_arrays(ev):
    return {k: v for k, v in _arrays(ev).items() if not k.startswith("timestamp_domains/")}


def _descriptor_fields(ev):
    section_for_role = {"observation": "observations", "command": "commands",
                        "controller_info": "controller_info", "action_eligibility": "action_eligibility"}
    out = []
    for name, desc in (ev.get("field_descriptors") or {}).items():
        if not isinstance(desc, dict):
            continue
        section = section_for_role.get(desc.get("role"))
        if section is None:
            continue
        if (ev.get(section) or {}).get(name) is not None:
            out.append((section, name, desc))
    return out


def _mark(f: Dict[str, Any], reason: str) -> Dict[str, Any]:
    f["status"] = "NOT_ASSESSED"; f["not_assessed_reason"] = reason
    f["evidence"] = dict(f.get("evidence") or {}); f["evidence"]["guard"] = reason
    f["limitations"] = list(f.get("limitations") or []) + ["Empty or insufficient input; diagnostic not assessed"]
    return f


def _guards(ev: Dict[str, Any], findings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    n_steps = int(ev.get("n_steps") or 0)
    arrays = _arrays(ev)
    numeric = _numeric_arrays(ev)
    ts = ev.get("timestamp_domains") or {}
    empty = (not ev.get("available")) or n_steps == 0 or not numeric
    inspected_numeric = sum(1 for a in numeric.values() if np.issubdtype(np.asarray(a).dtype, np.floating))
    inspected_schema = sum(1 for _s, _n, d in _descriptor_fields(ev)
                           if d.get("expected_tail") is not None or d.get("expected_shape") is not None)
    any_ts = any(len(np.asarray(a)) > 0 for a in ts.values())
    for f in findings:
        cid = f["check_id"]
        if cid == "ROBOT_CONTAINER_INTEGRITY":
            continue
        if empty:
            _mark(f, "EMPTY_OR_INSUFFICIENT_INPUT"); continue
        if cid == "ROBOT_NUMERIC_FINITE" and inspected_numeric == 0:
            _mark(f, "NO_INSPECTED_NUMERIC_FIELDS")
        elif cid == "ROBOT_SCHEMA_DIMENSIONS" and inspected_schema == 0:
            _mark(f, "NO_INSPECTED_SCHEMA_FIELDS")
        elif cid == "ROBOT_SEQUENCE_LENGTH_COMPATIBILITY" and n_steps == 0:
            _mark(f, "EMPTY_OR_ZERO_SAMPLE_EPISODE")
        elif cid in {"ROBOT_TIMESTAMP_DOMAIN_INTEGRITY", "ROBOT_CAMERA_TIMESTAMP_INTEGRITY"}:
            n = (f.get("evidence") or {}).get("n")
            if n is None or int(n) < 2:
                _mark(f, "INSUFFICIENT_TIMESTAMP_SAMPLES")
        elif cid == "ROBOT_SAMPLING_INTERVAL" and not any_ts:
            _mark(f, "NO_TIMESTAMP_SAMPLES")
    return findings


def probe_container(ev):
    if not ev.get("available"):
        return _finding("ROBOT_CONTAINER_INTEGRITY", "NOT_ASSESSED", "EPISODE", {"error": ev.get("source", {}).get("error")}, ["Acquisition container unavailable; not a quality rejection"])
    return _finding("ROBOT_CONTAINER_INTEGRITY", "PASS", "EPISODE", {"n_steps": ev.get("n_steps"), "acquisition_state": ev.get("acquisition_state")}, ["Container validity does not establish motion quality"])


def probe_numeric_finite(ev):
    if not ev.get("available"):
        return _finding("ROBOT_NUMERIC_FINITE", "NOT_ASSESSED", "EPISODE", {}, ["Evidence unavailable"])
    bad = []
    for name, arr in _arrays(ev).items():
        a = np.asarray(arr)
        if np.issubdtype(a.dtype, np.floating):
            n_bad = int(np.sum(~np.isfinite(a)))
            if n_bad:
                bad.append({"field": name, "nonfinite": n_bad})
    return _finding("ROBOT_NUMERIC_FINITE", "FAIL" if bad else "PASS", "EPISODE", {"nonfinite_fields": bad}, ["Finite check does not detect wrong-but-finite values"])


def probe_schema_dimensions(ev):
    if not ev.get("available"):
        return _finding("ROBOT_SCHEMA_DIMENSIONS", "NOT_ASSESSED", "EPISODE", {}, ["Evidence unavailable"])
    n = int(ev.get("n_steps") or 0); mism = []; inspected = 0; unknown_dim_fields = []
    for section, name, desc in _descriptor_fields(ev):
        exp_tail = desc.get("expected_tail"); exp_shape = desc.get("expected_shape")
        if exp_tail is None and exp_shape is None:
            unknown_dim_fields.append(f"{section}/{name}")
            continue
        inspected += 1
        a = np.asarray((ev.get(section) or {})[name])
        field = f"{section}/{name}"
        if exp_shape is not None:
            expected = [n if d == "n_steps" else d for d in exp_shape]
            if list(a.shape) != expected:
                mism.append({"field": field, "shape": list(a.shape), "expected_shape": expected})
            continue
        if a.ndim == 1:
            if exp_tail != 1 or a.shape[0] != n:
                mism.append({"field": field, "shape": list(a.shape), "expected_tail": exp_tail})
        elif a.ndim == 2:
            if a.shape[0] != n or a.shape[1] != exp_tail:
                mism.append({"field": field, "shape": list(a.shape), "expected": [n, exp_tail]})
        else:
            mism.append({"field": field, "shape": list(a.shape), "ndim": a.ndim})
    if inspected == 0:
        return _finding("ROBOT_SCHEMA_DIMENSIONS", "NOT_ASSESSED", "EPISODE", {"unknown_dimension_fields": unknown_dim_fields[:20]}, ["No adapter-established field dimensions; shape comparison not assessed"])
    return _finding("ROBOT_SCHEMA_DIMENSIONS", "FAIL" if mism else "PASS", "EPISODE", {"mismatches": mism[:20], "unknown_dimension_fields": unknown_dim_fields[:20]}, ["Checks only adapter-declared dimensions; unknown dimensions are not failed", "Does not prove semantic correctness"])


def probe_sequence_compatibility(ev):
    if not ev.get("available"):
        return _finding("ROBOT_SEQUENCE_LENGTH_COMPATIBILITY", "NOT_ASSESSED", "EPISODE", {}, ["Evidence unavailable"])
    expected = ev.get("expected_steps"); n = ev.get("n_steps")
    policy = (ev.get("relationships") or {}).get("sequence_compatibility")
    if expected is None or n is None:
        return _finding("ROBOT_SEQUENCE_LENGTH_COMPATIBILITY", "NOT_ASSESSED", "EPISODE", {}, ["Corresponding step count unavailable"])
    if not isinstance(policy, dict) or not policy.get("verified") or not policy.get("allowed_deltas"):
        return _finding("ROBOT_SEQUENCE_LENGTH_COMPATIBILITY", "NOT_ASSESSED", "EPISODE", {"policy_present": isinstance(policy, dict)}, ["No verified adapter-supplied sequence compatibility policy"])
    delta = int(n) - int(expected); allowed = set(policy["allowed_deltas"])
    status = "PASS" if delta in allowed else "WARNING"
    return _finding("ROBOT_SEQUENCE_LENGTH_COMPATIBILITY", status, "EPISODE",
                    {"source_steps": int(n), "target_steps": int(expected), "delta": delta,
                     "source_modality": policy.get("source_modality"), "target_modality": policy.get("target_modality"),
                     "allowed_deltas": sorted(allowed), "policy_source": policy.get("policy_source"),
                     "verified": bool(policy.get("verified"))},
                    list(policy.get("limitations") or []) + ["Length compatibility only; does not prove sample-level alignment", "Per-sample alignment remains NOT_ASSESSED without verified mapping"])


def _integer_diff_source(a):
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


def _classify_domain(arr):
    a = np.asarray(arr)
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
           "nonfinite_intervals": nonfinite_intervals, "plateaus": []}
    if len(a) and np.issubdtype(a.dtype, np.number):
        s = 0
        for i in range(1, len(a) + 1):
            if i == len(a) or a[i] != a[s]:
                L = i - s
                if L >= 2:
                    out["plateaus"].append({"start": s, "end": i - 1, "length": L, "value": a[s].item() if hasattr(a[s], "item") else a[s]})
                s = i
    return out, d


def probe_timestamps(ev):
    if not ev.get("available"):
        return [_finding("ROBOT_TIMESTAMP_DOMAIN_INTEGRITY", "NOT_ASSESSED", "EPISODE", {}, ["Evidence unavailable"])]
    camera = set(ev.get("camera_clock_domains") or [])
    findings = []
    for domain, arr in (ev.get("timestamp_domains") or {}).items():
        cid = "ROBOT_CAMERA_TIMESTAMP_INTEGRITY" if domain in camera else "ROBOT_TIMESTAMP_DOMAIN_INTEGRITY"
        a = np.asarray(arr)
        if a.size == 0 or a.ndim != 1 or a.dtype.kind not in "iuf":
            findings.append(_finding(cid, "NOT_ASSESSED", "EPISODE", {"domain": domain, "shape": list(a.shape), "dtype": str(a.dtype), "units": "UNKNOWN"}, ["Empty, multidimensional, or unsupported timestamp domain; no interval calculation performed"], clock_domain=domain)); continue
        if np.issubdtype(a.dtype, np.floating) and np.any(~np.isfinite(a)):
            findings.append(_finding(cid, "FAIL", "EPISODE", {"domain": domain, "nonfinite_values": int(np.sum(~np.isfinite(a))), "units": "UNKNOWN"}, ["Non-finite timestamp domain rejected before differencing"], clock_domain=domain)); continue
        stats, _ = _classify_domain(a)
        scope = "SEGMENT" if stats["plateaus"] or stats["duplicate_transitions"] or stats["decreases"] else "EPISODE"
        status = "PASS"; evidence = {"domain": domain, **{k: v for k, v in stats.items() if k != "plateaus"}, "plateau_count": len(stats["plateaus"]), "plateaus": stats["plateaus"][:10], "units": "UNKNOWN"}
        if stats["decreases"] or stats["nonfinite_intervals"]:
            status = "FAIL"
        elif stats["plateaus"] or stats["duplicate_transitions"]:
            status = "WARNING"; evidence["sustained_plateau"] = any(p["length"] >= SUSTAINED_PLATEAU_MIN_LEN for p in stats["plateaus"])
        findings.append(_finding(cid, status, scope, evidence, ["Domains are independent clocks; no cross-domain comparison without sync mapping", "Raw-domain deltas only; absolute units not assumed"], clock_domain=domain))
    return findings or [_finding("ROBOT_TIMESTAMP_DOMAIN_INTEGRITY", "NOT_ASSESSED", "EPISODE", {}, ["No timestamp domains present"])]


def probe_sampling_intervals(ev):
    if not ev.get("available"):
        return [_finding("ROBOT_SAMPLING_INTERVAL", "NOT_ASSESSED", "EPISODE", {}, ["Evidence unavailable"])]
    out = []
    clock_meta = (ev.get("field_semantics") or {}).get("clock_domains") or {}
    if not isinstance(clock_meta, dict):
        clock_meta = {}
    clock_roles = ev.get("clock_roles") or {}
    if not isinstance(clock_roles, dict):
        clock_roles = {}
    sampling_roles = {"robot_state", "control", "sampling"}
    for domain, arr in (ev.get("timestamp_domains") or {}).items():
        explicit = clock_roles.get(domain)
        if explicit is None:
            meta = clock_meta.get(domain)
            explicit = meta.get("role") if isinstance(meta, dict) else None
        if isinstance(explicit, str) and explicit.strip():
            if explicit not in sampling_roles:
                continue
        elif "robot_state" not in domain and "control" not in domain:
            continue
        a = np.asarray(arr)
        if a.size == 0 or a.ndim != 1 or a.dtype.kind not in "iuf" or (np.issubdtype(a.dtype, np.floating) and np.any(~np.isfinite(a))):
            out.append(_finding("ROBOT_SAMPLING_INTERVAL", "NOT_ASSESSED", "EPISODE", {"domain": domain, "units": "UNKNOWN"}, ["Empty, multidimensional, non-finite, or unsupported timestamp domain"], clock_domain=domain)); continue
        _, d = _classify_domain(a)
        if len(d) == 0:
            continue
        fd = d[np.isfinite(d)] if d.dtype.kind == "f" else d
        out.append(_finding("ROBOT_SAMPLING_INTERVAL", "NOT_ASSESSED", "EPISODE", {"domain": domain, "n_intervals": int(len(d)), "min_delta": float(np.min(fd)) if len(fd) else None, "max_delta": float(np.max(fd)) if len(fd) else None, "median_delta": float(np.median(fd)) if len(fd) else None, "units": "UNKNOWN"}, ["Descriptive interval statistics only; no defensible pass/fail criterion or time unit established"], clock_domain=domain))
    return out or [_finding("ROBOT_SAMPLING_INTERVAL", "NOT_ASSESSED", "EPISODE", {}, ["No timestamp domains with an adapter-declared sampling role or robot/control identifier"])]


def _constant_runs(arr, min_len=FREEZE_RUN_MIN_LEN):
    if arr is None:
        return []
    a = np.asarray(arr)
    if a.ndim != 2 or len(a) < min_len:
        return []
    runs = []; s = 0
    for i in range(1, len(a)):
        if not np.array_equal(a[i], a[s]):
            if i - s >= min_len:
                runs.append((s, i - 1))
            s = i
    if len(a) - s >= min_len:
        runs.append((s, len(a) - 1))
    return runs


def _changes_in_slice(arr, s, e):
    if arr is None:
        return False
    a = np.asarray(arr)
    if len(a) < 2:
        return False
    seg = a[s:e + 1]
    return bool(len(seg) >= 2 and np.any(np.diff(seg, axis=0) != 0))


def probe_state_availability(ev):
    if not ev.get("available"):
        return _finding("ROBOT_STATE_AVAILABILITY", "NOT_ASSESSED", "EPISODE", {}, ["Evidence unavailable"])
    obs = ev.get("observations") or {}
    required = [name for name, desc in (ev.get("field_descriptors") or {}).items()
                if isinstance(desc, dict) and desc.get("role") == "observation" and desc.get("required")]
    if not required:
        return _finding("ROBOT_STATE_AVAILABILITY", "NOT_ASSESSED", "EPISODE", {"required": []}, ["Adapter supplied no required observation fields"])
    present = [k for k in required if k in obs]; missing = [k for k in required if k not in obs]
    optional_present = sorted(k for k in obs if k not in required)
    status = "PASS" if not missing else ("WARNING" if present else "NOT_ASSESSED")
    return _finding("ROBOT_STATE_AVAILABILITY", status, "EPISODE", {"required": required, "present": present, "missing": missing, "optional_present": optional_present}, ["Availability does not establish correctness or units", "Required fields come from adapter field descriptors"])


def probe_continuity(ev):
    if not ev.get("available"):
        return _finding("ROBOT_JOINT_CARTESIAN_CONTINUITY", "NOT_ASSESSED", "EPISODE", {}, ["Evidence unavailable"])
    obs = ev.get("observations") or {}
    jp = obs.get("joint_positions"); cp = obs.get("cartesian_position")
    if jp is None or cp is None or len(jp) < 2:
        return _finding("ROBOT_JOINT_CARTESIAN_CONTINUITY", "NOT_ASSESSED", "EPISODE", {}, ["Required state fields missing or too short"])
    bad = []
    for name, arr in (("joint_positions", jp), ("cartesian_position", cp)):
        a = np.asarray(arr)
        if np.issubdtype(a.dtype, np.floating) and np.any(~np.isfinite(a)):
            bad.append({"field": name, "nonfinite": int(np.sum(~np.isfinite(a)))})
    if bad:
        return _finding("ROBOT_JOINT_CARTESIAN_CONTINUITY", "NOT_ASSESSED", "EPISODE", {"nonfinite_fields": bad}, ["Non-finite state values make delta/percentile statistics misleading"])
    dj = np.linalg.norm(np.diff(np.asarray(jp), axis=0), axis=1) if np.asarray(jp).ndim == 2 else np.array([])
    dc = np.linalg.norm(np.diff(np.asarray(cp), axis=0), axis=1) if np.asarray(cp).ndim == 2 else np.array([])
    return _finding("ROBOT_JOINT_CARTESIAN_CONTINUITY", "NOT_ASSESSED", "EPISODE", {"max_joint_l2_delta": float(np.max(dj)) if len(dj) else None, "max_cartesian_l2_delta": float(np.max(dc)) if len(dc) else None, "units": "UNKNOWN"}, ["Descriptive continuity only; no robot threshold established", "Stationary repeats are legitimate"])


def probe_plateau(ev):
    if not ev.get("available"):
        return _finding("ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "NOT_ASSESSED", "EPISODE", {}, ["Evidence unavailable"])
    obs = ev.get("observations") or {}; cmd = ev.get("commands") or {}
    jp = obs.get("joint_positions")
    jt = cmd.get("joint_position") if cmd.get("joint_position") is not None else cmd.get("joint_velocity")
    if jp is None:
        return _finding("ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "NOT_ASSESSED", "EPISODE", {}, ["Joint-position field missing; no plateau assessment possible"])
    jp = np.asarray(jp)
    if len(jp) == 0:
        return _finding("ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "NOT_ASSESSED", "EPISODE", {}, ["Joint-position data empty; no plateau assessment possible"])
    if jp.ndim != 2:
        return _finding("ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "NOT_ASSESSED", "EPISODE", {"shape": list(jp.shape)}, ["Unsupported joint-position shape; expected 2D samples x joints"])
    if np.issubdtype(jp.dtype, np.floating) and np.any(~np.isfinite(jp)):
        return _finding("ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "NOT_ASSESSED", "EPISODE", {"nonfinite": int(np.sum(~np.isfinite(jp)))}, ["Non-finite joint-position values prevent reliable plateau assessment"])
    command_field = "commands/joint_position" if cmd.get("joint_position") is not None else ("commands/joint_velocity" if jt is not None else None)
    evidence = {"segments_examined": 0, "constant_segments": 0, "corroborated_segments": 0, "inconclusive_segments": 0, "segments": []}
    runs = _constant_runs(jp); evidence["segments_examined"] = len(runs); evidence["constant_segments"] = len(runs)
    corroborated = []; inconclusive = []
    for s, e in runs:
        seg_ev = {"start": s, "end": e, "length": e - s + 1, "assessed_field": "observations/joint_positions", "command_field": command_field}
        command_changes = _changes_in_slice(jt, s, e)
        independent_changed = [f"observations/{name}" for name in INDEPENDENT_OBSERVATION_FIELDS if _changes_in_slice(obs.get(name), s, e)]
        seg_ev.update({"command_changes": command_changes, "command_changes_field": command_field if command_changes else None,
                       "independent_fields": independent_changed, "independent_channel_changes": bool(independent_changed)})
        (corroborated if command_changes or independent_changed else inconclusive).append(seg_ev)
    evidence["segments"] = (corroborated + inconclusive)[:20]
    evidence["corroborated_segments"] = len(corroborated); evidence["inconclusive_segments"] = len(inconclusive)
    if corroborated:
        return _finding("ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "WARNING", "SEGMENT", evidence, ["Constant state segment with changing command/independent-channel evidence; review required, not automatic rejection"])
    if inconclusive:
        return _finding("ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "INCONCLUSIVE", "SEGMENT", evidence, ["Constant state segment without corroboration; stationary behavior is legitimate"])
    return _finding("ROBOT_JOINT_STATE_SEGMENT_PLATEAU", "PASS", "EPISODE", evidence, ["No constant-state segment meeting minimum run length detected"])


def run_generic_checks(ev):
    findings = [probe_container(ev), probe_numeric_finite(ev), probe_schema_dimensions(ev), probe_sequence_compatibility(ev), probe_state_availability(ev), probe_continuity(ev), probe_plateau(ev)]
    findings.extend(probe_timestamps(ev)); findings.extend(probe_sampling_intervals(ev))
    out = []
    for f in findings:
        if f.get("status") == "INCONCLUSIVE":
            f["status"] = "NOT_ASSESSED"; f["not_assessed_reason"] = "INCONCLUSIVE"
        out.append(f)
    return _guards(ev, out)
