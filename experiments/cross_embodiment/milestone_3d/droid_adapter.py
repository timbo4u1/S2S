"""Milestone 3D.1 DROID ingestion adapter.

Translates local DROID HDF5 evidence into the generic normalized robot evidence
contract. This is the only Milestone 3D module that knows DROID field names.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

M3B = Path(__file__).resolve().parents[1] / "milestone_3b"
if str(M3B) not in sys.path:
    sys.path.insert(0, str(M3B))
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import robot_probes as droid_probes  # noqa: E402
import evidence_contract as ec  # noqa: E402

DROID_ADAPTER_VERSION = "3d.droid.1"
OBS_MAP = {
    "observation/robot_state/joint_positions": "joint_positions",
    "observation/robot_state/joint_velocities": "joint_velocities",
    "observation/robot_state/cartesian_position": "cartesian_position",
    "observation/robot_state/gripper_position": "gripper_position",
    "observation/robot_state/motor_torques_measured": "motor_torques",
    "observation/robot_state/joint_torques_computed": "joint_torques",
}
CMD_MAP = {
    "action/cartesian_position": "cartesian_position",
    "action/cartesian_velocity": "cartesian_velocity",
    "action/gripper_position": "gripper_position",
    "action/gripper_velocity": "gripper_velocity",
    "action/joint_position": "joint_position",
    "action/joint_velocity": "joint_velocity",
}
REQUIRED_OBSERVATIONS = {"joint_positions", "joint_velocities", "cartesian_position", "gripper_position"}
DECLARED_DROID_SCHEMA = sorted(set(OBS_MAP) | set(CMD_MAP) | {
    "observation/controller_info/controller_on", "observation/controller_info/failure",
    "observation/controller_info/movement_enabled", "observation/controller_info/success",
    "observation/timestamp/skip_action",
})
SEMANTICS = {
    "joint_positions": {"meaning": "reported_or_estimated_joint_state", "direct_sensor_measurement": "NOT_ASSUMED", "units": "UNKNOWN"},
    "joint_velocities": {"meaning": "reported_or_estimated_joint_rate_state", "direct_sensor_measurement": "NOT_ASSUMED", "units": "UNKNOWN"},
    "cartesian_position": {"meaning": "reported_or_estimated_cartesian_state", "direct_sensor_measurement": "NOT_ASSUMED", "units": "UNKNOWN", "coordinate_frame": "UNKNOWN"},
    "gripper_position": {"meaning": "reported_or_estimated_gripper_state", "direct_sensor_measurement": "NOT_ASSUMED", "units": "UNKNOWN"},
    "motor_torques": {"meaning": "reported_or_estimated_torque_state", "direct_sensor_measurement": "NOT_ASSUMED", "units": "UNKNOWN"},
    "joint_torques": {"meaning": "computed_or_estimated_torque_state", "direct_sensor_measurement": "NOT_ASSUMED", "units": "UNKNOWN"},
}
COMMAND_SEMANTICS = {k: {"meaning": "command_derived", "measured_state": False, "units": "UNKNOWN"} for k in CMD_MAP.values()}


def _desc(role: str, required: bool, tail: Optional[int], semantics: Dict[str, Any], source_path: str) -> Dict[str, Any]:
    out = {"role": role, "required": required, "expected_tail": tail, "units": "UNKNOWN",
           "semantics": semantics.get("meaning", "unknown"), "source": "DROID_HDF5_CONTRACT", "source_path": source_path}
    if semantics.get("coordinate_frame"):
        out["coordinate_frame"] = semantics["coordinate_frame"]
    return out


def _field_descriptors() -> Dict[str, Dict[str, Any]]:
    out = {}
    for src, dst in OBS_MAP.items():
        out[dst] = _desc("observation", dst in REQUIRED_OBSERVATIONS, droid_probes.EXACT_TAIL.get(src), SEMANTICS.get(dst, {}), src)
    for src, dst in CMD_MAP.items():
        out[dst] = _desc("command", False, droid_probes.EXACT_TAIL.get(src), COMMAND_SEMANTICS.get(dst, {}), src)
    for name in ("controller_on", "failure", "movement_enabled", "success"):
        out[f"controller_{name}"] = _desc("controller_info", False, None, {"meaning": "controller_status_metadata"}, f"observation/controller_info/{name}")
    out["skip_action"] = _desc("action_eligibility", False, None, {"meaning": "action_eligibility_metadata"}, "observation/timestamp/skip_action")
    return out


def _relationships(expected_rlds_steps: Optional[int], rlds_correspondence_verified: Optional[bool]) -> Dict[str, Any]:
    return {
        "sequence_compatibility": {
            "source_modality": "hdf5", "target_modality": "rlds", "allowed_deltas": [0, 1],
            "policy_source": "DROID_OBSERVED_LENGTH_COMPATIBILITY",
            "justification": "DROID v0.4.2 observed HDF5 may contain one terminal row absent from RLDS; length compatibility only",
            "verified": True,
            "limitations": ["does not prove sample-level alignment", "unmatched trailing rows excluded without correspondence"],
        },
        "rlds_h5_correspondence": {
            "modalities": ["rlds", "hdf5"], "verified": bool(rlds_correspondence_verified),
            "expected_steps": expected_rlds_steps, "policy_source": "VERIFIED_PAIR_POPULATION",
            "justification": "verified RLDS/HDF5 pair manifest", "limitations": ["does not prove per-sample alignment"],
        },
    }


def _modality_availability(acquisition_state: str, expected_rlds_steps: Optional[int], rlds_available: Optional[bool]) -> Dict[str, str]:
    out = {"hdf5": acquisition_state}
    if rlds_available is True or (rlds_available is None and expected_rlds_steps is not None):
        out["rlds"] = "AVAILABLE"
    elif rlds_available is False:
        out["rlds"] = "RAW_UNAVAILABLE"
    return out


def normalize_droid_evidence(ev: Dict[str, Any], *, episode_id: int, h5_path: str = "", sha256: str = "",
                             expected_rlds_steps: Optional[int] = None,
                             rlds_available: Optional[bool] = None,
                             rlds_correspondence_verified: Optional[bool] = None) -> Dict[str, Any]:
    available = bool(ev.get("available"))
    n_steps = int(ev.get("n_steps") or 0)
    acquisition_state = "AVAILABLE" if available and n_steps else ("PARTIAL" if available else "RAW_UNAVAILABLE")
    out = ec.base_evidence(
        episode_id=episode_id, available=available, acquisition_state=acquisition_state, n_steps=n_steps,
        source={"adapter": "droid_hdf5", "adapter_version": DROID_ADAPTER_VERSION,
                "dataset_id": "droid_raw_pilot", "path": h5_path, "source_kind": "hdf5_file",
                **({"sha256": sha256} if sha256 else {}),
                **({"error": ev.get("error")} if ev.get("error") else {})},
    )
    out.update({
        "expected_steps": expected_rlds_steps,
        "timestamp_domains": dict(ev.get("timestamp_domains") or {}),
        "camera_clock_domains": sorted((ev.get("camera_timestamp_domains") or {}).keys()),
        "clock_domains": list(ev.get("clock_domains") or []),
        "field_descriptors": _field_descriptors(),
        "relationships": _relationships(expected_rlds_steps, rlds_correspondence_verified),
        "modality_availability": _modality_availability(acquisition_state, expected_rlds_steps, rlds_available),
    })
    ds = ev.get("datasets") or {}
    observed_fields = []
    for src, dst in OBS_MAP.items():
        if src in ds:
            out["observations"][dst] = ds[src]; observed_fields.append(dst)
    for src, dst in CMD_MAP.items():
        if src in ds:
            out["commands"][dst] = ds[src]; observed_fields.append(dst)
    for name, arr in ds.items():
        if name.startswith("observation/controller_info/"):
            out["controller_info"][f"controller_{name.rsplit('/', 1)[-1]}"] = arr
        elif name == "observation/timestamp/skip_action":
            out["action_eligibility"]["skip_action"] = arr
    semantics = {k: dict(v) for k, v in SEMANTICS.items() if k in out["observations"]}
    semantics.update({k: dict(v) for k, v in COMMAND_SEMANTICS.items() if k in out["commands"]})
    semantics["_declared_droid_schema"] = DECLARED_DROID_SCHEMA
    semantics["_observed_generic_fields"] = sorted(observed_fields)
    semantics["_observed_droid_paths"] = sorted(k for k in ds if k in set(OBS_MAP) | set(CMD_MAP) | {
        "observation/controller_info/controller_on", "observation/controller_info/failure",
        "observation/controller_info/movement_enabled", "observation/controller_info/success",
        "observation/timestamp/skip_action"})
    semantics["clock_domains"] = {d: {"units": "UNKNOWN", "source": "droid_hdf5:observation/timestamp", "sync_mapping": "NONE_VERIFIED"}
                                  for d in out["clock_domains"]}
    semantics["camera_clock_domains"] = {d: {"kind": "camera_timestamp", "units": "UNKNOWN", "sync_mapping": "NONE_VERIFIED"}
                                         for d in out["camera_clock_domains"]}
    semantics["action_eligibility"] = {"skip_action": {"meaning": "action_eligibility_metadata", "clock_domain": False, "units": "UNKNOWN"}}
    semantics["controller_info"] = {"meaning": "controller_status_metadata", "units": "UNKNOWN"}
    out["field_semantics"] = semantics
    out["locators"]["source_refs"] = [{"kind": "hdf5", "path": h5_path, "sha256": sha256, "episode_id": str(episode_id)}]
    ec.validate_normalized_evidence(out)
    return out


def load_droid_episode(h5_path: str, *, episode_id: int, expected_rlds_steps: Optional[int] = None,
                       rlds_available: Optional[bool] = None,
                       rlds_correspondence_verified: Optional[bool] = None,
                       sha256: str = "") -> Dict[str, Any]:
    return normalize_droid_evidence(
        droid_probes.load_h5_episode(h5_path), episode_id=episode_id, h5_path=h5_path, sha256=sha256,
        expected_rlds_steps=expected_rlds_steps, rlds_available=rlds_available,
        rlds_correspondence_verified=rlds_correspondence_verified)
