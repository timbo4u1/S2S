"""Milestone 3E.2 ALOHA Mobile Cabinet ingestion adapter.

Translates local LeRobot parquet evidence for ``lerobot/aloha_mobile_cabinet``
(revision pinned by the Milestone 3E.1 audit) into the generic normalized robot
evidence contract v1.3.0. This is the only Milestone 3E module that knows
ALOHA/LeRobot field names and is independent of all other dataset adapters.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
CE = HERE.parent
M3D = CE / "milestone_3d"
M3E1 = CE / "milestone_3e1"
for p in (str(CE), str(M3D), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import evidence_contract as ec  # noqa: E402

ALOHA_ADAPTER_VERSION = "3e.aloha.1"
DATASET_ID = "aloha_mobile_cabinet"
HF_REVISION = "7a752b39f7e69de7e38aee485a6bab07528a061a"
HF_URL = "https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet"

# Exact motor ordering published in meta/info.json features.*.names.motors.
MOTOR_NAMES = [
    "left_waist", "left_shoulder", "left_elbow", "left_forearm_roll",
    "left_wrist_angle", "left_wrist_rotate", "left_gripper",
    "right_waist", "right_shoulder", "right_elbow", "right_forearm_roll",
    "right_wrist_angle", "right_wrist_rotate", "right_gripper",
]
STATE_DIM = 14
LEFT_GRIPPER_INDEX = 6
RIGHT_GRIPPER_INDEX = 13

OBS_MAP = {
    "observation.state": "joint_state",
    "observation.effort": "effort",
}
CMD_MAP = {"action": "action"}
CAMERA_STREAMS = [
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
]
ROBOT_CLOCK_DOMAIN = "robot_state/episode_elapsed_s"
DATA_REL_PATH = "data/chunk-000/file-000.parquet"
EPISODES_REL_PATH = "meta/episodes/chunk-000/file-000.parquet"
INFO_REL_PATH = "meta/info.json"
DECLARED_REMOTE_VIDEO_FILES = 6
LOCAL_VIDEO_FILES = ["videos/observation.images.cam_left_wrist/chunk-000/file-001.mp4"]

SEMANTICS = {
    "joint_state": "reported_or_estimated_robot_state_units_unverified",
    "effort": "motor_effort_physical_semantics_unresolved_units_unknown",
    "action": "action_vector_controller_semantics_unverified_units_unknown",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified_source_files(manifest_path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Return {repo_relative_path: {size_bytes, sha256}} from the 3E.1 audit manifest."""
    manifest_path = manifest_path or (M3E1 / "reproducibility_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    prefix = "experiments/cross_embodiment/milestone_3e1/downloads/"
    out = {}
    for rel, meta in (manifest.get("downloaded_files") or {}).items():
        if rel.startswith(prefix):
            out[rel[len(prefix):]] = meta
    return out


def verify_input_hashes(downloads_dir: Path, rel_paths: List[str],
                       manifest_path: Optional[Path] = None) -> Dict[str, str]:
    """Verify local files against the 3E.1 audit manifest; raise on mismatch."""
    expected = verified_source_files(manifest_path)
    hashes = {}
    for rel in rel_paths:
        local = downloads_dir / rel
        if not local.exists():
            raise FileNotFoundError(f"required ALOHA source file missing: {local}")
        actual = _sha256_file(local)
        want = (expected.get(rel) or {}).get("sha256")
        if want and actual != want:
            raise ValueError(f"sha256 mismatch for {rel}: {actual} != {want}")
        hashes[rel] = actual
    return hashes


def _desc(role: str, required: bool, tail: Optional[int], semantics: str,
          source_path: str) -> Dict[str, Any]:
    return {"role": role, "required": required, "expected_tail": tail, "units": "UNKNOWN",
            "semantics": semantics, "source": "ALOHA_LEROBOT_PARQUET_CONTRACT",
            "source_path": source_path}


def _field_descriptors() -> Dict[str, Dict[str, Any]]:
    out = {}
    for src, dst in OBS_MAP.items():
        out[dst] = _desc("observation", dst == "joint_state", STATE_DIM, SEMANTICS[dst], src)
    for src, dst in CMD_MAP.items():
        out[dst] = _desc("command", False, STATE_DIM, SEMANTICS[dst], src)
    out["next_done"] = _desc("action_eligibility", False, 1,
                             "episode_terminal_flag", "next.done")
    return out


def _modality_availability(parquet_state: str) -> Dict[str, str]:
    out = {"parquet_robot_state_action": parquet_state}
    for cam in CAMERA_STREAMS:
        # Episode-level camera payload availability requires verified
        # episode-mapped local video evidence. The single downloaded video
        # file has unmapped episode coverage, so no episode can claim camera
        # payload locally. Dataset-level coverage is recorded separately in
        # field_semantics.video_acquisition_coverage.
        out[f"camera_{cam}"] = "RAW_UNAVAILABLE"
    return out


def _relationships() -> Dict[str, Any]:
    return {}


def _field_semantics(episode_meta: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "motor_channel_names": list(MOTOR_NAMES),
        "motor_channel_order_source": "meta/info.json features.*.names.motors",
        "channel_layout": "indices 0-6 left arm (waist, shoulder, elbow, forearm_roll, wrist_angle, wrist_rotate, gripper); indices 7-13 right arm same order",
        "gripper_channel_indices": [LEFT_GRIPPER_INDEX, RIGHT_GRIPPER_INDEX],
        "units": "UNKNOWN",
        "observation.state": {"source_feature": "observation.state",
                              "meaning": "reported_or_estimated_robot_state",
                              "direct_sensor_measurement": "NOT_ASSUMED", "units": "UNKNOWN"},
        "observation.effort": {"source_feature": "observation.effort",
                               "meaning": "motor_effort_physical_semantics_unresolved",
                               "units": "UNKNOWN"},
        "action": {"source_feature": "action",
                   "meaning": "action_vector_controller_semantics_unverified",
                   "units": "UNKNOWN"},
        "timestamp": {"source_feature": "timestamp", "units": "seconds_inferred",
                      "reset_per_episode": True, "sync_mapping": "NONE_VERIFIED"},
        "camera_streams": {cam: {"role": "camera", "codec": "av1", "resolution": [480, 640, 3],
                                 "fps": 50, "clock": "independent_video_clock",
                                 "dataset_level_availability": "PARTIAL",
                                 "episode_level_availability": "RAW_UNAVAILABLE",
                                 "sync_mapping_to_robot_clock": "NONE_VERIFIED"}
                           for cam in CAMERA_STREAMS},
        "video_acquisition_coverage": {
            "dataset_level": "PARTIAL",
            "declared_remote_video_files": DECLARED_REMOTE_VIDEO_FILES,
            "local_video_files": list(LOCAL_VIDEO_FILES),
            "episode_mapping": "UNMAPPED",
            "note": ("Only one of six declared video files is local and its episode "
                     "coverage is unmapped; no episode-level camera payload is claimed. "
                     "Camera timestamp evidence and camera-to-robot synchronization are "
                     "not assessed."),
        },
        "clock_domains": {ROBOT_CLOCK_DOMAIN: {"units": "seconds_inferred",
                                               "source": "data/chunk-000/file-000.parquet:timestamp",
                                               "sync_mapping": "NONE_VERIFIED", "role": "robot_state"}},
        "episode_metadata": episode_meta,
    }


def _validate_input_record(ev: Any) -> None:
    if not isinstance(ev, dict):
        raise ValueError("normalize_aloha_evidence ev must be a dict")
    for key in ("available", "n_steps"):
        if key not in ev:
            raise ValueError(f"normalize_aloha_evidence missing required key {key!r}")
    if not isinstance(ev["available"], bool):
        raise ValueError("normalize_aloha_evidence available must be boolean")
    n_steps = ev["n_steps"]
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 0:
        raise ValueError("normalize_aloha_evidence n_steps must be a non-negative integer")
    datasets = ev.get("datasets")
    if ev["available"]:
        if not isinstance(datasets, dict):
            raise ValueError("normalize_aloha_evidence available evidence requires a datasets object")
    else:
        if n_steps != 0:
            raise ValueError("normalize_aloha_evidence unavailable evidence must have n_steps=0")
        if datasets:
            raise ValueError("normalize_aloha_evidence unavailable evidence must not contain a data payload")


def normalize_aloha_evidence(ev: Dict[str, Any], *, episode_id: int, parquet_path: str,
                             parquet_sha256: str = "", parquet_uri: str = "",
                             episode_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Normalize one ALOHA episode record into the generic evidence contract.

    ``ev`` is a per-episode record produced by :func:`load_aloha_episode` or a
    caller-supplied ``{"available": False, "error": ...}`` acquisition failure.
    ``parquet_path`` is the dataset-relative provenance path (not a filesystem
    path); the revision-pinned ``parquet_uri`` carries remote resolvability.
    """
    _validate_input_record(ev)
    available = ev["available"]
    n_steps = ev["n_steps"]
    acquisition_state = "AVAILABLE" if available and n_steps else ("PARTIAL" if available else "RAW_UNAVAILABLE")
    meta = dict(episode_meta or ev.get("episode_meta") or {})
    out = ec.base_evidence(
        episode_id=episode_id, available=available, acquisition_state=acquisition_state,
        n_steps=n_steps,
        source={"adapter": "aloha_lerobot_parquet", "adapter_version": ALOHA_ADAPTER_VERSION,
                "dataset_id": DATASET_ID, "path": parquet_path, "source_kind": "lerobot_parquet",
                "revision": HF_REVISION,
                **({"uri": parquet_uri} if parquet_uri else {}),
                **({"sha256": parquet_sha256} if parquet_sha256 else {}),
                **({"error": ev.get("error")} if ev.get("error") else {})},
    )
    if available:
        ds = ev.get("datasets") or {}
    else:
        ds = {}
    timestamp = ds.get("timestamp") if ds.get("timestamp") is not None else ev.get("timestamp")
    out.update({
        "expected_steps": None,
        "timestamp_domains": {ROBOT_CLOCK_DOMAIN: timestamp} if available else {},
        "camera_clock_domains": [],
        "clock_domains": [ROBOT_CLOCK_DOMAIN] if available else [],
        "clock_roles": {ROBOT_CLOCK_DOMAIN: "robot_state"} if available else {},
        "field_descriptors": _field_descriptors(),
        "relationships": _relationships(),
        "modality_availability": _modality_availability(acquisition_state),
        "field_semantics": _field_semantics(meta),
    })
    if available:
        for src, dst in OBS_MAP.items():
            if src in ds:
                out["observations"][dst] = ds[src]
        for src, dst in CMD_MAP.items():
            if src in ds:
                out["commands"][dst] = ds[src]
        if "next.done" in ds:
            out["action_eligibility"]["next_done"] = ds["next.done"]
    source_ref = {"kind": "lerobot_parquet", "path": parquet_path, "sha256": parquet_sha256,
                  "episode_id": str(episode_id)}
    if parquet_uri:
        source_ref["uri"] = parquet_uri
    if meta:
        source_ref["dataset_from_index"] = meta.get("dataset_from_index")
        source_ref["dataset_to_index"] = meta.get("dataset_to_index")
    out["locators"]["source_refs"] = [source_ref]
    ec.validate_normalized_evidence(out)
    return out


def load_aloha_episode(parquet_path, *, episode_id: int, episode_meta: Optional[Dict[str, Any]] = None,
                       parquet_sha256: str = "", parquet_uri: str = "",
                       source_rel_path: str = DATA_REL_PATH) -> Dict[str, Any]:
    """Load one episode from the local LeRobot data parquet (read-only).

    ``parquet_path`` is the local filesystem path used for reading;
    ``source_rel_path`` is the dataset-relative provenance recorded in evidence.
    """
    import numpy as np
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    g = df[df["episode_index"] == int(episode_id)]
    if g.empty:
        return normalize_aloha_evidence(
            {"available": False, "error": f"episode {episode_id} not present in {parquet_path}",
             "n_steps": 0},
            episode_id=episode_id, parquet_path=source_rel_path, parquet_sha256=parquet_sha256,
            parquet_uri=parquet_uri, episode_meta=episode_meta)
    order = np.argsort(g["frame_index"].to_numpy(), kind="stable")
    g = g.iloc[order]
    datasets = {}
    for col in ("observation.state", "observation.effort", "action", "timestamp",
                "frame_index", "index", "task_index", "next.done"):
        if col in g.columns:
            datasets[col] = g[col].to_numpy()
    for col in ("observation.state", "observation.effort", "action"):
        datasets[col] = np.stack(datasets[col]).astype(np.float32)
    meta = dict(episode_meta or {})
    meta.setdefault("episode_index", int(episode_id))
    meta.setdefault("frame_index_range", [int(g["frame_index"].min()), int(g["frame_index"].max())])
    if "task_index" in g.columns:
        meta.setdefault("task_index", int(g["task_index"].iloc[0]))
    n = len(g)
    return normalize_aloha_evidence(
        {"available": True, "n_steps": n, "datasets": datasets},
        episode_id=episode_id, parquet_path=source_rel_path, parquet_sha256=parquet_sha256,
        parquet_uri=parquet_uri, episode_meta=meta)


def camera_timestamp_not_assessed(report) -> Any:
    """Build the explicit NOT_ASSESSED camera-timestamp CheckResult.

    The generic engine emits no camera finding when ``camera_clock_domains`` is
    empty. This adapter-side result records that absence honestly: no
    episode-mapped camera timestamps exist locally and no camera-to-robot
    synchronization mapping is verified. It is never PASS or FAIL and invents
    no clock domain.
    """
    import quality_schema as qs

    ref = None
    for c in report.checks:
        if c.evidence_refs:
            ref = c.evidence_refs[0]
            break
    return qs.CheckResult(
        check_id="ROBOT_CAMERA_TIMESTAMP_INTEGRITY", check_version=ALOHA_ADAPTER_VERSION,
        domain="ROBOT", scope="EPISODE", status="NOT_ASSESSED", reason_code="NOT_ASSESSED",
        explanation=("No episode-mapped camera timestamp evidence is locally available and no "
                     "camera-to-robot synchronization mapping is verified; camera timestamp "
                     "integrity is not assessed."),
        threshold_source="NOT_APPLICABLE",
        observed_value={"camera_streams": list(CAMERA_STREAMS),
                        "episode_mapped_camera_timestamp_domains": 0,
                        "sync_mapping": "NONE_VERIFIED"},
        evidence_refs=(ref,) if ref else (),
        limitations=("Camera video timestamps were not decoded; only dataset-level stream metadata exists",
                     "No verified camera-to-robot synchronization mapping; alignment remains NOT_ASSESSED",
                     "Camera modalities are not quality-assessed"),
        not_assessed_reason="NO_EPISODE_MAPPED_CAMERA_TIMESTAMPS",
        clock_domain=None,
        subject={"episode_id": report.record.episode_id})


def with_camera_timestamp_finding(report):
    """Return the report with an explicit NOT_ASSESSED camera-timestamp finding.

    Idempotent: if the engine already emitted a camera finding it is preserved.
    """
    import dataclasses

    if any(c.check_id == "ROBOT_CAMERA_TIMESTAMP_INTEGRITY" for c in report.checks):
        return report
    return dataclasses.replace(
        report, checks=tuple(report.checks) + (camera_timestamp_not_assessed(report),))
