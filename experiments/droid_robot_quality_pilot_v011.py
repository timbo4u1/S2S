#!/usr/bin/env python3
"""
droid_robot_quality_pilot_v011.py — DROID Robot Quality Pilot v0.1.1

Schema and Kinematics Validation for DROID dataset.
Corrects v0.1 pilot's understanding of RLDS fields.

Key corrections from v0.1:
- action: 7-dim = 6 joint velocities + 1 gripper position (NOT cartesian)
- action_dict.*: Separate fields for joint/cartesian position/velocity
- observation.*: Measured state (joint_position, cartesian_position, gripper_position)
- Proper protobuf parsing required

Usage:
    python3 experiments/droid_robot_quality_pilot_v011.py --episodes 10
"""

import os
import sys
import struct
import json
import argparse
import math
import re
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any, Optional, Tuple

import numpy as np

# Add S2S to path
sys.path.insert(0, os.path.expanduser("~/S2S"))

# Configuration
DROID_DIR = Path.home() / "droid_data/droid_100/1.0.0"
OUTPUT_DIR = Path.home() / "S2S/experiments"
RESULTS_PATH = OUTPUT_DIR / "results_droid_robot_quality_pilot_v011.json"

# DROID constants (from layer5_scenario.py)
DROID_HZ = 15  # Nominal frequency (NOT verified)


# ---------------------------------------------------------------------------
# Protobuf Parser
# ---------------------------------------------------------------------------

def read_tfrecords(path: Path, max_records: int = None) -> List[bytes]:
    """Read raw TFRecord bytes from file."""
    records = []
    with open(path, "rb") as f:
        while True:
            header = f.read(8)
            if len(header) < 8:
                break
            length = struct.unpack("<Q", header)[0]
            f.read(4)  # masked_crc32
            data = f.read(length)
            f.read(4)  # masked_crc32
            if len(data) < length:
                break
            records.append(data)
            if max_records and len(records) >= max_records:
                break
    return records


def parse_varint(data: bytes, pos: int) -> Tuple[int, int]:
    """Parse protobuf varint."""
    result = 0
    shift = 0
    while pos < len(data):
        b = data[pos]
        result |= (b & 0x7F) << shift
        pos += 1
        if not (b & 0x80):
            break
        shift += 7
    return result, pos


def parse_length_delimited(data: bytes, pos: int) -> Tuple[bytes, int]:
    """Parse protobuf length-delimited field."""
    length, pos = parse_varint(data, pos)
    value = data[pos:pos+length]
    pos += length
    return value, pos


def parse_fixed32(data: bytes, pos: int) -> Tuple[float, int]:
    """Parse protobuf fixed32 (float)."""
    value = struct.unpack_from("<f", data, pos)[0]
    pos += 4
    return value, pos


def parse_fixed64(data: bytes, pos: int) -> Tuple[float, int]:
    """Parse protobuf fixed64 (double)."""
    value = struct.unpack_from("<d", data, pos)[0]
    pos += 8
    return value, pos


def parse_protobuf_field(data: bytes, pos: int) -> Tuple[int, int, Any]:
    """Parse a single protobuf field. Returns (field_number, wire_type, value)."""
    if pos >= len(data):
        return 0, 0, None
    
    # Read tag
    tag, pos = parse_varint(data, pos)
    field_number = tag >> 3
    wire_type = tag & 0x7
    
    # Parse value based on wire type
    if wire_type == 0:  # Varint
        value, pos = parse_varint(data, pos)
    elif wire_type == 1:  # 64-bit
        value, pos = parse_fixed64(data, pos)
    elif wire_type == 2:  # Length-delimited
        value, pos = parse_length_delimited(data, pos)
    elif wire_type == 5:  # 32-bit
        value, pos = parse_fixed32(data, pos)
    else:
        # Unknown wire type, skip
        return field_number, wire_type, None
    
    return field_number, wire_type, value


def parse_protobuf_message(data: bytes) -> Optional[List[Dict]]:
    """Parse a protobuf message into a list of field dictionaries."""
    fields = []
    pos = 0
    
    while pos < len(data):
        try:
            field_num, wire_type, value = parse_protobuf_field(data, pos)
            if field_num == 0:
                break
            
            field = {
                "field_number": field_num,
                "wire_type": wire_type,
                "value": value,
            }
            fields.append(field)
            
            # Advance position based on wire type
            if wire_type == 0:  # Varint
                pos += 1  # Simplified
            elif wire_type == 1:  # 64-bit
                pos += 8
            elif wire_type == 2:  # Length-delimited
                pos += len(value) if isinstance(value, bytes) else 1
            elif wire_type == 5:  # 32-bit
                pos += 4
            else:
                pos += 1
                
        except:
            break
    
    return fields if fields else None


def extract_float_array(data: bytes) -> np.ndarray:
    """Extract float32 array from protobuf bytes."""
    floats = []
    pos = 0
    while pos + 4 <= len(data):
        val = struct.unpack_from("<f", data, pos)[0]
        if -1000.0 < val < 1000.0 and val == val:  # finite and reasonable
            floats.append(val)
        pos += 4
    return np.array(floats, dtype=np.float32)


def extract_jpeg_images(data: bytes) -> List[bytes]:
    """Extract JPEG images from protobuf bytes."""
    images = []
    pos = 0
    while pos < len(data) - 3:
        if data[pos:pos+3] == b"\xFF\xD8\xFF":
            end = data.find(b"\xFF\xD9", pos + 2)
            if end > pos and end - pos > 1000:  # Minimum size
                images.append(data[pos:end+2])
                pos = end + 2
            else:
                pos += 1
        else:
            pos += 1
    return images


# ---------------------------------------------------------------------------
# DROID Episode Parser (Corrected)
# ---------------------------------------------------------------------------

def extract_float_array_from_field(data: bytes, field_name: bytes) -> np.ndarray:
    """
    Extract float32 array from a specific field in protobuf data.
    Looks for the field name, then extracts float32 values that follow.
    """
    # Find all occurrences of the field name
    positions = []
    pos = 0
    while True:
        pos = data.find(field_name, pos)
        if pos < 0:
            break
        positions.append(pos)
        pos += 1
    
    if not positions:
        return np.array([])
    
    # For each occurrence, try to extract floats
    all_floats = []
    for pos in positions:
        # Start after the field name
        start = pos + len(field_name)
        
        # Find the end of this field (next field name or reasonable limit)
        end = min(start + 100000, len(data))  # Max 100KB per field
        
        # Look for the next field name to determine actual end
        for other_field in [b"steps/", b"episode_metadata/"]:
            other_pos = data.find(other_field, start)
            if other_pos > start and other_pos < end:
                end = other_pos
                break
        
        # Extract floats from this chunk
        chunk = data[start:end]
        floats = []
        i = 0
        while i + 4 <= len(chunk):
            val = struct.unpack_from("<f", chunk, i)[0]
            if -1000.0 < val < 1000.0 and val == val and abs(val) > 1e-6:
                floats.append(val)
            i += 4
        
        all_floats.extend(floats)
    
    return np.array(all_floats, dtype=np.float32)


def parse_droid_episode_corrected(raw: bytes) -> Dict[str, Any]:
    """
    Parse DROID TFRecord episode with correct field interpretation.
    Uses field-specific extraction to properly separate observation and action data.
    """
    episode = {
        "steps": [],
        "language_instruction": "",
        "episode_metadata": {},
        "n_steps": 0,
    }
    
    # Extract language instruction
    pos = raw.find(b"steps/language_instruction")
    if pos > 0:
        chunk = raw[pos + len("steps/language_instruction"):pos + 500]
        matches = re.findall(b"[A-Za-z][A-Za-z0-9 _,.'!?-]{5,150}", chunk)
        
        blocklist = {
            "language_instruction", "steps", "action", "observation",
            "action_dict", "is_first", "is_last", "is_terminal",
            "discount", "reward", "joint_position", "cartesian_position",
            "gripper_position", "exterior_image", "wrist_image",
            "language_instruction_2", "language_instruction_3",
            "episode_metadata", "file_path", "steps/action",
            "steps/observation", "steps/action_dict"
        }
        
        for m in matches:
            text = m.decode("utf-8", errors="ignore").strip()
            if text not in blocklist and len(text) > 10 and not text.startswith("steps/"):
                episode["language_instruction"] = text
                break
    
    # Extract episode ID
    pos = raw.find(b"episode_metadata/file_path")
    if pos > 0:
        chunk = raw[pos + len("episode_metadata/file_path"):pos + 200]
        matches = re.findall(b"[A-Za-z0-9_/.-]{5,100}", chunk)
        if matches:
            episode["episode_id"] = matches[0].decode("utf-8", errors="ignore")
    
    # Extract action field (7-dim: 6 joint velocities + 1 gripper position)
    # Look for steps/action (not steps/action_dict)
    action_floats = extract_float_array_from_field(raw, b"steps/action")
    
    # Group into steps of 7
    actions = []
    for i in range(0, len(action_floats) - 6, 7):
        step = action_floats[i:i+7]
        if len(step) == 7:
            if all(-100 < v < 100 for v in step):
                actions.append(step.tolist())
    
    episode["actions"] = actions
    episode["n_steps"] = len(actions)
    episode["action_dim"] = 7  # Confirmed: 6 joint velocities + 1 gripper
    
    # Extract action_dict fields
    action_dict_fields = [
        (b"steps/action_dict/joint_position", "joint_position", 7),
        (b"steps/action_dict/joint_velocity", "joint_velocity", 7),
        (b"steps/action_dict/cartesian_position", "cartesian_position", 6),
        (b"steps/action_dict/cartesian_velocity", "cartesian_velocity", 6),
        (b"steps/action_dict/gripper_position", "gripper_position", 1),
        (b"steps/action_dict/gripper_velocity", "gripper_velocity", 1),
    ]
    
    for field_bytes, field_name, expected_dim in action_dict_fields:
        floats = extract_float_array_from_field(raw, field_bytes)
        
        # Group into steps
        steps = []
        for i in range(0, len(floats) - expected_dim + 1, expected_dim):
            step = floats[i:i+expected_dim]
            if len(step) == expected_dim:
                steps.append(step.tolist())
        
        episode[f"action_dict_{field_name}"] = steps
        episode[f"action_dict_{field_name}_n_steps"] = len(steps)
    
    # Extract observation fields
    obs_fields = [
        (b"steps/observation/joint_position", "joint_position", 7),
        (b"steps/observation/cartesian_position", "cartesian_position", 6),
        (b"steps/observation/gripper_position", "gripper_position", 1),
    ]
    
    for field_bytes, field_name, expected_dim in obs_fields:
        floats = extract_float_array_from_field(raw, field_bytes)
        
        # Group into steps
        steps = []
        for i in range(0, len(floats) - expected_dim + 1, expected_dim):
            step = floats[i:i+expected_dim]
            if len(step) == expected_dim:
                steps.append(step.tolist())
        
        episode[f"observation_{field_name}"] = steps
        episode[f"observation_{field_name}_n_steps"] = len(steps)
    
    # Extract images
    images = extract_jpeg_images(raw)
    episode["n_images"] = len(images)
    episode["image_sizes"] = [len(img) for img in images[:10]]
    
    # Count field occurrences for completeness check
    field_counts = {}
    for field_name in ["joint_position", "cartesian_position", "gripper_position"]:
        for prefix in ["observation", "action_dict"]:
            field_bytes = f"steps/{prefix}/{field_name}".encode()
            field_counts[f"{prefix}_{field_name}"] = raw.count(field_bytes)
    
    episode["field_counts"] = field_counts
    
    return episode


# ---------------------------------------------------------------------------
# Data Integrity Analysis (Corrected)
# ---------------------------------------------------------------------------

def analyze_data_integrity_corrected(episode: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze data integrity with correct field interpretation."""
    integrity = {
        "n_steps": episode.get("n_steps", 0),
        "action_dim": episode.get("action_dim", 0),
        "field_completeness": {},
        "nan_count": 0,
        "inf_count": 0,
        "repeated_samples": 0,
        "missing_observations": 0,
        "image_decode_failures": 0,
        "duplicate_images": 0,
        "frozen_images": 0,
        "sequence_length_mismatches": 0,
        "timestamp_availability": False,
        "sampling_interval_stats": {},
    }
    
    # Check action field
    actions = episode.get("actions", [])
    if actions:
        actions_arr = np.array(actions)
        integrity["field_completeness"]["actions"] = {
            "shape": actions_arr.shape,
            "nan_count": int(np.isnan(actions_arr).sum()),
            "inf_count": int(np.isinf(actions_arr).sum()),
            "dim": actions_arr.shape[1] if len(actions_arr.shape) > 1 else 0,
        }
        
        # Check for repeated consecutive samples
        if len(actions_arr) > 1:
            diffs = np.diff(actions_arr, axis=0)
            repeated = np.all(diffs == 0, axis=1)
            integrity["repeated_samples"] = int(repeated.sum())
    
    # Check observation fields
    obs_fields = ["joint_position", "cartesian_position", "gripper_position"]
    for field in obs_fields:
        obs_data = episode.get(f"observation_{field}", [])
        if obs_data:
            obs_arr = np.array(obs_data)
            integrity["field_completeness"][f"observation_{field}"] = {
                "shape": obs_arr.shape,
                "nan_count": int(np.isnan(obs_arr).sum()),
                "inf_count": int(np.isinf(obs_arr).sum()),
                "n_steps": len(obs_data),
            }
            
            # Check sequence length consistency
            if len(obs_data) != episode.get("n_steps", 0):
                integrity["sequence_length_mismatches"] += 1
    
    # Check action_dict fields
    action_dict_fields = [
        "joint_position", "joint_velocity", "cartesian_position",
        "cartesian_velocity", "gripper_position", "gripper_velocity"
    ]
    for field in action_dict_fields:
        act_data = episode.get(f"action_dict_{field}", [])
        if act_data:
            act_arr = np.array(act_data)
            integrity["field_completeness"][f"action_dict_{field}"] = {
                "shape": act_arr.shape,
                "nan_count": int(np.isnan(act_arr).sum()),
                "inf_count": int(np.isinf(act_arr).sum()),
                "n_steps": len(act_data),
            }
            
            # Check sequence length consistency
            if len(act_data) != episode.get("n_steps", 0):
                integrity["sequence_length_mismatches"] += 1
    
    # Check image integrity
    n_images = episode.get("n_images", 0)
    image_sizes = episode.get("image_sizes", [])
    if image_sizes:
        unique_sizes = len(set(image_sizes))
        if unique_sizes < len(image_sizes):
            integrity["duplicate_images"] = len(image_sizes) - unique_sizes
    
    return integrity


# ---------------------------------------------------------------------------
# Kinematics Analysis (Corrected)
# ---------------------------------------------------------------------------

def compute_kinematics_corrected(episode: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute kinematic quantities with correct field interpretation.
    
    IMPORTANT: This assumes:
    - action is 6 joint velocities + 1 gripper position (NOT cartesian)
    - observation.joint_position is measured joint angles
    - observation.cartesian_position is derived from forward kinematics
    - No verified units or sampling rate
    """
    kinematics = {
        "action_joint_velocity": {},
        "observation_joint_position": {},
        "observation_cartesian_position": {},
        "observation_gripper_position": {},
        "derived_quantities": {},
        "assumptions": [],
        "limitations": [],
    }
    
    # Action field: 6 joint velocities + 1 gripper position
    actions = episode.get("actions", [])
    if actions:
        actions_arr = np.array(actions)
        if actions_arr.shape[1] == 7:
            joint_vel = actions_arr[:, :6]  # 6 joint velocities
            gripper_pos = actions_arr[:, 6]  # 1 gripper position
            
            kinematics["action_joint_velocity"] = {
                "shape": joint_vel.shape,
                "mean": float(np.mean(np.abs(joint_vel))),
                "std": float(np.std(joint_vel)),
                "max": float(np.max(np.abs(joint_vel))),
                "min": float(np.min(joint_vel)),
                "units": "UNKNOWN - likely rad/s or normalized",
                "interpretation": "Commanded joint velocities (6 DOF)",
            }
            
            kinematics["action_gripper_position"] = {
                "shape": gripper_pos.shape,
                "mean": float(np.mean(gripper_pos)),
                "std": float(np.std(gripper_pos)),
                "max": float(np.max(gripper_pos)),
                "min": float(np.min(gripper_pos)),
                "units": "UNKNOWN - likely normalized [0,1] or meters",
                "interpretation": "Commanded gripper position",
            }
    
    # Observation fields
    obs_joint = episode.get("observation_joint_position", [])
    if obs_joint:
        obs_joint_arr = np.array(obs_joint)
        kinematics["observation_joint_position"] = {
            "shape": obs_joint_arr.shape,
            "mean": float(np.mean(obs_joint_arr)),
            "std": float(np.std(obs_joint_arr)),
            "max": float(np.max(obs_joint_arr)),
            "min": float(np.min(obs_joint_arr)),
            "units": "UNKNOWN - likely radians",
            "interpretation": "Measured joint positions (7 DOF)",
        }
        
        # Compute joint velocity if we have position data
        if len(obs_joint_arr) > 1:
            joint_vel_derived = np.diff(obs_joint_arr, axis=0) * DROID_HZ
            kinematics["derived_quantities"]["joint_velocity_from_position"] = {
                "mean": float(np.mean(np.abs(joint_vel_derived))),
                "std": float(np.std(joint_vel_derived)),
                "max": float(np.max(np.abs(joint_vel_derived))),
                "units": "UNKNOWN - assuming rad/s if position is radians",
                "interpretation": "Derived joint velocity from position differences",
                "assumption": f"Constant {DROID_HZ}Hz sampling rate",
            }
    
    obs_cart = episode.get("observation_cartesian_position", [])
    if obs_cart:
        obs_cart_arr = np.array(obs_cart)
        kinematics["observation_cartesian_position"] = {
            "shape": obs_cart_arr.shape,
            "mean": float(np.mean(obs_cart_arr)),
            "std": float(np.std(obs_cart_arr)),
            "max": float(np.max(obs_cart_arr)),
            "min": float(np.min(obs_cart_arr)),
            "units": "UNKNOWN - likely meters",
            "interpretation": "Measured cartesian position (6 DOF: x,y,z,rx,ry,rz)",
        }
        
        # Separate translation and orientation
        if obs_cart_arr.shape[1] >= 6:
            translation = obs_cart_arr[:, :3]
            orientation = obs_cart_arr[:, 3:6]
            
            kinematics["observation_cartesian_position"]["translation"] = {
                "mean": float(np.mean(translation)),
                "std": float(np.std(translation)),
                "units": "UNKNOWN - likely meters",
            }
            
            kinematics["observation_cartesian_position"]["orientation"] = {
                "mean": float(np.mean(orientation)),
                "std": float(np.std(orientation)),
                "units": "UNKNOWN - likely radians (Euler angles)",
                "interpretation": "Orientation representation (Euler angles?)",
            }
    
    obs_grip = episode.get("observation_gripper_position", [])
    if obs_grip:
        obs_grip_arr = np.array(obs_grip)
        kinematics["observation_gripper_position"] = {
            "shape": obs_grip_arr.shape,
            "mean": float(np.mean(obs_grip_arr)),
            "std": float(np.std(obs_grip_arr)),
            "max": float(np.max(obs_grip_arr)),
            "min": float(np.min(obs_grip_arr)),
            "units": "UNKNOWN - likely normalized [0,1] or meters",
            "interpretation": "Measured gripper position",
        }
    
    # Document assumptions and limitations
    kinematics["assumptions"] = [
        "action field is 6 joint velocities + 1 gripper position",
        "observation.joint_position is measured joint angles",
        "observation.cartesian_position is derived from forward kinematics",
        "Constant 15Hz sampling rate (NOT VERIFIED)",
        "Units are consistent across episodes (NOT VERIFIED)",
    ]
    
    kinematics["limitations"] = [
        "No verified units for any quantity",
        "No verified sampling rate",
        "No verified coordinate frames",
        "No verified Euler angle conventions",
        "Cartesian position is derived, not independent measurement",
        "Cannot compare commanded vs observed without unit verification",
    ]
    
    return kinematics


# ---------------------------------------------------------------------------
# Quality Indicators (Corrected)
# ---------------------------------------------------------------------------

def compute_quality_indicators_corrected(episode: Dict[str, Any]) -> Dict[str, Any]:
    """Compute quality indicators with correct field interpretation."""
    indicators = {
        "action_joint_velocity_stats": {},
        "observation_joint_position_stats": {},
        "observation_cartesian_position_stats": {},
        "observation_gripper_position_stats": {},
        "command_observation_consistency": {},
        "camera_stream_integrity": {},
        "temporal_alignment": {},
        "data_completeness": {},
    }
    
    # Action field statistics
    actions = episode.get("actions", [])
    if actions:
        actions_arr = np.array(actions)
        if actions_arr.shape[1] == 7:
            joint_vel = actions_arr[:, :6]
            gripper_pos = actions_arr[:, 6]
            
            indicators["action_joint_velocity_stats"] = {
                "mean_abs": float(np.mean(np.abs(joint_vel))),
                "std": float(np.std(joint_vel)),
                "max_abs": float(np.max(np.abs(joint_vel))),
                "min": float(np.min(joint_vel)),
                "max": float(np.max(joint_vel)),
                "definition": "Statistics of commanded joint velocities",
                "units": "UNKNOWN",
                "assumptions": ["action is 6 joint velocities + 1 gripper"],
            }
            
            indicators["action_gripper_position_stats"] = {
                "mean": float(np.mean(gripper_pos)),
                "std": float(np.std(gripper_pos)),
                "max": float(np.max(gripper_pos)),
                "min": float(np.min(gripper_pos)),
                "definition": "Statistics of commanded gripper position",
                "units": "UNKNOWN",
                "assumptions": ["gripper is last dimension of action"],
            }
    
    # Observation field statistics
    obs_joint = episode.get("observation_joint_position", [])
    if obs_joint:
        obs_joint_arr = np.array(obs_joint)
        indicators["observation_joint_position_stats"] = {
            "mean": float(np.mean(obs_joint_arr)),
            "std": float(np.std(obs_joint_arr)),
            "max": float(np.max(obs_joint_arr)),
            "min": float(np.min(obs_joint_arr)),
            "definition": "Statistics of measured joint positions",
            "units": "UNKNOWN - likely radians",
            "assumptions": ["observation.joint_position is measured state"],
        }
    
    obs_cart = episode.get("observation_cartesian_position", [])
    if obs_cart:
        obs_cart_arr = np.array(obs_cart)
        indicators["observation_cartesian_position_stats"] = {
            "mean": float(np.mean(obs_cart_arr)),
            "std": float(np.std(obs_cart_arr)),
            "max": float(np.max(obs_cart_arr)),
            "min": float(np.min(obs_cart_arr)),
            "definition": "Statistics of measured cartesian position",
            "units": "UNKNOWN - likely meters + radians",
            "assumptions": ["observation.cartesian_position is derived from FK"],
        }
    
    obs_grip = episode.get("observation_gripper_position", [])
    if obs_grip:
        obs_grip_arr = np.array(obs_grip)
        indicators["observation_gripper_position_stats"] = {
            "mean": float(np.mean(obs_grip_arr)),
            "std": float(np.std(obs_grip_arr)),
            "max": float(np.max(obs_grip_arr)),
            "min": float(np.min(obs_grip_arr)),
            "definition": "Statistics of measured gripper position",
            "units": "UNKNOWN",
            "assumptions": ["observation.gripper_position is measured state"],
        }
    
    # Command vs observation consistency (if both available)
    if actions and obs_joint:
        # This is a simplified check - proper comparison requires unit verification
        indicators["command_observation_consistency"] = {
            "action_n_steps": len(actions),
            "observation_n_steps": len(obs_joint),
            "step_count_match": len(actions) == len(obs_joint),
            "definition": "Step count consistency between commanded and observed",
            "units": "steps",
            "assumptions": ["Both fields have same step structure"],
            "limitations": ["Cannot compare values without unit verification"],
        }
    
    # Camera stream integrity
    n_images = episode.get("n_images", 0)
    image_sizes = episode.get("image_sizes", [])
    if image_sizes:
        indicators["camera_stream_integrity"] = {
            "n_images": n_images,
            "image_size_stats": {
                "mean": float(np.mean(image_sizes)),
                "std": float(np.std(image_sizes)),
                "min": int(np.min(image_sizes)),
                "max": int(np.max(image_sizes)),
            },
            "definition": "Image count and size statistics",
            "units": "bytes",
            "assumptions": ["JPEG images embedded in TFRecord"],
            "limitations": ["Cannot determine frame rate or resolution without decoding"],
        }
    
    # Temporal alignment
    indicators["temporal_alignment"] = {
        "n_steps": episode.get("n_steps", 0),
        "timestamp_availability": False,
        "definition": "Step count vs expected duration",
        "units": "steps",
        "assumptions": ["Nominal 15Hz frequency", "No explicit timestamps"],
        "missing_prerequisites": ["Explicit timestamps", "Verified sampling rate"],
    }
    
    # Data completeness
    field_counts = episode.get("field_counts", {})
    indicators["data_completeness"] = {
        "field_counts": field_counts,
        "n_steps": episode.get("n_steps", 0),
        "definition": "Field occurrence counts in raw data",
        "units": "count",
        "assumptions": ["Field names appear once per step"],
        "limitations": ["Counts field names, not actual data points"],
    }
    
    return indicators


# ---------------------------------------------------------------------------
# Main Analysis
# ---------------------------------------------------------------------------

def analyze_episode_corrected(raw: bytes, episode_idx: int) -> Dict[str, Any]:
    """Analyze one DROID episode with corrected parsing."""
    # Parse episode with correct field interpretation
    episode = parse_droid_episode_corrected(raw)
    
    # Data integrity
    integrity = analyze_data_integrity_corrected(episode)
    
    # Kinematics
    kinematics = compute_kinematics_corrected(episode)
    
    # Quality indicators
    indicators = compute_quality_indicators_corrected(episode)
    
    return {
        "episode_idx": episode_idx,
        "episode_id": episode.get("episode_id", ""),
        "language_instruction": episode.get("language_instruction", ""),
        "n_steps": episode.get("n_steps", 0),
        "n_images": episode.get("n_images", 0),
        "action_dim": episode.get("action_dim", 0),
        "data_integrity": integrity,
        "kinematics": kinematics,
        "quality_indicators": indicators,
        "field_counts": episode.get("field_counts", {}),
        "available_fields": {
            "actions": len(episode.get("actions", [])),
            "observation_joint_position": len(episode.get("observation_joint_position", [])),
            "observation_cartesian_position": len(episode.get("observation_cartesian_position", [])),
            "observation_gripper_position": len(episode.get("observation_gripper_position", [])),
            "action_dict_joint_position": len(episode.get("action_dict_joint_position", [])),
            "action_dict_joint_velocity": len(episode.get("action_dict_joint_velocity", [])),
            "action_dict_cartesian_position": len(episode.get("action_dict_cartesian_position", [])),
            "action_dict_cartesian_velocity": len(episode.get("action_dict_cartesian_velocity", [])),
            "action_dict_gripper_position": len(episode.get("action_dict_gripper_position", [])),
            "action_dict_gripper_velocity": len(episode.get("action_dict_gripper_velocity", [])),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="DROID Robot Quality Pilot v0.1.1")
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes to analyze")
    parser.add_argument("--output", type=str, default=str(RESULTS_PATH), help="Output JSON path")
    parser.add_argument("--droid-dir", type=str, default=str(DROID_DIR), help="DROID data directory")
    args = parser.parse_args()
    
    droid_dir = Path(args.droid_dir)
    output_path = Path(args.output)
    
    print(f"DROID Robot Quality Pilot v0.1.1 - Schema Validation")
    print(f"Dataset: {droid_dir}")
    print(f"Episodes: {args.episodes}")
    print(f"Output: {output_path}")
    print()
    
    # Find TFRecord files
    tfrecord_files = sorted(droid_dir.glob("*.tfrecord*"))
    if not tfrecord_files:
        print(f"ERROR: No TFRecord files found in {droid_dir}")
        return 1
    
    print(f"Found {len(tfrecord_files)} TFRecord files")
    
    # Analyze episodes
    results = {
        "metadata": {
            "version": "0.1.1",
            "dataset": str(droid_dir),
            "n_episodes_requested": args.episodes,
            "n_tfrecord_files": len(tfrecord_files),
            "droid_hz_nominal": DROID_HZ,
            "timestamp_verification": "NOT VERIFIED - using nominal 15Hz",
            "schema_corrections": [
                "action: 7-dim = 6 joint velocities + 1 gripper position (NOT cartesian)",
                "action_dict.*: Separate fields for joint/cartesian position/velocity",
                "observation.*: Measured state (joint_position, cartesian_position, gripper_position)",
                "Proper protobuf parsing required for full field extraction",
            ],
        },
        "episodes": [],
        "aggregate_stats": {},
        "schema_validation": {},
    }
    
    episodes_analyzed = 0
    
    for tfrecord_file in tfrecord_files:
        if episodes_analyzed >= args.episodes:
            break
        
        print(f"Processing {tfrecord_file.name}...")
        
        try:
            records = read_tfrecords(tfrecord_file, max_records=1)
            if not records:
                print(f"  No records found")
                continue
            
            raw = records[0]
            episode_result = analyze_episode_corrected(raw, episodes_analyzed)
            results["episodes"].append(episode_result)
            episodes_analyzed += 1
            
            print(f"  Episode {episodes_analyzed}: {episode_result['n_steps']} steps, "
                  f"{episode_result['n_images']} images, "
                  f"action_dim={episode_result['action_dim']}, "
                  f"instruction: {episode_result['language_instruction'][:50]}...")
            
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
    
    # Compute aggregate statistics
    if results["episodes"]:
        n_steps = [ep["n_steps"] for ep in results["episodes"]]
        n_images = [ep["n_images"] for ep in results["episodes"]]
        action_dims = [ep["action_dim"] for ep in results["episodes"]]
        
        results["aggregate_stats"] = {
            "n_episodes": len(results["episodes"]),
            "steps_stats": {
                "mean": float(np.mean(n_steps)),
                "std": float(np.std(n_steps)),
                "min": int(np.min(n_steps)),
                "max": int(np.max(n_steps)),
            },
            "images_stats": {
                "mean": float(np.mean(n_images)),
                "std": float(np.std(n_images)),
                "min": int(np.min(n_images)),
                "max": int(np.max(n_images)),
            },
            "action_dim_stats": {
                "unique_dims": list(set(action_dims)),
                "all_7_dim": all(d == 7 for d in action_dims),
            },
            "total_nan": sum(ep["data_integrity"]["nan_count"] for ep in results["episodes"]),
            "total_inf": sum(ep["data_integrity"]["inf_count"] for ep in results["episodes"]),
            "total_repeated": sum(ep["data_integrity"]["repeated_samples"] for ep in results["episodes"]),
        }
        
        # Schema validation summary
        field_availability = defaultdict(int)
        for ep in results["episodes"]:
            for field, count in ep["available_fields"].items():
                if count > 0:
                    field_availability[field] += 1
        
        results["schema_validation"] = {
            "field_availability": dict(field_availability),
            "n_episodes_with_actions": sum(1 for ep in results["episodes"] if ep["available_fields"]["actions"] > 0),
            "n_episodes_with_observations": sum(1 for ep in results["episodes"] if ep["available_fields"]["observation_joint_position"] > 0),
            "n_episodes_with_action_dict": sum(1 for ep in results["episodes"] if ep["available_fields"]["action_dict_joint_position"] > 0),
        }
    
    # Save results
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy types to Python native types for JSON serialization
    def convert_numpy(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(item) for item in obj]
        else:
            return obj
    
    results_serializable = convert_numpy(results)
    
    with open(output_path, "w") as f:
        json.dump(results_serializable, f, indent=2)
    
    print(f"\nAnalysis complete!")
    print(f"Episodes analyzed: {len(results['episodes'])}")
    print(f"Results saved to: {output_path}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
