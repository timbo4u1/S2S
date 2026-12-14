#!/usr/bin/env python3
"""
droid_robot_quality_pilot_v01.py — DROID Robot Demonstration Quality Pilot v0.1

Exploratory data-quality analysis for DROID 100-episode dataset.
Establishes whether S2S can measure robot demonstration quality.

Key principles:
- Keep observed state and commanded actions separate
- Do not treat commanded data as measured data
- Preserve original fields and units
- Do not infer missing units or sampling intervals
- Produce separate quality dimensions (no GOLD/SILVER/BRONZE yet)

Usage:
    python3 experiments/droid_robot_quality_pilot_v01.py --episodes 15
    python3 experiments/droid_robot_quality_pilot_v01.py --episodes 15 --output results.json
"""

import os
import sys
import struct
import json
import argparse
import math
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any, Optional, Tuple

import numpy as np

# Add S2S to path
sys.path.insert(0, os.path.expanduser("~/S2S"))

# Configuration
DROID_DIR = Path.home() / "droid_data/droid_100/1.0.0"
OUTPUT_DIR = Path.home() / "S2S/experiments"
RESULTS_PATH = OUTPUT_DIR / "results_droid_robot_quality_pilot_v01.json"

# DROID constants (from layer5_scenario.py)
DROID_HZ = 15  # Nominal frequency (NOT verified)


# ---------------------------------------------------------------------------
# TFRecord Parser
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


def parse_droid_episode(raw: bytes) -> Dict[str, Any]:
    """
    Parse one DROID TFRecord episode.
    Returns dict with all observation and action fields.
    """
    episode = {
        "steps": [],
        "language_instruction": "",
        "episode_metadata": {},
    }
    
    # Parse top-level fields
    pos = 0
    while pos < len(raw):
        field_num, wire_type, value = parse_protobuf_field(raw, pos)
        if field_num == 0:
            break
        
        # Handle different field types
        if isinstance(value, bytes):
            # Could be nested message or string
            try:
                # Try to parse as nested message
                nested = parse_protobuf_message(value)
                if nested:
                    # This is a nested message
                    if field_num == 1:  # steps
                        episode["steps"].extend(nested)
                    elif field_num == 2:  # episode_metadata
                        episode["episode_metadata"] = nested
                else:
                    # Try as string
                    try:
                        text = value.decode("utf-8")
                        if field_num == 3:  # language_instruction
                            episode["language_instruction"] = text
                    except:
                        pass
            except:
                # Not a valid nested message, skip
                pass
        
        pos += 1  # Move to next field (simplified - real protobuf needs proper advancement)
    
    return episode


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


def parse_droid_episode_simple(raw: bytes) -> Dict[str, Any]:
    """
    Simplified DROID episode parser using string matching.
    This is more robust than full protobuf parsing for our purposes.
    """
    episode = {
        "steps": [],
        "language_instruction": "",
        "episode_id": "",
        "n_steps": 0,
    }
    
    # Extract language instruction
    pos = raw.find(b"steps/language_instruction")
    if pos > 0:
        chunk = raw[pos + len("steps/language_instruction"):pos + 500]
        # Find readable text
        import re
        matches = re.findall(b"[A-Za-z][A-Za-z0-9 _,.'!?-]{5,150}", chunk)
        
        # Filter out field names and technical terms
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
            # Skip if it's a field name or too short
            if text not in blocklist and len(text) > 10 and not text.startswith("steps/"):
                episode["language_instruction"] = text
                break
    
    # Extract episode ID
    pos = raw.find(b"episode_metadata/file_path")
    if pos > 0:
        chunk = raw[pos + len("episode_metadata/file_path"):pos + 200]
        import re
        matches = re.findall(b"[A-Za-z0-9_/.-]{5,100}", chunk)
        if matches:
            episode["episode_id"] = matches[0].decode("utf-8", errors="ignore")
    
    # Extract action sequence (7-dim per step)
    # Look for steps/action field which contains the default RLDS action
    action_pos = raw.find(b"steps/action")
    if action_pos >= 0:
        # Find the end of this field by looking for the next field or end of record
        # For now, use a large chunk and extract floats
        chunk_start = action_pos + len("steps/action")
        chunk = raw[chunk_start:chunk_start + 200000]  # Larger chunk for more steps
        
        # Extract float32 values more carefully
        floats = []
        i = 0
        while i + 4 <= len(chunk) and len(floats) < 20000:
            val = struct.unpack_from("<f", chunk, i)[0]
            # More permissive range check
            if -1000.0 < val < 1000.0 and val == val and abs(val) > 1e-6:
                floats.append(float(val))
            i += 4
        
        # Group into steps of 7 (6 cartesian + 1 gripper)
        # But be more flexible - try different group sizes
        actions = []
        
        # Try 7-dim first (most common)
        for i in range(0, len(floats) - 6, 7):
            step = floats[i:i+7]
            if len(step) == 7:
                # Validate that values are reasonable
                if all(-100 < v < 100 for v in step):
                    actions.append(step)
        
        # If we got too few actions, try other group sizes
        if len(actions) < 10:
            for group_size in [6, 8, 9, 10]:
                actions = []
                for i in range(0, len(floats) - group_size + 1, group_size):
                    step = floats[i:i+group_size]
                    if len(step) == group_size:
                        if all(-100 < v < 100 for v in step):
                            actions.append(step)
                if len(actions) > 10:
                    break
        
        episode["actions"] = actions
        episode["n_steps"] = len(actions)
        episode["action_dim"] = len(actions[0]) if actions else 0
    
    # Extract observation fields (simplified - count unique field occurrences)
    # Note: This counts field name occurrences, not actual data points
    obs_fields = [
        (b"steps/observation/joint_position", "joint_position"),
        (b"steps/observation/cartesian_position", "cartesian_position"),
        (b"steps/observation/gripper_position", "gripper_position"),
        (b"steps/observation/exterior_image_1_left", "exterior_image_1_left"),
        (b"steps/observation/exterior_image_2_left", "exterior_image_2_left"),
        (b"steps/observation/wrist_image_left", "wrist_image_left"),
    ]
    
    for field_bytes, field_name in obs_fields:
        # Count occurrences but divide by expected steps to get per-step count
        count = raw.count(field_bytes)
        episode[f"obs_{field_name}_count"] = count
        episode[f"obs_{field_name}_per_step"] = count / max(episode.get("n_steps", 1), 1)
    
    # Extract action_dict fields
    action_fields = [
        (b"steps/action_dict/joint_position", "joint_position"),
        (b"steps/action_dict/joint_velocity", "joint_velocity"),
        (b"steps/action_dict/cartesian_position", "cartesian_position"),
        (b"steps/action_dict/cartesian_velocity", "cartesian_velocity"),
        (b"steps/action_dict/gripper_position", "gripper_position"),
        (b"steps/action_dict/gripper_velocity", "gripper_velocity"),
    ]
    
    for field_bytes, field_name in action_fields:
        count = raw.count(field_bytes)
        episode[f"act_{field_name}_count"] = count
        episode[f"act_{field_name}_per_step"] = count / max(episode.get("n_steps", 1), 1)
    
    # Extract images
    images = extract_jpeg_images(raw)
    episode["n_images"] = len(images)
    episode["image_sizes"] = [len(img) for img in images[:10]]  # First 10 images
    
    return episode


# ---------------------------------------------------------------------------
# Data Integrity Analysis
# ---------------------------------------------------------------------------

def analyze_data_integrity(episode: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze data integrity for one episode."""
    integrity = {
        "n_steps": episode.get("n_steps", 0),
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
    
    # Check field completeness
    actions = episode.get("actions", [])
    if actions:
        actions_arr = np.array(actions)
        integrity["field_completeness"]["actions"] = {
            "shape": actions_arr.shape,
            "nan_count": np.isnan(actions_arr).sum(),
            "inf_count": np.isinf(actions_arr).sum(),
        }
        
        # Check for repeated consecutive samples
        if len(actions_arr) > 1:
            diffs = np.diff(actions_arr, axis=0)
            repeated = np.all(diffs == 0, axis=1)
            integrity["repeated_samples"] = int(repeated.sum())
    
    # Check observation field counts
    obs_counts = {k: v for k, v in episode.items() if k.startswith("obs_") and k.endswith("_count")}
    if obs_counts:
        expected_steps = episode.get("n_steps", 0)
        for field, count in obs_counts.items():
            if count != expected_steps:
                integrity["missing_observations"] += abs(expected_steps - count)
    
    # Check image integrity
    n_images = episode.get("n_images", 0)
    image_sizes = episode.get("image_sizes", [])
    if image_sizes:
        # Check for duplicate/frozen images (same size)
        unique_sizes = len(set(image_sizes))
        if unique_sizes < len(image_sizes):
            integrity["duplicate_images"] = len(image_sizes) - unique_sizes
    
    # Check for NaN/Inf in actions
    if actions:
        actions_arr = np.array(actions)
        integrity["nan_count"] = int(np.isnan(actions_arr).sum())
        integrity["inf_count"] = int(np.isinf(actions_arr).sum())
    
    return integrity


# ---------------------------------------------------------------------------
# Kinematics Analysis
# ---------------------------------------------------------------------------

def compute_kinematics(actions: List[List[float]], hz: float = DROID_HZ) -> Dict[str, Any]:
    """
    Compute kinematic quantities from action sequence.
    Note: This assumes actions are Cartesian deltas (needs verification).
    """
    if not actions or len(actions) < 3:
        return {}
    
    actions_arr = np.array(actions)
    
    # Separate cartesian (first 6) and gripper (last 1)
    cartesian = actions_arr[:, :6]  # x,y,z,rx,ry,rz
    gripper = actions_arr[:, 6]     # gripper
    
    kinematics = {
        "cartesian": {},
        "gripper": {},
        "orientation": {},
    }
    
    # Cartesian translation (first 3 dims)
    if cartesian.shape[1] >= 3:
        pos = cartesian[:, :3]
        if len(pos) > 1:
            vel = np.diff(pos, axis=0) * hz
            accel = np.diff(vel, axis=0) * hz if len(vel) > 1 else np.array([])
            jerk = np.diff(accel, axis=0) * hz if len(accel) > 1 else np.array([])
            
            kinematics["cartesian"]["velocity"] = {
                "mean": float(np.mean(np.linalg.norm(vel, axis=1))) if len(vel) > 0 else 0,
                "std": float(np.std(np.linalg.norm(vel, axis=1))) if len(vel) > 0 else 0,
                "max": float(np.max(np.linalg.norm(vel, axis=1))) if len(vel) > 0 else 0,
            }
            
            if len(accel) > 0:
                kinematics["cartesian"]["acceleration"] = {
                    "mean": float(np.mean(np.linalg.norm(accel, axis=1))),
                    "std": float(np.std(np.linalg.norm(accel, axis=1))),
                    "max": float(np.max(np.linalg.norm(accel, axis=1))),
                }
            
            if len(jerk) > 0:
                kinematics["cartesian"]["jerk"] = {
                    "mean": float(np.mean(np.linalg.norm(jerk, axis=1))),
                    "std": float(np.std(np.linalg.norm(jerk, axis=1))),
                    "max": float(np.max(np.linalg.norm(jerk, axis=1))),
                }
    
    # Orientation (last 3 dims of cartesian)
    if cartesian.shape[1] >= 6:
        rot = cartesian[:, 3:6]  # rx,ry,rz (Euler angles?)
        if len(rot) > 1:
            rot_vel = np.diff(rot, axis=0) * hz
            kinematics["orientation"]["angular_velocity"] = {
                "mean": float(np.mean(np.linalg.norm(rot_vel, axis=1))),
                "std": float(np.std(np.linalg.norm(rot_vel, axis=1))),
                "max": float(np.max(np.linalg.norm(rot_vel, axis=1))),
            }
    
    # Gripper
    if len(gripper) > 1:
        grip_vel = np.diff(gripper) * hz
        kinematics["gripper"]["velocity"] = {
            "mean": float(np.mean(np.abs(grip_vel))),
            "std": float(np.std(np.abs(grip_vel))),
            "max": float(np.max(np.abs(grip_vel))),
        }
    
    return kinematics


# ---------------------------------------------------------------------------
# Quality Indicators
# ---------------------------------------------------------------------------

def compute_quality_indicators(episode: Dict[str, Any]) -> Dict[str, Any]:
    """Compute preliminary quality indicators for one episode."""
    indicators = {
        "joint_discontinuities": {},
        "cartesian_discontinuities": {},
        "excessive_acceleration": {},
        "command_observation_inconsistency": {},
        "gripper_discontinuities": {},
        "camera_stream_integrity": {},
        "temporal_alignment": {},
    }
    
    actions = episode.get("actions", [])
    if not actions:
        return indicators
    
    actions_arr = np.array(actions)
    
    # 1. Joint-position discontinuities (if we had joint data)
    # For now, use cartesian as proxy
    if actions_arr.shape[1] >= 3:
        pos = actions_arr[:, :3]
        if len(pos) > 1:
            diffs = np.diff(pos, axis=0)
            diff_norms = np.linalg.norm(diffs, axis=1)
            indicators["cartesian_discontinuities"] = {
                "mean_diff": float(np.mean(diff_norms)),
                "max_diff": float(np.max(diff_norms)),
                "std_diff": float(np.std(diff_norms)),
                "definition": "Euclidean distance between consecutive cartesian positions",
                "units": "position units (unknown)",
                "assumptions": ["Actions represent cartesian deltas", "Constant sampling rate"],
            }
    
    # 2. Excessive acceleration/jerk
    kinematics = compute_kinematics(actions)
    if "cartesian" in kinematics:
        if "acceleration" in kinematics["cartesian"]:
            indicators["excessive_acceleration"] = {
                "max_accel": kinematics["cartesian"]["acceleration"]["max"],
                "mean_accel": kinematics["cartesian"]["acceleration"]["mean"],
                "definition": "Maximum and mean cartesian acceleration magnitude",
                "units": "position_units/s² (assuming constant hz)",
                "assumptions": ["Constant sampling rate", "Cartesian deltas interpretation"],
            }
        
        if "jerk" in kinematics["cartesian"]:
            indicators["excessive_acceleration"]["max_jerk"] = kinematics["cartesian"]["jerk"]["max"]
            indicators["excessive_acceleration"]["mean_jerk"] = kinematics["cartesian"]["jerk"]["mean"]
    
    # 3. Gripper discontinuities
    if actions_arr.shape[1] >= 7:
        gripper = actions_arr[:, 6]
        if len(gripper) > 1:
            grip_diffs = np.abs(np.diff(gripper))
            indicators["gripper_discontinuities"] = {
                "mean_diff": float(np.mean(grip_diffs)),
                "max_diff": float(np.max(grip_diffs)),
                "std_diff": float(np.std(grip_diffs)),
                "definition": "Absolute difference in gripper position between consecutive steps",
                "units": "gripper units (unknown)",
                "assumptions": ["Gripper is last dimension of action vector"],
            }
    
    # 4. Camera stream integrity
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
            "definition": "Image size consistency and count",
            "units": "bytes",
            "assumptions": ["JPEG images embedded in TFRecord"],
        }
    
    # 5. Temporal alignment
    indicators["temporal_alignment"] = {
        "n_steps": episode.get("n_steps", 0),
        "expected_steps_at_15hz": episode.get("n_steps", 0),  # Assuming 15Hz
        "timestamp_availability": False,
        "definition": "Step count vs expected duration",
        "units": "steps",
        "assumptions": ["Nominal 15Hz frequency", "No explicit timestamps"],
        "missing_prerequisites": ["Explicit timestamps", "Verified sampling rate"],
    }
    
    return indicators


# ---------------------------------------------------------------------------
# Main Analysis
# ---------------------------------------------------------------------------

def analyze_episode(raw: bytes, episode_idx: int) -> Dict[str, Any]:
    """Analyze one DROID episode."""
    # Parse episode
    episode = parse_droid_episode_simple(raw)
    
    # Data integrity
    integrity = analyze_data_integrity(episode)
    
    # Kinematics
    actions = episode.get("actions", [])
    kinematics = compute_kinematics(actions) if actions else {}
    
    # Quality indicators
    indicators = compute_quality_indicators(episode)
    
    return {
        "episode_idx": episode_idx,
        "episode_id": episode.get("episode_id", ""),
        "language_instruction": episode.get("language_instruction", ""),
        "n_steps": episode.get("n_steps", 0),
        "n_images": episode.get("n_images", 0),
        "data_integrity": integrity,
        "kinematics": kinematics,
        "quality_indicators": indicators,
        "field_counts": {
            k: v for k, v in episode.items() 
            if k.startswith(("obs_", "act_")) and k.endswith("_count")
        },
    }


def main():
    parser = argparse.ArgumentParser(description="DROID Robot Quality Pilot v0.1")
    parser.add_argument("--episodes", type=int, default=15, help="Number of episodes to analyze")
    parser.add_argument("--output", type=str, default=str(RESULTS_PATH), help="Output JSON path")
    parser.add_argument("--droid-dir", type=str, default=str(DROID_DIR), help="DROID data directory")
    args = parser.parse_args()
    
    droid_dir = Path(args.droid_dir)
    output_path = Path(args.output)
    
    print(f"DROID Robot Quality Pilot v0.1")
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
            "version": "0.1",
            "dataset": str(droid_dir),
            "n_episodes_requested": args.episodes,
            "n_tfrecord_files": len(tfrecord_files),
            "droid_hz_nominal": DROID_HZ,
            "timestamp_verification": "NOT VERIFIED - using nominal 15Hz",
        },
        "episodes": [],
        "aggregate_stats": {},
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
            episode_result = analyze_episode(raw, episodes_analyzed)
            results["episodes"].append(episode_result)
            episodes_analyzed += 1
            
            print(f"  Episode {episodes_analyzed}: {episode_result['n_steps']} steps, "
                  f"{episode_result['n_images']} images, "
                  f"instruction: {episode_result['language_instruction'][:50]}...")
            
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
    
    # Compute aggregate statistics
    if results["episodes"]:
        n_steps = [ep["n_steps"] for ep in results["episodes"]]
        n_images = [ep["n_images"] for ep in results["episodes"]]
        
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
            "total_nan": sum(ep["data_integrity"]["nan_count"] for ep in results["episodes"]),
            "total_inf": sum(ep["data_integrity"]["inf_count"] for ep in results["episodes"]),
            "total_repeated": sum(ep["data_integrity"]["repeated_samples"] for ep in results["episodes"]),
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
