#!/usr/bin/env python3
"""
DROID Multi-Episode TFDS Validation v0.2
Extend official TFDS loading to representative sample of episodes.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import defaultdict

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds


class EpisodeValidator:
    """Validator for individual episodes."""
    
    def __init__(self, episode_index: int, episode_data: Dict):
        self.episode_index = episode_index
        self.episode_data = episode_data
        self.results = {
            "episode_index": episode_index,
            "episode_metadata": {},
            "step_count": 0,
            "step_structure": {},
            "camera_validation": {},
            "observation_fields": {},
            "action_fields": {},
            "action_dict_fields": {},
            "data_integrity": {},
            "timing_provenance": {},
            "errors": []
        }
    
    def validate(self) -> Dict[str, Any]:
        """Run all validations for this episode."""
        try:
            self._extract_metadata()
            self._validate_steps()
            self._validate_cameras()
            self._validate_observations()
            self._validate_actions()
            self._validate_data_integrity()
            self._check_timing_provenance()
        except Exception as e:
            self.results["errors"].append(f"Validation error: {str(e)}")
            import traceback
            self.results["errors"].append(traceback.format_exc())
        
        return self.results
    
    def _extract_metadata(self):
        """Extract episode metadata."""
        metadata = self.episode_data.get("episode_metadata", {})
        self.results["episode_metadata"] = {
            "file_path": metadata.get("file_path", b"").decode("utf-8") if isinstance(metadata.get("file_path"), bytes) else str(metadata.get("file_path", "")),
            "recording_folderpath": metadata.get("recording_folderpath", b"").decode("utf-8") if isinstance(metadata.get("recording_folderpath"), bytes) else str(metadata.get("recording_folderpath", "")),
        }
    
    def _validate_steps(self):
        """Validate step structure."""
        steps = self.episode_data.get("steps", [])
        self.results["step_count"] = len(steps)
        
        if not steps:
            self.results["errors"].append("No steps found")
            return
        
        # Convert steps to numpy for analysis
        steps_np = []
        for step in steps:
            step_np = tf.nest.map_structure(lambda x: x.numpy() if hasattr(x, 'numpy') else x, step)
            steps_np.append(step_np)
        
        # Analyze step structure
        structure = {
            "total_steps": len(steps_np),
            "is_first_count": 0,
            "is_last_count": 0,
            "is_terminal_count": 0,
            "reward_values": [],
            "discount_values": [],
            "language_instructions": set(),
            "missing_fields": defaultdict(int),
            "malformed_steps": []
        }
        
        for i, step in enumerate(steps_np):
            # Check required fields
            required_fields = ["is_first", "is_last", "is_terminal", "reward", "discount", 
                             "language_instruction", "action", "action_dict", "observation"]
            
            for field in required_fields:
                if field not in step:
                    structure["missing_fields"][field] += 1
                    if len(structure["malformed_steps"]) < 5:  # Limit examples
                        structure["malformed_steps"].append({
                            "step_index": i,
                            "missing_field": field
                        })
            
            # Count flags
            if step.get("is_first", False):
                structure["is_first_count"] += 1
            if step.get("is_last", False):
                structure["is_last_count"] += 1
            if step.get("is_terminal", False):
                structure["is_terminal_count"] += 1
            
            # Collect rewards and discounts
            if "reward" in step:
                structure["reward_values"].append(float(step["reward"]))
            if "discount" in step:
                structure["discount_values"].append(float(step["discount"]))
            
            # Collect language instructions
            if "language_instruction" in step:
                lang = step["language_instruction"]
                if isinstance(lang, bytes):
                    lang = lang.decode("utf-8")
                structure["language_instructions"].add(lang)
        
        # Convert sets to lists for JSON serialization
        structure["language_instructions"] = list(structure["language_instructions"])
        structure["missing_fields"] = dict(structure["missing_fields"])
        
        self.results["step_structure"] = structure
        self.steps_np = steps_np  # Store for later use
    
    def _validate_cameras(self):
        """Validate camera streams."""
        if not hasattr(self, 'steps_np') or not self.steps_np:
            return
        
        camera_keys = ["exterior_image_1_left", "exterior_image_2_left", "wrist_image_left"]
        
        for cam_key in camera_keys:
            cam_data = {
                "present": False,
                "frame_count": 0,
                "expected_frames": len(self.steps_np),
                "missing_frames": 0,
                "decode_failures": 0,
                "dimensions": set(),
                "dtypes": set(),
                "consecutive_duplicates": 0,
                "one_frame_per_step": False,
                "errors": []
            }
            
            frames = []
            prev_frame = None
            
            for i, step in enumerate(self.steps_np):
                obs = step.get("observation", {})
                if cam_key in obs:
                    cam_data["present"] = True
                    img = obs[cam_key]
                    
                    # Check if it's a valid numpy array
                    if isinstance(img, np.ndarray):
                        cam_data["frame_count"] += 1
                        frames.append(img)
                        
                        # Track dimensions and dtypes
                        cam_data["dimensions"].add(img.shape)
                        cam_data["dtypes"].add(str(img.dtype))
                        
                        # Check for consecutive duplicates
                        if prev_frame is not None and np.array_equal(img, prev_frame):
                            cam_data["consecutive_duplicates"] += 1
                        prev_frame = img
                    else:
                        cam_data["decode_failures"] += 1
                        cam_data["errors"].append(f"Step {i}: Not a numpy array")
                else:
                    cam_data["missing_frames"] += 1
            
            # Check if one frame per step
            cam_data["one_frame_per_step"] = (cam_data["frame_count"] == cam_data["expected_frames"])
            
            # Convert sets to lists for JSON
            cam_data["dimensions"] = [list(d) for d in cam_data["dimensions"]]
            cam_data["dtypes"] = list(cam_data["dtypes"])
            
            self.results["camera_validation"][cam_key] = cam_data
    
    def _validate_observations(self):
        """Validate observation fields."""
        if not hasattr(self, 'steps_np') or not self.steps_np:
            return
        
        # Get observation keys from first step
        first_obs = self.steps_np[0].get("observation", {})
        obs_keys = list(first_obs.keys())
        
        for key in obs_keys:
            if "image" in key:
                continue  # Skip images, handled in camera validation
            
            field_data = {
                "present": True,
                "shape": None,
                "dtype": None,
                "missing_count": 0,
                "nan_count": 0,
                "inf_count": 0,
                "min_value": None,
                "max_value": None,
                "mean_value": None,
                "sample_values": []
            }
            
            values = []
            for step in self.steps_np:
                obs = step.get("observation", {})
                if key in obs:
                    val = obs[key]
                    if isinstance(val, np.ndarray):
                        values.append(val)
                        
                        # Track stats
                        if field_data["shape"] is None:
                            field_data["shape"] = val.shape
                            field_data["dtype"] = str(val.dtype)
                        
                        # Check for NaN/Inf
                        if np.isnan(val).any():
                            field_data["nan_count"] += 1
                        if np.isinf(val).any():
                            field_data["inf_count"] += 1
                        
                        # Track min/max/mean
                        if field_data["min_value"] is None:
                            field_data["min_value"] = float(np.min(val))
                            field_data["max_value"] = float(np.max(val))
                            field_data["mean_value"] = float(np.mean(val))
                        else:
                            field_data["min_value"] = min(field_data["min_value"], float(np.min(val)))
                            field_data["max_value"] = max(field_data["max_value"], float(np.max(val)))
                            field_data["mean_value"] = (field_data["mean_value"] + float(np.mean(val))) / 2
                else:
                    field_data["missing_count"] += 1
            
            # Add sample values from first step
            if values:
                field_data["sample_values"] = values[0].flatten()[:5].tolist() if values[0].size > 5 else values[0].tolist()
            
            self.results["observation_fields"][key] = field_data
    
    def _validate_actions(self):
        """Validate action fields."""
        if not hasattr(self, 'steps_np') or not self.steps_np:
            return
        
        # Validate main action field
        action_data = {
            "present": True,
            "shape": None,
            "dtype": None,
            "missing_count": 0,
            "nan_count": 0,
            "inf_count": 0,
            "min_value": None,
            "max_value": None,
            "mean_value": None,
            "sample_values": []
        }
        
        actions = []
        for step in self.steps_np:
            if "action" in step:
                val = step["action"]
                if isinstance(val, np.ndarray):
                    actions.append(val)
                    
                    if action_data["shape"] is None:
                        action_data["shape"] = val.shape
                        action_data["dtype"] = str(val.dtype)
                    
                    if np.isnan(val).any():
                        action_data["nan_count"] += 1
                    if np.isinf(val).any():
                        action_data["inf_count"] += 1
                    
                    if action_data["min_value"] is None:
                        action_data["min_value"] = float(np.min(val))
                        action_data["max_value"] = float(np.max(val))
                        action_data["mean_value"] = float(np.mean(val))
                    else:
                        action_data["min_value"] = min(action_data["min_value"], float(np.min(val)))
                        action_data["max_value"] = max(action_data["max_value"], float(np.max(val)))
                        action_data["mean_value"] = (action_data["mean_value"] + float(np.mean(val))) / 2
            else:
                action_data["missing_count"] += 1
        
        if actions:
            action_data["sample_values"] = actions[0].tolist()
        
        self.results["action_fields"]["action"] = action_data
        
        # Validate action_dict fields
        first_action_dict = self.steps_np[0].get("action_dict", {})
        action_dict_keys = list(first_action_dict.keys())
        
        for key in action_dict_keys:
            field_data = {
                "present": True,
                "shape": None,
                "dtype": None,
                "missing_count": 0,
                "nan_count": 0,
                "inf_count": 0,
                "min_value": None,
                "max_value": None,
                "mean_value": None,
                "sample_values": []
            }
            
            values = []
            for step in self.steps_np:
                action_dict = step.get("action_dict", {})
                if key in action_dict:
                    val = action_dict[key]
                    if isinstance(val, np.ndarray):
                        values.append(val)
                        
                        if field_data["shape"] is None:
                            field_data["shape"] = val.shape
                            field_data["dtype"] = str(val.dtype)
                        
                        if np.isnan(val).any():
                            field_data["nan_count"] += 1
                        if np.isinf(val).any():
                            field_data["inf_count"] += 1
                        
                        if field_data["min_value"] is None:
                            field_data["min_value"] = float(np.min(val))
                            field_data["max_value"] = float(np.max(val))
                            field_data["mean_value"] = float(np.mean(val))
                        else:
                            field_data["min_value"] = min(field_data["min_value"], float(np.min(val)))
                            field_data["max_value"] = max(field_data["max_value"], float(np.max(val)))
                            field_data["mean_value"] = (field_data["mean_value"] + float(np.mean(val))) / 2
                else:
                    field_data["missing_count"] += 1
            
            if values:
                field_data["sample_values"] = values[0].tolist()
            
            self.results["action_dict_fields"][key] = field_data
    
    def _validate_data_integrity(self):
        """Validate overall data integrity."""
        if not hasattr(self, 'steps_np') or not self.steps_np:
            return
        
        integrity = {
            "total_steps": len(self.steps_np),
            "steps_with_all_fields": 0,
            "steps_with_missing_observation": 0,
            "steps_with_missing_action": 0,
            "steps_with_missing_language": 0,
            "reward_distribution": {},
            "discount_distribution": {},
            "language_instruction_count": 0
        }
        
        reward_counts = defaultdict(int)
        discount_counts = defaultdict(int)
        
        for step in self.steps_np:
            # Check field completeness
            has_observation = "observation" in step and len(step["observation"]) > 0
            has_action = "action" in step
            has_language = "language_instruction" in step
            
            if has_observation and has_action and has_language:
                integrity["steps_with_all_fields"] += 1
            
            if not has_observation:
                integrity["steps_with_missing_observation"] += 1
            if not has_action:
                integrity["steps_with_missing_action"] += 1
            if not has_language:
                integrity["steps_with_missing_language"] += 1
            
            # Count rewards and discounts
            if "reward" in step:
                reward_counts[float(step["reward"])] += 1
            if "discount" in step:
                discount_counts[float(step["discount"])] += 1
            if has_language:
                integrity["language_instruction_count"] += 1
        
        integrity["reward_distribution"] = dict(reward_counts)
        integrity["discount_distribution"] = dict(discount_counts)
        
        self.results["data_integrity"] = integrity
    
    def _check_timing_provenance(self):
        """Check for timing and provenance metadata."""
        timing = {
            "timestamps_found": False,
            "sampling_rate_found": False,
            "coordinate_frame_found": False,
            "units_found": False,
            "robot_id_found": False,
            "camera_id_found": False,
            "session_id_found": False,
            "available_metadata": [],
            "absent_metadata": []
        }
        
        # Check episode metadata
        metadata = self.episode_data.get("episode_metadata", {})
        metadata_keys = list(metadata.keys())
        timing["available_metadata"].extend([f"episode_metadata.{k}" for k in metadata_keys])
        
        # Check step metadata
        if hasattr(self, 'steps_np') and self.steps_np:
            first_step = self.steps_np[0]
            step_keys = list(first_step.keys())
            timing["available_metadata"].extend([f"step.{k}" for k in step_keys])
            
            # Check observation metadata
            obs = first_step.get("observation", {})
            obs_keys = list(obs.keys())
            timing["available_metadata"].extend([f"observation.{k}" for k in obs_keys])
        
        # Check for specific timing/provenance fields
        timing_fields = ["timestamp", "time", "sampling_rate", "hz", "frequency",
                        "coordinate_frame", "frame", "units", "unit",
                        "robot_id", "robot", "camera_id", "camera",
                        "session_id", "session", "recording_id"]
        
        for field in timing_fields:
            found = False
            for meta_key in timing["available_metadata"]:
                if field.lower() in meta_key.lower():
                    found = True
                    break
            
            if found:
                if "timestamp" in field or "time" in field:
                    timing["timestamps_found"] = True
                elif "sampling" in field or "hz" in field or "frequency" in field:
                    timing["sampling_rate_found"] = True
                elif "coordinate" in field or "frame" in field:
                    timing["coordinate_frame_found"] = True
                elif "unit" in field:
                    timing["units_found"] = True
                elif "robot" in field:
                    timing["robot_id_found"] = True
                elif "camera" in field:
                    timing["camera_id_found"] = True
                elif "session" in field or "recording" in field:
                    timing["session_id_found"] = True
            else:
                timing["absent_metadata"].append(field)
        
        self.results["timing_provenance"] = timing


def sample_episodes(builder, num_episodes: int = 15, seed: int = 42) -> List[int]:
    """Sample episodes from the dataset."""
    # Get total number of episodes
    info = builder.info
    total_episodes = info.splits["train"].num_examples
    
    # Create deterministic sample
    random.seed(seed)
    
    # Include first, middle, and last episodes
    first_episodes = [0, 1, 2]
    middle_episodes = [total_episodes // 2 - 1, total_episodes // 2, total_episodes // 2 + 1]
    last_episodes = [total_episodes - 3, total_episodes - 2, total_episodes - 1]
    
    # Random sample for remaining
    remaining = num_episodes - len(first_episodes) - len(middle_episodes) - len(last_episodes)
    if remaining > 0:
        available = [i for i in range(total_episodes) if i not in first_episodes + middle_episodes + last_episodes]
        random_sample = random.sample(available, min(remaining, len(available)))
    else:
        random_sample = []
    
    # Combine and sort
    all_episodes = sorted(set(first_episodes + middle_episodes + last_episodes + random_sample))
    
    return all_episodes[:num_episodes], total_episodes, seed


def main():
    print("=" * 80)
    print("DROID Multi-Episode TFDS Validation v0.2")
    print("=" * 80)
    
    data_dir = Path.home() / "droid_data/droid_100/1.0.0"
    builder = tfds.builder_from_directory(str(data_dir))
    
    # Sample episodes
    episode_indices, total_episodes, seed = sample_episodes(builder, num_episodes=15, seed=42)
    
    print(f"\nTotal episodes in dataset: {total_episodes}")
    print(f"Sampled episodes: {episode_indices}")
    print(f"Sampling seed: {seed}")
    
    # Load dataset
    ds = builder.as_dataset(split="train", shuffle_files=False)
    
    # Collect episodes
    episodes = {}
    target_set = set(episode_indices)
    
    for i, episode in enumerate(ds):
        if i in target_set:
            episodes[i] = episode
            if len(episodes) == len(target_set):
                break
    
    print(f"\nLoaded {len(episodes)} episodes")
    
    # Validate each episode
    all_results = []
    for idx in episode_indices:
        if idx in episodes:
            print(f"\nValidating episode {idx}...")
            validator = EpisodeValidator(idx, episodes[idx])
            result = validator.validate()
            all_results.append(result)
            print(f"  Steps: {result['step_count']}")
            print(f"  Cameras: {list(result['camera_validation'].keys())}")
            print(f"  Errors: {len(result['errors'])}")
        else:
            print(f"\nEpisode {idx} not found in dataset")
            all_results.append({
                "episode_index": idx,
                "errors": ["Episode not found"]
            })
    
    # Aggregate results
    aggregated = {
        "validation_version": "0.2",
        "dataset_info": {
            "path": str(data_dir),
            "name": builder.name,
            "version": str(builder.info.version),
            "total_episodes": total_episodes,
            "sampled_episodes": episode_indices,
            "sampling_seed": seed
        },
        "episode_results": all_results,
        "summary": {
            "total_episodes_validated": len(all_results),
            "total_steps": sum(r.get("step_count", 0) for r in all_results),
            "step_count_distribution": {},
            "camera_coverage": {},
            "field_completeness": {},
            "data_integrity_stats": {},
            "timing_limitations": {}
        }
    }
    
    # Calculate summary statistics
    step_counts = [r.get("step_count", 0) for r in all_results]
    aggregated["summary"]["step_count_distribution"] = {
        "min": min(step_counts) if step_counts else 0,
        "max": max(step_counts) if step_counts else 0,
        "mean": np.mean(step_counts) if step_counts else 0,
        "median": np.median(step_counts) if step_counts else 0,
        "std": np.std(step_counts) if step_counts else 0
    }
    
    # Camera coverage
    camera_stats = defaultdict(lambda: {"present": 0, "total_frames": 0, "missing_frames": 0, "decode_failures": 0})
    for result in all_results:
        for cam_key, cam_data in result.get("camera_validation", {}).items():
            if cam_data.get("present", False):
                camera_stats[cam_key]["present"] += 1
            camera_stats[cam_key]["total_frames"] += cam_data.get("frame_count", 0)
            camera_stats[cam_key]["missing_frames"] += cam_data.get("missing_frames", 0)
            camera_stats[cam_key]["decode_failures"] += cam_data.get("decode_failures", 0)
    
    aggregated["summary"]["camera_coverage"] = dict(camera_stats)
    
    # Field completeness
    field_completeness = defaultdict(lambda: {"present": 0, "missing": 0, "nan": 0, "inf": 0})
    for result in all_results:
        for field_type in ["observation_fields", "action_fields", "action_dict_fields"]:
            for field_key, field_data in result.get(field_type, {}).items():
                field_id = f"{field_type}.{field_key}"
                if field_data.get("present", False):
                    field_completeness[field_id]["present"] += 1
                field_completeness[field_id]["missing"] += field_data.get("missing_count", 0)
                field_completeness[field_id]["nan"] += field_data.get("nan_count", 0)
                field_completeness[field_id]["inf"] += field_data.get("inf_count", 0)
    
    aggregated["summary"]["field_completeness"] = dict(field_completeness)
    
    # Data integrity
    total_steps = sum(r.get("step_count", 0) for r in all_results)
    steps_with_all_fields = sum(r.get("data_integrity", {}).get("steps_with_all_fields", 0) for r in all_results)
    aggregated["summary"]["data_integrity_stats"] = {
        "total_steps": total_steps,
        "steps_with_all_fields": steps_with_all_fields,
        "completeness_ratio": steps_with_all_fields / total_steps if total_steps > 0 else 0
    }
    
    # Timing limitations
    timing_found = defaultdict(int)
    for result in all_results:
        timing = result.get("timing_provenance", {})
        for key in ["timestamps_found", "sampling_rate_found", "coordinate_frame_found", 
                   "units_found", "robot_id_found", "camera_id_found", "session_id_found"]:
            if timing.get(key, False):
                timing_found[key] += 1
    
    aggregated["summary"]["timing_limitations"] = dict(timing_found)
    
    # Save results
    output_path = Path("experiments/results_droid_tfds_multiepisode_validation_v02.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(aggregated, f, indent=2, default=str)
    
    print(f"\nResults saved to: {output_path}")
    
    # Print summary
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)
    print(f"Episodes validated: {len(all_results)}")
    print(f"Total steps: {aggregated['summary']['total_steps']}")
    print(f"Step count range: {aggregated['summary']['step_count_distribution']['min']} - {aggregated['summary']['step_count_distribution']['max']}")
    print(f"Step count mean: {aggregated['summary']['step_count_distribution']['mean']:.1f}")
    print(f"\nCamera coverage:")
    for cam, stats in aggregated["summary"]["camera_coverage"].items():
        print(f"  {cam}: {stats['present']}/{len(all_results)} episodes, {stats['total_frames']} frames")
    print(f"\nData integrity: {aggregated['summary']['data_integrity_stats']['completeness_ratio']:.2%} complete")
    print(f"\nTiming metadata found:")
    for key, count in aggregated["summary"]["timing_limitations"].items():
        print(f"  {key}: {count}/{len(all_results)} episodes")


if __name__ == "__main__":
    main()
