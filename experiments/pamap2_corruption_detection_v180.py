#!/usr/bin/env python3
"""
PAMAP2 S2S Corruption Detection v1.8.0 — Controlled Corruption Benchmark

Evaluates whether S2S v1.8.0 detects known injected sensor-data faults
in real PAMAP2 hand-IMU recordings.

This experiment evaluates sensor-data quality detection, not downstream classification.

Corruption families:
- A: Additive Gaussian noise (moderate/severe)
- B: Periodic contamination (sinusoidal, 12 Hz)
- C: Axis gain corruption (×2.0, ×5.0)
- D: Sensor freeze (25%, 50% of samples)

Sham controls: Unchanged copies to verify determinism.

Evaluation: Paired score changes, tier degradation, new failed laws.
"""

import os
import sys
import json
import math
import random
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np

sys.path.insert(0, os.path.expanduser("~/S2S"))
from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine

# Configuration
WIN = 256
HZ = 100.0
RANDOM_SEED = 42

# PAMAP2 column mapping (zero-based Python indices)
COL_TIMESTAMP = 0
COL_ACTIVITY = 1
COL_HAND_ACCEL = [4, 5, 6]  # ±16g, already in m/s²
COL_HAND_GYRO = [10, 11, 12]  # rad/s

# Activity mapping (preserved from previous experiments)
ACTIVITY_MAP = {
    1: 0,   # Lying
    2: 1,   # Sitting
    3: 2,   # Standing
    4: 3,   # Walking
    5: 4,   # Running
    6: 5,   # Cycling
    7: 6,   # Nordic walking
    12: 7,  # Stairs up
}

ACTIVITY_NAMES = {
    0: "LYING",
    1: "SITTING",
    2: "STANDING",
    3: "WALKING",
    4: "RUNNING",
    5: "CYCLING",
    6: "NORDIC_WALK",
    7: "STAIRS_UP",
}

DATA_DIR = os.path.expanduser("~/S2S_data/pamap2")
OUTPUT_DIR = os.path.expanduser("~/S2S/experiments")
FINDINGS_DIR = os.path.expanduser("~/S2S/findings")

# Corruption parameters
NOISE_MODERATE_FACTOR = 0.5
NOISE_SEVERE_FACTOR = 2.0
SINUSOIDAL_FREQ_HZ = 12.0
SINUSOIDAL_AMPLITUDE_LOW = 0.25
SINUSOIDAL_AMPLITUDE_HIGH = 1.0
GAIN_FACTORS = [2.0, 5.0]
FREEZE_FRACTIONS = [0.25, 0.50]


def load_pamap2_subject(path: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Load PAMAP2 subject file with correct hand IMU mapping.
    
    Handles variable column counts by filtering malformed rows.
    """
    try:
        valid_rows = []
        with open(path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 54:
                    try:
                        row = [float(x) for x in parts]
                        valid_rows.append(row)
                    except ValueError:
                        continue
        
        if len(valid_rows) == 0:
            print(f"  WARNING: No valid rows found in {path}")
            return None, None, None, None
        
        data = np.array(valid_rows, dtype=np.float64)
        
        timestamps = data[:, COL_TIMESTAMP]
        labels = data[:, COL_ACTIVITY]
        accel = data[:, COL_HAND_ACCEL]
        gyro = data[:, COL_HAND_GYRO]
        
        return timestamps, accel, gyro, labels
    except Exception as e:
        print(f"  ERROR loading {path}: {e}")
        return None, None, None, None


def create_windows(
    timestamps: np.ndarray,
    accel: np.ndarray,
    gyro: np.ndarray,
    labels: np.ndarray,
    subject_id: str
) -> List[Dict]:
    """
    Create 256-sample non-overlapping windows with strict validation.
    """
    windows = []
    n_samples = len(accel)
    
    for start in range(0, n_samples - WIN + 1, WIN):
        end = start + WIN
        
        mid_idx = start + WIN // 2
        mid_label = int(labels[mid_idx]) if not np.isnan(labels[mid_idx]) else -1
        
        if mid_label not in ACTIVITY_MAP:
            continue
        
        window_labels = labels[start:end]
        valid_labels = window_labels[~np.isnan(window_labels)]
        if len(valid_labels) == 0:
            continue
        
        mapped_labels = [ACTIVITY_MAP.get(int(l), -1) for l in valid_labels if int(l) in ACTIVITY_MAP]
        if len(mapped_labels) == 0:
            continue
        
        target_activity = ACTIVITY_MAP[mid_label]
        matching = sum(1 for l in mapped_labels if l == target_activity)
        if matching / len(mapped_labels) < 0.8:
            continue
        
        acc_win = accel[start:end]
        gyr_win = gyro[start:end]
        ts_win = timestamps[start:end]
        
        if not np.all(np.isfinite(acc_win)):
            continue
        
        gyro_complete = np.all(np.isfinite(gyr_win))
        
        if not np.all(np.isfinite(ts_win)):
            continue
        if not np.all(np.diff(ts_win) > 0):
            continue
        
        windows.append({
            "subject_id": subject_id,
            "start_idx": start,
            "end_idx": end,
            "timestamps": ts_win,
            "accel": acc_win.copy(),
            "gyro": gyr_win.copy(),
            "gyro_complete": gyro_complete,
            "label": target_activity,
            "label_name": ACTIVITY_NAMES[target_activity],
        })
    
    return windows


def certify_window(
    pe: PhysicsEngine,
    acc_win: np.ndarray,
    gyro_win: np.ndarray,
    gyro_complete: bool,
    timestamps: np.ndarray
) -> Dict:
    """
    Certify a single window with S2S PhysicsEngine.
    """
    imu_raw = {
        "timestamps_ns": timestamps.astype(np.int64).tolist(),
        "accel": acc_win.tolist(),
    }
    
    if gyro_complete and np.all(np.isfinite(gyro_win)):
        imu_raw["gyro"] = gyro_win.tolist()
    
    result = pe.certify(imu_raw, segment="hand")
    
    return {
        "tier": result.get("tier", "UNVERIFIED"),
        "score": result.get("physical_law_score", 0),
        "laws_failed": result.get("laws_failed", []),
        "laws_passed": result.get("laws_passed", []),
        "status": result.get("status", "UNKNOWN"),
    }


# Corruption functions

def add_gaussian_noise(
    accel: np.ndarray,
    gyro: np.ndarray,
    noise_factor: float,
    seed: int
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Add independent Gaussian noise to all sensor axes.
    
    noise_factor: multiplier for original axis standard deviation
    """
    np.random.seed(seed)
    
    acc_corrupted = accel.copy()
    gyr_corrupted = gyro.copy()
    
    perturbation_magnitudes = {}
    
    # Add noise to accelerometer axes
    for ax in range(3):
        axis_std = np.std(accel[:, ax])
        noise_std = noise_factor * axis_std
        noise = np.random.randn(len(accel)) * noise_std
        acc_corrupted[:, ax] += noise
        perturbation_magnitudes[f"accel_ax{ax}"] = float(np.std(noise))
    
    # Add noise to gyroscope axes
    for ax in range(3):
        axis_std = np.std(gyro[:, ax])
        noise_std = noise_factor * axis_std
        noise = np.random.randn(len(gyro)) * noise_std
        gyr_corrupted[:, ax] += noise
        perturbation_magnitudes[f"gyro_ax{ax}"] = float(np.std(noise))
    
    return acc_corrupted, gyr_corrupted, {
        "corruption_type": "gaussian_noise",
        "noise_factor": noise_factor,
        "perturbation_magnitudes": perturbation_magnitudes,
    }


def add_sinusoidal_contamination(
    accel: np.ndarray,
    gyro: np.ndarray,
    amplitude_factor: float,
    seed: int
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Add coherent sinusoidal disturbance to sensor axes.
    
    amplitude_factor: multiplier for original axis standard deviation
    frequency: fixed at 12 Hz
    """
    np.random.seed(seed)
    
    acc_corrupted = accel.copy()
    gyr_corrupted = gyro.copy()
    
    # Generate time vector
    t = np.arange(len(accel)) / HZ
    
    # Random phase for each axis
    phases = np.random.uniform(0, 2 * np.pi, 6)  # 3 accel + 3 gyro axes
    
    perturbation_magnitudes = {}
    disturbed_axes = []
    
    # Add sinusoidal contamination to accelerometer axes
    for ax in range(3):
        axis_std = np.std(accel[:, ax])
        amplitude = amplitude_factor * axis_std
        phase = phases[ax]
        sinusoid = amplitude * np.sin(2 * np.pi * SINUSOIDAL_FREQ_HZ * t + phase)
        acc_corrupted[:, ax] += sinusoid
        perturbation_magnitudes[f"accel_ax{ax}"] = float(amplitude)
        disturbed_axes.append(f"accel_ax{ax}")
    
    # Add sinusoidal contamination to gyroscope axes
    for ax in range(3):
        axis_std = np.std(gyro[:, ax])
        amplitude = amplitude_factor * axis_std
        phase = phases[3 + ax]
        sinusoid = amplitude * np.sin(2 * np.pi * SINUSOIDAL_FREQ_HZ * t + phase)
        gyr_corrupted[:, ax] += sinusoid
        perturbation_magnitudes[f"gyro_ax{ax}"] = float(amplitude)
        disturbed_axes.append(f"gyro_ax{ax}")
    
    return acc_corrupted, gyr_corrupted, {
        "corruption_type": "sinusoidal_contamination",
        "frequency_hz": SINUSOIDAL_FREQ_HZ,
        "amplitude_factor": amplitude_factor,
        "disturbed_axes": disturbed_axes,
        "perturbation_magnitudes": perturbation_magnitudes,
    }


def apply_axis_gain(
    accel: np.ndarray,
    gyro: np.ndarray,
    gain_factor: float,
    axis_index: int,
    sensor_type: str  # "accel" or "gyro"
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Multiply one selected sensor axis by gain factor.
    
    gain_factor: 2.0 or 5.0
    axis_index: 0, 1, or 2 (x, y, z)
    sensor_type: "accel" or "gyro"
    """
    acc_corrupted = accel.copy()
    gyr_corrupted = gyro.copy()
    
    if sensor_type == "accel":
        acc_corrupted[:, axis_index] *= gain_factor
        affected_axis = f"accel_ax{axis_index}"
    else:
        gyr_corrupted[:, axis_index] *= gain_factor
        affected_axis = f"gyro_ax{axis_index}"
    
    return acc_corrupted, gyr_corrupted, {
        "corruption_type": "axis_gain",
        "gain_factor": gain_factor,
        "affected_axis": affected_axis,
        "sensor_type": sensor_type,
        "axis_index": axis_index,
    }


def apply_sensor_freeze(
    accel: np.ndarray,
    gyro: np.ndarray,
    freeze_fraction: float,
    seed: int,
    activity_label: int
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Replace a contiguous portion of the window with repeated sensor values.
    
    freeze_fraction: 0.25 or 0.50
    Places frozen interval within active movement when possible.
    """
    np.random.seed(seed)
    
    acc_corrupted = accel.copy()
    gyr_corrupted = gyro.copy()
    
    n_samples = len(accel)
    n_frozen = int(n_samples * freeze_fraction)
    
    # For dynamic activities, place freeze in middle (active movement)
    # For static activities, place freeze randomly
    dynamic_activities = [3, 4, 5, 6, 7]  # WALKING, RUNNING, CYCLING, NORDIC_WALK, STAIRS_UP
    
    if activity_label in dynamic_activities:
        # Place in middle 50% of window
        start_min = n_samples // 4
        start_max = n_samples // 2
        freeze_start = np.random.randint(start_min, start_max)
    else:
        # Place randomly
        freeze_start = np.random.randint(0, n_samples - n_frozen)
    
    freeze_end = min(freeze_start + n_frozen, n_samples)
    
    # Freeze accelerometer
    freeze_values_acc = acc_corrupted[freeze_start, :].copy()
    for i in range(freeze_start, freeze_end):
        acc_corrupted[i, :] = freeze_values_acc
    
    # Freeze gyroscope
    freeze_values_gyr = gyr_corrupted[freeze_start, :].copy()
    for i in range(freeze_start, freeze_end):
        gyr_corrupted[i, :] = freeze_values_gyr
    
    return acc_corrupted, gyr_corrupted, {
        "corruption_type": "sensor_freeze",
        "freeze_fraction": freeze_fraction,
        "freeze_start": int(freeze_start),
        "freeze_end": int(freeze_end),
        "n_frozen_samples": int(freeze_end - freeze_start),
        "activity_label": activity_label,
    }


def compute_paired_statistics(values_a: List[float], values_b: List[float]) -> Dict:
    """
    Compute paired statistics for two conditions.
    """
    diffs = np.array(values_a) - np.array(values_b)
    mean_diff = np.mean(diffs)
    std_diff = np.std(diffs, ddof=1) if len(diffs) > 1 else 0
    
    # Bootstrap CI
    n_bootstrap = 10000
    bootstrap_means = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(diffs, size=len(diffs), replace=True)
        bootstrap_means.append(np.mean(sample))
    
    ci_low = np.percentile(bootstrap_means, 2.5)
    ci_high = np.percentile(bootstrap_means, 97.5)
    
    return {
        "mean_difference": float(mean_diff),
        "std_difference": float(std_diff),
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "n_pairs": len(diffs),
    }


def main():
    """Main experiment execution."""
    print("=" * 70)
    print("PAMAP2 S2S Corruption Detection v1.8.0")
    print("Controlled Corruption Benchmark")
    print("=" * 70)
    print()
    
    # Set random seeds
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    # Discover subject files
    subject_files = sorted([
        f for f in os.listdir(DATA_DIR)
        if f.startswith("subject") and f.endswith(".dat")
    ])
    
    print(f"Found {len(subject_files)} subject files")
    
    # Load all subjects and create windows
    all_windows = []
    subject_stats = {}
    
    for fname in subject_files:
        subject_id = fname.replace(".dat", "")
        path = os.path.join(DATA_DIR, fname)
        
        print(f"\nLoading {subject_id}...", end=" ", flush=True)
        
        timestamps, accel, gyro, labels = load_pamap2_subject(path)
        
        if timestamps is None:
            print("FAILED")
            subject_stats[subject_id] = {"status": "load_failed", "windows": 0}
            continue
        
        windows = create_windows(timestamps, accel, gyro, labels, subject_id)
        
        print(f"{len(windows)} windows")
        
        all_windows.extend(windows)
        subject_stats[subject_id] = {
            "status": "loaded",
            "windows": len(windows),
        }
    
    print(f"\nTotal windows: {len(all_windows)}")
    
    if len(all_windows) < 100:
        print("ERROR: Insufficient windows for experiment")
        return
    
    # Certify all original windows
    print("\nCertifying original windows...")
    pe = PhysicsEngine()
    
    for i, w in enumerate(all_windows):
        cert = certify_window(pe, w["accel"], w["gyro"], w["gyro_complete"], w["timestamps"])
        w["original_tier"] = cert["tier"]
        w["original_score"] = cert["score"]
        w["original_laws_failed"] = cert["laws_failed"]
        w["original_laws_passed"] = cert["laws_passed"]
        
        if (i + 1) % 500 == 0:
            print(f"  Certified {i+1}/{len(all_windows)} windows")
    
    print(f"  Certified all {len(all_windows)} windows")
    
    # Baseline tier distribution
    tier_counts = Counter(w["original_tier"] for w in all_windows)
    print(f"\nBaseline tier distribution:")
    for tier in sorted(tier_counts.keys()):
        print(f"  {tier}: {tier_counts[tier]} ({tier_counts[tier]/len(all_windows)*100:.1f}%)")
    
    # Apply corruptions and certify
    print("\nApplying corruptions and certifying...")
    
    corruption_results = defaultdict(list)  # corruption_type -> list of results
    sham_results = []  # Sham control results
    
    for i, w in enumerate(all_windows):
        subject_id = w["subject_id"]
        activity_label = w["label"]
        
        # Sham control (unchanged copy)
        sham_acc = w["accel"].copy()
        sham_gyr = w["gyro"].copy()
        pe_sham = PhysicsEngine()
        sham_cert = certify_window(pe_sham, sham_acc, sham_gyr, w["gyro_complete"], w["timestamps"])
        
        sham_results.append({
            "subject_id": subject_id,
            "activity_label": activity_label,
            "original_tier": w["original_tier"],
            "original_score": w["original_score"],
            "sham_tier": sham_cert["tier"],
            "sham_score": sham_cert["score"],
            "tier_match": w["original_tier"] == sham_cert["tier"],
            "score_match": abs(w["original_score"] - sham_cert["score"]) < 0.01,
        })
        
        # Corruption A: Gaussian noise (moderate and severe)
        for severity, factor in [("moderate", NOISE_MODERATE_FACTOR), ("severe", NOISE_SEVERE_FACTOR)]:
            seed = RANDOM_SEED + i * 100 + (0 if severity == "moderate" else 1)
            acc_corr, gyr_corr, params = add_gaussian_noise(
                w["accel"], w["gyro"], factor, seed
            )
            
            pe_corr = PhysicsEngine()
            corr_cert = certify_window(pe_corr, acc_corr, gyr_corr, w["gyro_complete"], w["timestamps"])
            
            corruption_results[f"gaussian_noise_{severity}"].append({
                "subject_id": subject_id,
                "activity_label": activity_label,
                "original_tier": w["original_tier"],
                "original_score": w["original_score"],
                "corrupted_tier": corr_cert["tier"],
                "corrupted_score": corr_cert["score"],
                "score_diff": w["original_score"] - corr_cert["score"],
                "original_laws_failed": w["original_laws_failed"],
                "corrupted_laws_failed": corr_cert["laws_failed"],
                "new_laws_failed": list(set(corr_cert["laws_failed"]) - set(w["original_laws_failed"])),
                "corruption_params": params,
            })
        
        # Corruption B: Sinusoidal contamination (low and high amplitude)
        for severity, factor in [("low", SINUSOIDAL_AMPLITUDE_LOW), ("high", SINUSOIDAL_AMPLITUDE_HIGH)]:
            seed = RANDOM_SEED + i * 100 + (2 if severity == "low" else 3)
            acc_corr, gyr_corr, params = add_sinusoidal_contamination(
                w["accel"], w["gyro"], factor, seed
            )
            
            pe_corr = PhysicsEngine()
            corr_cert = certify_window(pe_corr, acc_corr, gyr_corr, w["gyro_complete"], w["timestamps"])
            
            corruption_results[f"sinusoidal_{severity}"].append({
                "subject_id": subject_id,
                "activity_label": activity_label,
                "original_tier": w["original_tier"],
                "original_score": w["original_score"],
                "corrupted_tier": corr_cert["tier"],
                "corrupted_score": corr_cert["score"],
                "score_diff": w["original_score"] - corr_cert["score"],
                "original_laws_failed": w["original_laws_failed"],
                "corrupted_laws_failed": corr_cert["laws_failed"],
                "new_laws_failed": list(set(corr_cert["laws_failed"]) - set(w["original_laws_failed"])),
                "corruption_params": params,
            })
        
        # Corruption C: Axis gain (2.0 and 5.0, rotate across axes)
        for gain in GAIN_FACTORS:
            for sensor_type in ["accel", "gyro"]:
                for axis_idx in range(3):
                    seed = RANDOM_SEED + i * 1000 + int(gain * 10) + (axis_idx if sensor_type == "accel" else 10 + axis_idx)
                    acc_corr, gyr_corr, params = apply_axis_gain(
                        w["accel"], w["gyro"], gain, axis_idx, sensor_type
                    )
                    
                    pe_corr = PhysicsEngine()
                    corr_cert = certify_window(pe_corr, acc_corr, gyr_corr, w["gyro_complete"], w["timestamps"])
                    
                    corruption_key = f"axis_gain_{gain}_{sensor_type}_ax{axis_idx}"
                    corruption_results[corruption_key].append({
                        "subject_id": subject_id,
                        "activity_label": activity_label,
                        "original_tier": w["original_tier"],
                        "original_score": w["original_score"],
                        "corrupted_tier": corr_cert["tier"],
                        "corrupted_score": corr_cert["score"],
                        "score_diff": w["original_score"] - corr_cert["score"],
                        "original_laws_failed": w["original_laws_failed"],
                        "corrupted_laws_failed": corr_cert["laws_failed"],
                        "new_laws_failed": list(set(corr_cert["laws_failed"]) - set(w["original_laws_failed"])),
                        "corruption_params": params,
                    })
        
        # Corruption D: Sensor freeze (25% and 50%)
        for freeze_frac in FREEZE_FRACTIONS:
            seed = RANDOM_SEED + i * 100 + (4 if freeze_frac == 0.25 else 5)
            acc_corr, gyr_corr, params = apply_sensor_freeze(
                w["accel"], w["gyro"], freeze_frac, seed, activity_label
            )
            
            pe_corr = PhysicsEngine()
            corr_cert = certify_window(pe_corr, acc_corr, gyr_corr, w["gyro_complete"], w["timestamps"])
            
            corruption_key = f"sensor_freeze_{int(freeze_frac*100)}pct"
            corruption_results[corruption_key].append({
                "subject_id": subject_id,
                "activity_label": activity_label,
                "original_tier": w["original_tier"],
                "original_score": w["original_score"],
                "corrupted_tier": corr_cert["tier"],
                "corrupted_score": corr_cert["score"],
                "score_diff": w["original_score"] - corr_cert["score"],
                "original_laws_failed": w["original_laws_failed"],
                "corrupted_laws_failed": corr_cert["laws_failed"],
                "new_laws_failed": list(set(corr_cert["laws_failed"]) - set(w["original_laws_failed"])),
                "corruption_params": params,
            })
        
        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(all_windows)} windows")
    
    print(f"  Processed all {len(all_windows)} windows")
    
    # Verify sham controls
    print("\nVerifying sham controls...")
    tier_matches = sum(1 for r in sham_results if r["tier_match"])
    score_matches = sum(1 for r in sham_results if r["score_match"])
    print(f"  Tier matches: {tier_matches}/{len(sham_results)} ({tier_matches/len(sham_results)*100:.1f}%)")
    print(f"  Score matches: {score_matches}/{len(sham_results)} ({score_matches/len(sham_results)*100:.1f}%)")
    
    if tier_matches < len(sham_results) * 0.99:
        print("  WARNING: Sham control tier mismatch rate > 1%")
    if score_matches < len(sham_results) * 0.99:
        print("  WARNING: Sham control score mismatch rate > 1%")
    
    # Analyze corruption results
    print("\n" + "=" * 70)
    print("Corruption Analysis")
    print("=" * 70)
    
    analysis_results = {}
    
    for corruption_key, results in corruption_results.items():
        if len(results) == 0:
            continue
        
        # Compute statistics
        score_diffs = [r["score_diff"] for r in results]
        score_decreased = sum(1 for d in score_diffs if d > 0)
        score_increased = sum(1 for d in score_diffs if d < 0)
        score_unchanged = sum(1 for d in score_diffs if abs(d) < 0.01)
        
        # New failed laws
        new_laws_count = sum(1 for r in results if len(r["new_laws_failed"]) > 0)
        
        # Tier degradation (only count if original was not REJECTED)
        tier_degraded = 0
        tier_unchanged = 0
        tier_improved = 0
        
        for r in results:
            orig_tier = r["original_tier"]
            corr_tier = r["corrupted_tier"]
            
            if orig_tier == "REJECTED":
                continue  # Don't count already-rejected windows
            
            # Define tier ordering
            tier_order = {"GOLD": 4, "SILVER": 3, "BRONZE": 2, "REJECTED": 1, "UNVERIFIED": 0}
            orig_rank = tier_order.get(orig_tier, 0)
            corr_rank = tier_order.get(corr_tier, 0)
            
            if corr_rank < orig_rank:
                tier_degraded += 1
            elif corr_rank > orig_rank:
                tier_improved += 1
            else:
                tier_unchanged += 1
        
        # Most frequently introduced law failures
        new_laws_counter = Counter()
        for r in results:
            for law in r["new_laws_failed"]:
                new_laws_counter[law] += 1
        
        top_new_laws = new_laws_counter.most_common(5)
        
        analysis_results[corruption_key] = {
            "n_pairs": len(results),
            "mean_score_diff": float(np.mean(score_diffs)),
            "std_score_diff": float(np.std(score_diffs)),
            "median_score_diff": float(np.median(score_diffs)),
            "score_decreased_pct": float(score_decreased / len(results) * 100),
            "score_increased_pct": float(score_increased / len(results) * 100),
            "score_unchanged_pct": float(score_unchanged / len(results) * 100),
            "new_laws_pct": float(new_laws_count / len(results) * 100),
            "tier_degraded_pct": float(tier_degraded / len(results) * 100) if len(results) > 0 else 0,
            "tier_unchanged_pct": float(tier_unchanged / len(results) * 100) if len(results) > 0 else 0,
            "tier_improved_pct": float(tier_improved / len(results) * 100) if len(results) > 0 else 0,
            "top_new_laws": top_new_laws,
        }
        
        print(f"\n{corruption_key}:")
        print(f"  Pairs: {len(results)}")
        print(f"  Mean score diff: {analysis_results[corruption_key]['mean_score_diff']:.2f} ± {analysis_results[corruption_key]['std_score_diff']:.2f}")
        print(f"  Score decreased: {analysis_results[corruption_key]['score_decreased_pct']:.1f}%")
        print(f"  New laws: {analysis_results[corruption_key]['new_laws_pct']:.1f}%")
        print(f"  Tier degraded: {analysis_results[corruption_key]['tier_degraded_pct']:.1f}%")
        if top_new_laws:
            print(f"  Top new laws: {top_new_laws[:3]}")
    
    # Subject-level analysis
    print("\n" + "=" * 70)
    print("Subject-Level Analysis")
    print("=" * 70)
    
    subject_analysis = {}
    for corruption_key, results in corruption_results.items():
        if len(results) == 0:
            continue
        
        subject_stats = defaultdict(list)
        for r in results:
            subject_stats[r["subject_id"]].append(r["score_diff"])
        
        subject_means = {s: float(np.mean(diffs)) for s, diffs in subject_stats.items()}
        subject_analysis[corruption_key] = {
            "subject_means": subject_means,
            "overall_mean": float(np.mean([r["score_diff"] for r in results])),
            "subject_std": float(np.std(list(subject_means.values()))),
        }
        
        print(f"\n{corruption_key}:")
        for subject, mean_diff in sorted(subject_means.items()):
            print(f"  {subject}: {mean_diff:.2f}")
    
    # Activity-level analysis
    print("\n" + "=" * 70)
    print("Activity-Level Analysis")
    print("=" * 70)
    
    activity_analysis = {}
    for corruption_key, results in corruption_results.items():
        if len(results) == 0:
            continue
        
        activity_stats = defaultdict(list)
        for r in results:
            activity_stats[r["activity_label"]].append(r["score_diff"])
        
        activity_means = {ACTIVITY_NAMES.get(a, str(a)): float(np.mean(diffs)) for a, diffs in activity_stats.items()}
        activity_analysis[corruption_key] = {
            "activity_means": activity_means,
            "overall_mean": float(np.mean([r["score_diff"] for r in results])),
        }
        
        print(f"\n{corruption_key}:")
        for activity, mean_diff in sorted(activity_means.items()):
            print(f"  {activity}: {mean_diff:.2f}")
    
    # Save results
    print("\n" + "=" * 70)
    print("Saving Results")
    print("=" * 70)
    
    output = {
        "experiment": "PAMAP2_S2S_Corruption_Detection_v1.8.0",
        "version": "1.8.0",
        "commit": "bafb53f1e9096d88345bce4a7ae093c98abb9c51",
        "config": {
            "window_size": WIN,
            "sampling_rate": HZ,
            "random_seed": RANDOM_SEED,
            "segment": "hand",
            "accel_columns": COL_HAND_ACCEL,
            "gyro_columns": COL_HAND_GYRO,
            "corruption_parameters": {
                "noise_moderate_factor": NOISE_MODERATE_FACTOR,
                "noise_severe_factor": NOISE_SEVERE_FACTOR,
                "sinusoidal_freq_hz": SINUSOIDAL_FREQ_HZ,
                "sinusoidal_amplitude_low": SINUSOIDAL_AMPLITUDE_LOW,
                "sinusoidal_amplitude_high": SINUSOIDAL_AMPLITUDE_HIGH,
                "gain_factors": GAIN_FACTORS,
                "freeze_fractions": FREEZE_FRACTIONS,
            },
        },
        "dataset": {
            "data_dir": DATA_DIR,
            "n_subjects": len(subjects) if 'subjects' in locals() else len(subject_stats),
            "subjects": list(subject_stats.keys()),
            "subject_stats": subject_stats,
            "total_windows": len(all_windows),
        },
        "baseline": {
            "tier_distribution": dict(tier_counts),
            "total_windows": len(all_windows),
        },
        "sham_controls": {
            "n_sham": len(sham_results),
            "tier_matches": tier_matches,
            "score_matches": score_matches,
            "tier_match_rate": float(tier_matches / len(sham_results)),
            "score_match_rate": float(score_matches / len(sham_results)),
        },
        "corruption_analysis": analysis_results,
        "subject_analysis": subject_analysis,
        "activity_analysis": activity_analysis,
        "raw_results": {
            "corruption_results": {k: v for k, v in corruption_results.items()},
            "sham_results": sham_results,
        },
    }
    
    results_path = os.path.join(OUTPUT_DIR, "results_pamap2_corruption_detection_v180.json")
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"Saved results to: {results_path}")
    
    print("\n" + "=" * 70)
    print("Experiment Complete")
    print("=" * 70)


if __name__ == "__main__":
    main()
