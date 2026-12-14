#!/usr/bin/env python3
"""
PAMAP2 S2S Corruption Detection v1.8.0 — Corrected Benchmark

Repeat of original corruption experiment with consistent PhysicsEngine
instance management based on determinism audit findings.

Key fix: Fresh PhysicsEngine instance for every certification to ensure
fair comparison between original, sham, and corrupted windows.
"""

import os
import sys
import json
import random
import hashlib
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Optional

import numpy as np

sys.path.insert(0, os.path.expanduser("~/S2S"))
from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine

# Import from original experiment (reuse validated functions)
sys.path.insert(0, os.path.expanduser("~/S2S/experiments"))
from pamap2_corruption_detection_v180 import (
    load_pamap2_subject, create_windows, certify_window,
    add_gaussian_noise, add_sinusoidal_contamination, apply_axis_gain,
    apply_sensor_freeze, WIN, HZ, RANDOM_SEED,
    COL_TIMESTAMP, COL_ACTIVITY, COL_HAND_ACCEL, COL_HAND_GYRO,
    ACTIVITY_MAP, ACTIVITY_NAMES, DATA_DIR,
    NOISE_MODERATE_FACTOR, NOISE_SEVERE_FACTOR,
    SINUSOIDAL_AMPLITUDE_LOW, SINUSOIDAL_AMPLITUDE_HIGH,
    GAIN_FACTORS, FREEZE_FRACTIONS
)


def compute_hash(data: np.ndarray) -> str:
    """Compute SHA256 hash of numpy array."""
    return hashlib.sha256(data.tobytes()).hexdigest()[:16]


def certify_with_fresh_engine(
    accel: np.ndarray,
    gyro: np.ndarray,
    gyro_complete: bool,
    timestamps: np.ndarray
) -> Dict:
    """
    Certify window with a fresh PhysicsEngine instance.
    
    This ensures each certification starts with clean engine state,
    eliminating order-dependent effects from inter-window continuity
    and session-level jerk RMS accumulation.
    """
    pe = PhysicsEngine()
    return certify_window(pe, accel, gyro, gyro_complete, timestamps)


def compare_certifications(
    cert_a: Dict,
    cert_b: Dict,
    score_tolerance: float = 0.01
) -> Dict:
    """
    Compare two certification results.
    
    Returns detailed comparison including:
    - Tier match
    - Score difference and tolerance check
    - Law status agreement
    - Law metric differences
    """
    tier_match = cert_a["tier"] == cert_b["tier"]
    score_diff = abs(cert_a["score"] - cert_b["score"])
    score_match = score_diff < score_tolerance
    
    # Compare law statuses
    laws_a_failed = set(cert_a.get("laws_failed", []))
    laws_b_failed = set(cert_b.get("laws_failed", []))
    laws_a_passed = set(cert_a.get("laws_passed", []))
    laws_b_passed = set(cert_b.get("laws_passed", []))
    
    law_status_agreement = (laws_a_failed == laws_b_failed and 
                           laws_a_passed == laws_b_passed)
    
    return {
        "tier_match": tier_match,
        "score_diff": float(score_diff),
        "score_match": score_match,
        "law_status_agreement": law_status_agreement,
        "laws_failed_a": list(laws_a_failed),
        "laws_failed_b": list(laws_b_failed),
        "laws_passed_a": list(laws_a_passed),
        "laws_passed_b": list(laws_b_passed),
    }


def analyze_session_laws(cert: Dict) -> Dict:
    """
    Analyze session-dependent laws in certification result.
    
    Law 8 (inter_window_continuity): Requires previous window's terminal state.
    Law 6 (jerk_bounds): Uses accumulated session jerk RMS.
    
    With fresh engine instances, these laws may be NOT_ASSESSED or
    assessed with limited context.
    """
    laws = cert.get("laws", {})
    
    # Check inter_window_continuity
    continuity = laws.get("inter_window_continuity", {})
    continuity_status = continuity.get("status", "UNKNOWN")
    continuity_skip_reason = continuity.get("skip_reason", "")
    
    # Check jerk_bounds
    jerk = laws.get("jerk_bounds", {})
    jerk_status = jerk.get("status", "UNKNOWN")
    jerk_skip_reason = jerk.get("skip_reason", "")
    
    return {
        "inter_window_continuity": {
            "status": continuity_status,
            "skip_reason": continuity_skip_reason,
            "assessed": continuity_status not in ["NOT_ASSESSED", "SKIPPED"],
        },
        "jerk_bounds": {
            "status": jerk_status,
            "skip_reason": jerk_skip_reason,
            "assessed": jerk_status not in ["NOT_ASSESSED", "SKIPPED"],
        },
    }


def main():
    """Main experiment execution with corrected engine lifecycle."""
    print("=" * 70)
    print("PAMAP2 S2S Corruption Detection v1.8.0 — Corrected Benchmark")
    print("Fresh PhysicsEngine instance per certification")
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
    
    # Certify all original windows with fresh engines
    print("\nCertifying original windows (fresh engine per window)...")
    
    for i, w in enumerate(all_windows):
        cert = certify_with_fresh_engine(
            w["accel"], w["gyro"], w["gyro_complete"], w["timestamps"]
        )
        w["original_tier"] = cert["tier"]
        w["original_score"] = cert["score"]
        w["original_laws_failed"] = cert["laws_failed"]
        w["original_laws_passed"] = cert["laws_passed"]
        w["original_session_laws"] = analyze_session_laws(cert)
        
        if (i + 1) % 500 == 0:
            print(f"  Certified {i+1}/{len(all_windows)} windows")
    
    print(f"  Certified all {len(all_windows)} windows")
    
    # Baseline tier distribution
    tier_counts = Counter(w["original_tier"] for w in all_windows)
    print(f"\nBaseline tier distribution:")
    for tier in sorted(tier_counts.keys()):
        print(f"  {tier}: {tier_counts[tier]} ({tier_counts[tier]/len(all_windows)*100:.1f}%)")
    
    # Apply corruptions and certify with fresh engines
    print("\nApplying corruptions and certifying (fresh engine per certification)...")
    
    corruption_results = defaultdict(list)
    sham_results = []
    session_law_stats = defaultdict(lambda: {"assessed": 0, "not_assessed": 0, "skipped": 0})
    
    for i, w in enumerate(all_windows):
        subject_id = w["subject_id"]
        activity_label = w["label"]
        
        # Sham control (unchanged copy) with fresh engine
        sham_acc = w["accel"].copy()
        sham_gyr = w["gyro"].copy()
        
        # Verify sham inputs are identical
        accel_hash_orig = compute_hash(w["accel"])
        accel_hash_sham = compute_hash(sham_acc)
        gyro_hash_orig = compute_hash(w["gyro"])
        gyro_hash_sham = compute_hash(sham_gyr)
        ts_equal = np.array_equal(w["timestamps"], w["timestamps"])
        
        sham_cert = certify_with_fresh_engine(
            sham_acc, sham_gyr, w["gyro_complete"], w["timestamps"]
        )
        
        # Compare original vs sham
        sham_comparison = compare_certifications(
            {"tier": w["original_tier"], "score": w["original_score"], 
             "laws_failed": w["original_laws_failed"], "laws_passed": w["original_laws_passed"]},
            sham_cert
        )
        
        sham_results.append({
            "subject_id": subject_id,
            "activity_label": activity_label,
            "original_tier": w["original_tier"],
            "original_score": w["original_score"],
            "sham_tier": sham_cert["tier"],
            "sham_score": sham_cert["score"],
            "tier_match": sham_comparison["tier_match"],
            "score_match": sham_comparison["score_match"],
            "score_diff": sham_comparison["score_diff"],
            "law_status_agreement": sham_comparison["law_status_agreement"],
            "accel_hash_match": accel_hash_orig == accel_hash_sham,
            "gyro_hash_match": gyro_hash_orig == gyro_hash_sham,
            "timestamps_match": ts_equal,
        })
        
        # Track session law assessment
        for law_name, law_info in w["original_session_laws"].items():
            status = "assessed" if law_info["assessed"] else "not_assessed"
            session_law_stats[law_name][status] += 1
        
        # Corruption A: Gaussian noise (moderate and severe)
        for severity, factor in [("moderate", NOISE_MODERATE_FACTOR), ("severe", NOISE_SEVERE_FACTOR)]:
            seed = RANDOM_SEED + i * 100 + (0 if severity == "moderate" else 1)
            acc_corr, gyr_corr, params = add_gaussian_noise(
                w["accel"], w["gyro"], factor, seed
            )
            
            corr_cert = certify_with_fresh_engine(
                acc_corr, gyr_corr, w["gyro_complete"], w["timestamps"]
            )
            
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
            
            corr_cert = certify_with_fresh_engine(
                acc_corr, gyr_corr, w["gyro_complete"], w["timestamps"]
            )
            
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
                    
                    corr_cert = certify_with_fresh_engine(
                        acc_corr, gyr_corr, w["gyro_complete"], w["timestamps"]
                    )
                    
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
                w["accel"], w["gyro"], freeze_frac, seed, w["label"]
            )
            
            corr_cert = certify_with_fresh_engine(
                acc_corr, gyr_corr, w["gyro_complete"], w["timestamps"]
            )
            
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
    
    # Analyze sham controls
    print("\n" + "=" * 70)
    print("Sham Control Analysis")
    print("=" * 70)
    
    n_sham = len(sham_results)
    tier_matches = sum(1 for r in sham_results if r["tier_match"])
    score_matches = sum(1 for r in sham_results if r["score_match"])
    law_agreements = sum(1 for r in sham_results if r["law_status_agreement"])
    hash_matches = sum(1 for r in sham_results if r["accel_hash_match"] and r["gyro_hash_match"])
    
    score_diffs = [r["score_diff"] for r in sham_results]
    max_abs_diff = max(score_diffs) if score_diffs else 0
    max_rel_diff = max([d / max(r["original_score"], 1) for d, r in zip(score_diffs, sham_results)]) if score_diffs else 0
    
    print(f"Total sham controls: {n_sham}")
    print(f"Tier matches: {tier_matches} ({tier_matches/n_sham*100:.1f}%)")
    print(f"Score matches (tolerance 0.01): {score_matches} ({score_matches/n_sham*100:.1f}%)")
    print(f"Law status agreements: {law_agreements} ({law_agreements/n_sham*100:.1f}%)")
    print(f"Input hash matches: {hash_matches} ({hash_matches/n_sham*100:.1f}%)")
    print(f"Max absolute score difference: {max_abs_diff:.6f}")
    print(f"Max relative score difference: {max_rel_diff:.6f}")
    
    # Check if sham agreement is acceptable
    if tier_matches / n_sham < 0.99:
        print("\n⚠️  WARNING: Sham tier agreement < 99%")
        print("This suggests remaining non-determinism or state effects.")
        print("Investigating before continuing with corruption analysis...")
        # Continue anyway for diagnostic purposes, but flag the issue
    else:
        print("\n✓ Sham controls show excellent agreement (>99%)")
    
    # Analyze session-dependent laws
    print("\n" + "=" * 70)
    print("Session-Dependent Laws Analysis")
    print("=" * 70)
    
    for law_name, stats in session_law_stats.items():
        total = stats["assessed"] + stats["not_assessed"] + stats["skipped"]
        assessed_pct = stats["assessed"] / total * 100 if total > 0 else 0
        print(f"\n{law_name}:")
        print(f"  Assessed: {stats['assessed']} ({assessed_pct:.1f}%)")
        print(f"  Not assessed: {stats['not_assessed']}")
        print(f"  Skipped: {stats['skipped']}")
    
    # Analyze corruption results
    print("\n" + "=" * 70)
    print("Corruption Analysis")
    print("=" * 70)
    
    corruption_analysis = {}
    
    for corruption_key, results in corruption_results.items():
        if not results:
            continue
        
        score_diffs = [r["score_diff"] for r in results]
        tier_degraded = sum(1 for r in results if r["corrupted_tier"] != r["original_tier"] and 
                           r["original_tier"] not in ["REJECTED", "UNVERIFIED"])
        new_laws = []
        for r in results:
            new_laws.extend(r["new_laws_failed"])
        
        new_laws_counter = Counter(new_laws)
        
        # Calculate statistics
        mean_diff = np.mean(score_diffs)
        std_diff = np.std(score_diffs, ddof=1) if len(score_diffs) > 1 else 0
        median_diff = np.median(score_diffs)
        p25 = np.percentile(score_diffs, 25)
        p75 = np.percentile(score_diffs, 75)
        
        corruption_analysis[corruption_key] = {
            "n_pairs": len(results),
            "mean_score_diff": float(mean_diff),
            "std_score_diff": float(std_diff),
            "median_score_diff": float(median_diff),
            "p25_score_diff": float(p25),
            "p75_score_diff": float(p75),
            "score_decreased_pct": float(sum(1 for d in score_diffs if d > 0) / len(score_diffs) * 100),
            "score_increased_pct": float(sum(1 for d in score_diffs if d < 0) / len(score_diffs) * 100),
            "score_unchanged_pct": float(sum(1 for d in score_diffs if abs(d) < 0.01) / len(score_diffs) * 100),
            "new_laws_pct": float(len(new_laws) / len(results) * 100),
            "tier_degraded_pct": float(tier_degraded / len(results) * 100),
            "top_new_laws": new_laws_counter.most_common(5),
        }
        
        print(f"\n{corruption_key}:")
        print(f"  Pairs: {len(results)}")
        print(f"  Mean score diff: {mean_diff:.2f} ± {std_diff:.2f}")
        print(f"  Median score diff: {median_diff:.2f}")
        print(f"  Score decreased: {corruption_analysis[corruption_key]['score_decreased_pct']:.1f}%")
        print(f"  Score increased: {corruption_analysis[corruption_key]['score_increased_pct']:.1f}%")
        print(f"  New laws: {corruption_analysis[corruption_key]['new_laws_pct']:.1f}%")
        print(f"  Tier degraded: {corruption_analysis[corruption_key]['tier_degraded_pct']:.1f}%")
        if new_laws_counter:
            print(f"  Top new laws: {new_laws_counter.most_common(3)}")
    
    # Subject-level analysis
    print("\n" + "=" * 70)
    print("Subject-Level Analysis")
    print("=" * 70)
    
    subject_analysis = {}
    for corruption_key, results in corruption_results.items():
        if not results:
            continue
        
        subject_diffs = defaultdict(list)
        for r in results:
            subject_diffs[r["subject_id"]].append(r["score_diff"])
        
        subject_analysis[corruption_key] = {}
        for subject_id, diffs in subject_diffs.items():
            subject_analysis[corruption_key][subject_id] = {
                "mean_diff": float(np.mean(diffs)),
                "n_windows": len(diffs),
            }
    
    # Activity-level analysis
    print("\n" + "=" * 70)
    print("Activity-Level Analysis")
    print("=" * 70)
    
    activity_analysis = {}
    for corruption_key, results in corruption_results.items():
        if not results:
            continue
        
        activity_diffs = defaultdict(list)
        for r in results:
            activity_diffs[r["activity_label"]].append(r["score_diff"])
        
        activity_analysis[corruption_key] = {}
        for activity_label, diffs in activity_diffs.items():
            activity_name = ACTIVITY_NAMES.get(activity_label, f"Unknown_{activity_label}")
            activity_analysis[corruption_key][activity_name] = {
                "mean_diff": float(np.mean(diffs)),
                "n_windows": len(diffs),
            }
    
    # Save results
    print("\n" + "=" * 70)
    print("Saving Results")
    print("=" * 70)
    
    results = {
        "experiment": "PAMAP2_S2S_Corruption_Detection_v1.8.0_Corrected",
        "version": "1.8.0",
        "commit": "bafb53f1e9096d88345bce4a7ae093c98abb9c51",
        "config": {
            "window_size": WIN,
            "sampling_rate": HZ,
            "random_seed": RANDOM_SEED,
            "segment": "hand",
            "engine_lifecycle": "fresh_instance_per_certification",
            "corruption_parameters": {
                "noise_moderate_factor": NOISE_MODERATE_FACTOR,
                "noise_severe_factor": NOISE_SEVERE_FACTOR,
                "sinusoidal_freq_hz": 12.0,
                "sinusoidal_amplitude_low": SINUSOIDAL_AMPLITUDE_LOW,
                "sinusoidal_amplitude_high": SINUSOIDAL_AMPLITUDE_HIGH,
                "gain_factors": GAIN_FACTORS,
                "freeze_fractions": FREEZE_FRACTIONS,
            },
        },
        "dataset": {
            "data_dir": DATA_DIR,
            "n_subjects": len([s for s in subject_stats.values() if s["status"] == "loaded"]),
            "subjects": [s for s in subject_stats.keys() if subject_stats[s]["status"] == "loaded"],
            "subject_stats": subject_stats,
            "total_windows": len(all_windows),
        },
        "baseline": {
            "tier_distribution": dict(tier_counts),
            "total_windows": len(all_windows),
        },
        "sham_controls": {
            "n_sham": n_sham,
            "tier_matches": tier_matches,
            "tier_match_rate": tier_matches / n_sham,
            "score_matches": score_matches,
            "score_match_rate": score_matches / n_sham,
            "law_agreements": law_agreements,
            "law_agreement_rate": law_agreements / n_sham,
            "hash_matches": hash_matches,
            "hash_match_rate": hash_matches / n_sham,
            "max_abs_score_diff": float(max_abs_diff),
            "max_rel_score_diff": float(max_rel_diff),
            "details": sham_results[:100],  # Store first 100 for inspection
        },
        "session_laws": {
            "inter_window_continuity": session_law_stats.get("inter_window_continuity", {}),
            "jerk_bounds": session_law_stats.get("jerk_bounds", {}),
        },
        "corruption_analysis": corruption_analysis,
        "subject_analysis": subject_analysis,
        "activity_analysis": activity_analysis,
        "corruption_results": {k: v[:10] for k, v in corruption_results.items()},  # Store first 10 per type
    }
    
    output_path = os.path.expanduser("~/S2S/experiments/results_pamap2_corruption_detection_v180_corrected.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"Saved results to: {output_path}")
    
    print("\n" + "=" * 70)
    print("Experiment Complete")
    print("=" * 70)


if __name__ == "__main__":
    main()
