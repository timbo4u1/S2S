#!/usr/bin/env python3
"""
PAT PAMAP2 v1.8.0 — Corrected Physical Action Tokenizer Experiment

Uses hand IMU (dominant wrist) with correct PAMAP2 column mapping.
Tests whether S2S physical certification metadata improves calibration
of action-class probability distributions on unseen subjects.

Key corrections from v1.7.9 experiment:
- Hand IMU instead of chest IMU
- Correct column indices (4-6 accel, 10-12 gyro)
- Accel already in m/s² (no 9.81 multiplication)
- No NaN replacement with zeros
- Original source timestamps preserved
- Leave-one-subject-out evaluation
- No LAW_CONSTRAINTS logit adjustments
- Proper temperature scaling calibration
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
EPOCHS = 60
N_CLASSES = 8
MIN_TIER_SAMPLES = 50
RANDOM_SEED = 42

# PAMAP2 column mapping (zero-based Python indices)
COL_TIMESTAMP = 0
COL_ACTIVITY = 1
COL_HAND_ACCEL = [4, 5, 6]  # ±16g, already in m/s²
COL_HAND_GYRO = [10, 11, 12]  # rad/s

# Activity mapping (preserved from previous experiment)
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


def load_pamap2_subject(path: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Load PAMAP2 subject file with correct hand IMU mapping.
    
    Handles variable column counts by filtering malformed rows.
    
    Returns:
        timestamps: Original timestamps in nanoseconds
        accel: Hand accelerometer data (m/s²)
        gyro: Hand gyroscope data (rad/s)
        labels: Activity labels
    """
    try:
        # Read file line by line to handle variable column counts
        valid_rows = []
        with open(path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 54:  # Only accept rows with exactly 54 columns
                    try:
                        row = [float(x) for x in parts]
                        valid_rows.append(row)
                    except ValueError:
                        continue  # Skip rows with non-numeric values
        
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


def validate_sensor_ranges(accel: np.ndarray, gyro: np.ndarray) -> bool:
    """
    Validate sensor data ranges are physically plausible.
    
    PAMAP2 hand IMU:
    - Accel: ±16g range, should be roughly -157 to +157 m/s² (including gravity)
    - Gyro: typical range ±2000 deg/s = ±34.9 rad/s
    """
    # Check for reasonable ranges (allow some margin)
    accel_min, accel_max = np.nanmin(accel), np.nanmax(accel)
    gyro_min, gyro_max = np.nanmin(gyro), np.nanmax(gyro)
    
    # Accel should be within ±200 m/s² (generous bound for ±16g = ±157 m/s²)
    if accel_min < -200 or accel_max > 200:
        print(f"  WARNING: Accel range [{accel_min:.1f}, {accel_max:.1f}] m/s² seems unusual")
        return False
    
    # Gyro should be within ±50 rad/s (generous bound for ±2000 deg/s)
    if gyro_min < -50 or gyro_max > 50:
        print(f"  WARNING: Gyro range [{gyro_min:.1f}, {gyro_max:.1f}] rad/s seems unusual")
        return False
    
    return True


def create_windows(
    timestamps: np.ndarray,
    accel: np.ndarray,
    gyro: np.ndarray,
    labels: np.ndarray,
    subject_id: str
) -> List[Dict]:
    """
    Create 256-sample non-overlapping windows with strict validation.
    
    Requirements:
    - At least 80% of samples belong to same supported activity
    - Valid timestamps
    - Complete finite accelerometer data
    - Complete finite gyroscope data for primary classifier
    - Chronological processing
    - No NaN replacement
    """
    windows = []
    n_samples = len(accel)
    
    for start in range(0, n_samples - WIN + 1, WIN):
        end = start + WIN
        
        # Check activity label consistency (use middle sample)
        mid_idx = start + WIN // 2
        mid_label = int(labels[mid_idx]) if not np.isnan(labels[mid_idx]) else -1
        
        if mid_label not in ACTIVITY_MAP:
            continue
        
        # Check that at least 80% of window has same activity
        window_labels = labels[start:end]
        valid_labels = window_labels[~np.isnan(window_labels)]
        if len(valid_labels) == 0:
            continue
        
        # Count how many samples have the same mapped activity
        mapped_labels = [ACTIVITY_MAP.get(int(l), -1) for l in valid_labels if int(l) in ACTIVITY_MAP]
        if len(mapped_labels) == 0:
            continue
        
        # Check if at least 80% match the middle label's activity
        target_activity = ACTIVITY_MAP[mid_label]
        matching = sum(1 for l in mapped_labels if l == target_activity)
        if matching / len(mapped_labels) < 0.8:
            continue
        
        # Extract window data
        acc_win = accel[start:end]
        gyr_win = gyro[start:end]
        ts_win = timestamps[start:end]
        
        # Check for complete finite accelerometer data
        if not np.all(np.isfinite(acc_win)):
            continue
        
        # Check for complete finite gyroscope data
        gyro_complete = np.all(np.isfinite(gyr_win))
        
        # Check timestamps are valid and increasing
        if not np.all(np.isfinite(ts_win)):
            continue
        if not np.all(np.diff(ts_win) > 0):
            continue
        
        windows.append({
            "subject_id": subject_id,
            "start_idx": start,
            "end_idx": end,
            "timestamps": ts_win,
            "accel": acc_win,
            "gyro": gyr_win,
            "gyro_complete": gyro_complete,
            "label": target_activity,
            "label_name": ACTIVITY_NAMES[target_activity],
        })
    
    return windows


def featurize(acc_win: np.ndarray, gyro_win: np.ndarray) -> np.ndarray:
    """
    Extract 18 features from hand IMU window.
    
    Features per axis (3 axes × 2 sensors = 6 axes):
    - Mean
    - Standard deviation
    - Range (max - min)
    
    Total: 6 axes × 3 features = 18 features
    """
    feats = []
    
    # Acceleration features (3 axes)
    for ax in range(3):
        col = acc_win[:, ax]
        feats.extend([
            np.mean(col),
            np.std(col),
            np.max(col) - np.min(col),
        ])
    
    # Gyroscope features (3 axes)
    for ax in range(3):
        col = gyro_win[:, ax]
        feats.extend([
            np.mean(col),
            np.std(col),
            np.max(col) - np.min(col),
        ])
    
    return np.array(feats, dtype=np.float32)


def certify_window(
    pe: PhysicsEngine,
    acc_win: np.ndarray,
    gyro_win: np.ndarray,
    gyro_complete: bool,
    timestamps: np.ndarray
) -> Dict:
    """
    Certify a single window with S2S PhysicsEngine.
    
    Returns certification metadata including tier, score, and law failures.
    """
    # Prepare IMU data
    imu_raw = {
        "timestamps_ns": timestamps.astype(np.int64).tolist(),
        "accel": acc_win.tolist(),
    }
    
    # Only include gyro if complete and finite
    if gyro_complete and np.all(np.isfinite(gyro_win)):
        imu_raw["gyro"] = gyro_win.tolist()
    
    # Certify with hand segment
    result = pe.certify(imu_raw, segment="hand")
    
    return {
        "tier": result.get("tier", "UNVERIFIED"),
        "score": result.get("physical_law_score", 0),
        "laws_failed": result.get("laws_failed", []),
        "status": result.get("status", "UNKNOWN"),
    }


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute softmax with temperature scaling."""
    logits = np.array(logits, dtype=np.float64) / temperature
    logits -= np.max(logits)  # Numerical stability
    exp_logits = np.exp(logits)
    return exp_logits / np.sum(exp_logits)


def compute_entropy(probs: np.ndarray) -> float:
    """Compute Shannon entropy of probability distribution."""
    probs = np.array(probs, dtype=np.float64) + 1e-12
    probs /= np.sum(probs)
    return float(-np.sum(probs * np.log(probs)))


def compute_nll(probs: np.ndarray, label: int) -> float:
    """Compute negative log-likelihood for a single sample."""
    return float(-np.log(probs[label] + 1e-12))


def compute_brier_score(probs: np.ndarray, label: int, n_classes: int) -> float:
    """Compute multiclass Brier score."""
    one_hot = np.zeros(n_classes)
    one_hot[label] = 1.0
    return float(np.sum((probs - one_hot) ** 2))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """
    Compute Expected Calibration Error (ECE) with equal-width bins.
    """
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)
    
    # Create bins
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    
    for i in range(n_bins):
        bin_mask = (confidences >= bin_edges[i]) & (confidences < bin_edges[i + 1])
        if np.sum(bin_mask) > 0:
            bin_acc = np.mean(accuracies[bin_mask])
            bin_conf = np.mean(confidences[bin_mask])
            ece += np.sum(bin_mask) / len(labels) * abs(bin_acc - bin_conf)
    
    return float(ece)


def fit_temperature(logits: np.ndarray, labels: np.ndarray, 
                   min_temp: float = 0.1, max_temp: float = 10.0) -> float:
    """
    Fit temperature parameter by minimizing negative log-likelihood.
    Uses grid search for simplicity and robustness.
    """
    best_temp = 1.0
    best_nll = float('inf')
    
    # Grid search over temperature values
    for temp in np.linspace(min_temp, max_temp, 100):
        total_nll = 0.0
        for i in range(len(labels)):
            probs = softmax(logits[i], temp)
            total_nll += compute_nll(probs, labels[i])
        
        avg_nll = total_nll / len(labels)
        if avg_nll < best_nll:
            best_nll = avg_nll
            best_temp = temp
    
    return float(best_temp)


def fit_tier_temperatures(
    logits: np.ndarray,
    labels: np.ndarray,
    tiers: List[str],
    global_temp: float,
    min_samples: int = MIN_TIER_SAMPLES
) -> Dict[str, float]:
    """
    Fit temperature per tier, falling back to global temperature
    if insufficient samples.
    """
    tier_temps = {}
    unique_tiers = set(tiers)
    
    for tier in unique_tiers:
        tier_mask = np.array([t == tier for t in tiers])
        tier_count = np.sum(tier_mask)
        
        if tier_count >= min_samples:
            tier_logits = logits[tier_mask]
            tier_labels = labels[tier_mask]
            tier_temps[tier] = fit_temperature(tier_logits, tier_labels)
        else:
            tier_temps[tier] = global_temp
    
    return tier_temps


class MLP:
    """Simple MLP classifier with ReLU activation."""
    
    def __init__(self, n_input: int, n_hidden: int, n_output: int, lr: float = 0.005):
        self.lr = lr
        self.W1 = np.random.randn(n_hidden, n_input) * math.sqrt(2.0 / n_input)
        self.b1 = np.zeros(n_hidden)
        self.W2 = np.random.randn(n_output, n_hidden) * math.sqrt(2.0 / n_hidden)
        self.b2 = np.zeros(n_output)
    
    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = np.maximum(0, self.W1 @ x + self.b1)
        logits = self.W2 @ h + self.b2
        return h, logits
    
    def backward(self, x: np.ndarray, h: np.ndarray, probs: np.ndarray, target: np.ndarray):
        d = probs - target
        self.W2 -= self.lr * np.outer(d, h)
        self.b2 -= self.lr * d
        dh = (self.W2.T @ d) * (h > 0)
        self.W1 -= self.lr * np.outer(dh, x)
        self.b1 -= self.lr * dh


def train_mlp(X_train: np.ndarray, y_train: np.ndarray, 
              X_val: np.ndarray, y_val: np.ndarray,
              n_epochs: int = EPOCHS) -> MLP:
    """Train MLP classifier."""
    np.random.seed(RANDOM_SEED)
    model = MLP(X_train.shape[1], 128, N_CLASSES, lr=0.005)
    
    for epoch in range(n_epochs):
        # Shuffle training data
        perm = np.random.permutation(len(X_train))
        
        for i in perm:
            h, logits = model.forward(X_train[i])
            probs = softmax(logits, 1.0)
            target = np.zeros(N_CLASSES)
            target[y_train[i]] = 1.0
            model.backward(X_train[i], h, probs, target)
        
        if (epoch + 1) % 20 == 0:
            # Validation accuracy
            val_correct = 0
            for i in range(len(X_val)):
                _, logits = model.forward(X_val[i])
                pred = np.argmax(softmax(logits, 1.0))
                if pred == y_val[i]:
                    val_correct += 1
            val_acc = val_correct / len(X_val)
            print(f"    Epoch {epoch+1}/{n_epochs}  val_acc={val_acc:.3f}")
    
    return model


def evaluate_condition(
    model: MLP,
    X_test: np.ndarray,
    y_test: np.ndarray,
    condition: str,
    global_temp: Optional[float] = None,
    tier_temps: Optional[Dict[str, float]] = None,
    tiers: Optional[List[str]] = None
) -> Dict:
    """
    Evaluate a calibration condition on test data.
    
    Conditions:
    - A: Raw softmax (temperature=1.0)
    - B: Global temperature scaling
    - C: Tier-conditioned temperature scaling
    """
    all_probs = []
    all_preds = []
    all_entropies = []
    all_nlls = []
    all_briers = []
    
    # Per-tier metrics
    tier_metrics = defaultdict(lambda: {"correct": 0, "total": 0, "nll": [], "entropy": []})
    
    for i in range(len(X_test)):
        _, logits = model.forward(X_test[i])
        
        # Apply calibration based on condition
        if condition == "A":
            probs = softmax(logits, 1.0)
        elif condition == "B":
            probs = softmax(logits, global_temp if global_temp else 1.0)
        elif condition == "C":
            tier = tiers[i] if tiers else "UNKNOWN"
            temp = tier_temps.get(tier, global_temp if global_temp else 1.0)
            probs = softmax(logits, temp)
        else:
            probs = softmax(logits, 1.0)
        
        pred = np.argmax(probs)
        label = y_test[i]
        entropy = compute_entropy(probs)
        nll = compute_nll(probs, label)
        brier = compute_brier_score(probs, label, N_CLASSES)
        
        all_probs.append(probs)
        all_preds.append(pred)
        all_entropies.append(entropy)
        all_nlls.append(nll)
        all_briers.append(brier)
        
        # Per-tier metrics
        if tiers:
            tier = tiers[i]
            tier_metrics[tier]["total"] += 1
            if pred == label:
                tier_metrics[tier]["correct"] += 1
            tier_metrics[tier]["nll"].append(nll)
            tier_metrics[tier]["entropy"].append(entropy)
    
    # Compute aggregate metrics
    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    
    # Accuracy metrics
    top1_acc = np.mean(all_preds == y_test)
    
    # Macro-F1
    f1_scores = []
    for cls in range(N_CLASSES):
        tp = np.sum((all_preds == cls) & (y_test == cls))
        fp = np.sum((all_preds == cls) & (y_test != cls))
        fn = np.sum((all_preds != cls) & (y_test == cls))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        f1_scores.append(f1)
    macro_f1 = np.mean(f1_scores)
    
    # Balanced accuracy
    balanced_acc = np.mean([
        np.sum((all_preds == cls) & (y_test == cls)) / np.sum(y_test == cls)
        for cls in range(N_CLASSES)
        if np.sum(y_test == cls) > 0
    ])
    
    # NLL, Brier, ECE
    mean_nll = np.mean(all_nlls)
    mean_brier = np.mean(all_briers)
    ece = compute_ece(all_probs, y_test, n_bins=15)
    mean_entropy = np.mean(all_entropies)
    
    # Per-tier error rates and calibration
    tier_results = {}
    for tier, metrics in tier_metrics.items():
        if metrics["total"] > 0:
            error_rate = 1 - (metrics["correct"] / metrics["total"])
            mean_tier_nll = np.mean(metrics["nll"])
            mean_tier_entropy = np.mean(metrics["entropy"])
            tier_results[tier] = {
                "count": metrics["total"],
                "error_rate": float(error_rate),
                "mean_nll": float(mean_tier_nll),
                "mean_entropy": float(mean_tier_entropy),
            }
    
    # Confusion matrix
    confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    for pred, label in zip(all_preds, y_test):
        confusion[label, pred] += 1
    
    # Per-class support
    class_support = {ACTIVITY_NAMES[i]: int(np.sum(y_test == i)) for i in range(N_CLASSES)}
    
    return {
        "top1_accuracy": float(top1_acc),
        "macro_f1": float(macro_f1),
        "balanced_accuracy": float(balanced_acc),
        "nll": float(mean_nll),
        "brier_score": float(mean_brier),
        "ece": float(ece),
        "mean_entropy": float(mean_entropy),
        "tier_metrics": tier_results,
        "confusion_matrix": confusion.tolist(),
        "class_support": class_support,
        "n_samples": len(y_test),
    }


def main():
    """Main experiment execution."""
    print("=" * 70)
    print("PAT PAMAP2 v1.8.0 — Corrected Physical Action Tokenizer")
    print("Hand IMU, leave-one-subject-out, temperature calibration")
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
        
        # Validate sensor ranges
        if not validate_sensor_ranges(accel, gyro):
            print("RANGE WARNING")
        
        # Create windows
        windows = create_windows(timestamps, accel, gyro, labels, subject_id)
        
        # Count gyro completeness
        gyro_complete_count = sum(1 for w in windows if w["gyro_complete"])
        gyro_incomplete_count = len(windows) - gyro_complete_count
        
        print(f"{len(windows)} windows ({gyro_complete_count} with complete gyro, {gyro_incomplete_count} without)")
        
        all_windows.extend(windows)
        subject_stats[subject_id] = {
            "status": "loaded",
            "windows": len(windows),
            "gyro_complete": gyro_complete_count,
            "gyro_incomplete": gyro_incomplete_count,
        }
    
    print(f"\nTotal windows: {len(all_windows)}")
    
    # Check if we have enough data
    if len(all_windows) < 100:
        print("ERROR: Insufficient windows for experiment")
        return
    
    # Group windows by subject for leave-one-subject-out
    subject_windows = defaultdict(list)
    for w in all_windows:
        subject_windows[w["subject_id"]].append(w)
    
    subjects = sorted(subject_windows.keys())
    print(f"Subjects: {subjects}")
    print(f"Windows per subject: {[(s, len(subject_windows[s])) for s in subjects]}")
    
    # Leave-one-subject-out evaluation
    all_results = {"A": [], "B": [], "C": []}
    all_tokens = []
    fold_details = []
    
    print("\n" + "=" * 70)
    print("Leave-One-Subject-Out Evaluation")
    print("=" * 70)
    
    for test_subject in subjects:
        print(f"\n--- Test subject: {test_subject} ---")
        
        # Partition subjects
        other_subjects = [s for s in subjects if s != test_subject]
        
        # Deterministic assignment: use first 2 as calibration, rest as training
        # This is documented and reproducible
        if len(other_subjects) >= 3:
            cal_subjects = other_subjects[:2]
            train_subjects = other_subjects[2:]
        elif len(other_subjects) == 2:
            cal_subjects = other_subjects[:1]
            train_subjects = other_subjects[1:]
        else:
            cal_subjects = other_subjects
            train_subjects = []
        
        print(f"  Calibration subjects: {cal_subjects}")
        print(f"  Training subjects: {train_subjects}")
        print(f"  Test subject: {test_subject}")
        
        # Collect training, calibration, and test data
        train_data = []
        cal_data = []
        test_data = []
        
        for s in train_subjects:
            train_data.extend(subject_windows[s])
        for s in cal_subjects:
            cal_data.extend(subject_windows[s])
        test_data = subject_windows[test_subject]
        
        print(f"  Train windows: {len(train_data)}")
        print(f"  Calibration windows: {len(cal_data)}")
        print(f"  Test windows: {len(test_data)}")
        
        if len(train_data) == 0 or len(test_data) == 0:
            print("  SKIPPING: Insufficient data for this fold")
            continue
        
        # Extract features and labels
        X_train = np.array([featurize(w["accel"], w["gyro"]) for w in train_data])
        y_train = np.array([w["label"] for w in train_data])
        
        X_cal = np.array([featurize(w["accel"], w["gyro"]) for w in cal_data]) if cal_data else np.array([])
        y_cal = np.array([w["label"] for w in cal_data]) if cal_data else np.array([])
        
        X_test = np.array([featurize(w["accel"], w["gyro"]) for w in test_data])
        y_test = np.array([w["label"] for w in test_data])
        
        # Normalize features using training data only
        mu = X_train.mean(axis=0)
        sigma = X_train.std(axis=0) + 1e-8
        X_train_norm = (X_train - mu) / sigma
        X_cal_norm = (X_cal - mu) / sigma if len(X_cal) > 0 else np.array([])
        X_test_norm = (X_test - mu) / sigma
        
        # Train MLP
        print(f"  Training MLP ({X_train_norm.shape[1]} features → 128 → {N_CLASSES})...")
        model = train_mlp(X_train_norm, y_train, X_test_norm, y_test, n_epochs=EPOCHS)
        
        # Get logits for calibration and test
        cal_logits = []
        cal_labels = []
        cal_tiers = []
        
        if len(X_cal_norm) > 0:
            for i in range(len(X_cal_norm)):
                _, logits = model.forward(X_cal_norm[i])
                cal_logits.append(logits)
                cal_labels.append(y_cal[i])
                # Certify calibration window to get tier
                w = cal_data[i]
                cert = certify_window(
                    PhysicsEngine(),  # Fresh engine for each window
                    w["accel"], w["gyro"], w["gyro_complete"], w["timestamps"]
                )
                cal_tiers.append(cert["tier"])
            cal_logits = np.array(cal_logits)
            cal_labels = np.array(cal_labels)
        else:
            cal_logits = np.array([])
            cal_labels = np.array([])
            cal_tiers = []
        
        # Fit global temperature on calibration data
        if len(cal_logits) > 0:
            global_temp = fit_temperature(cal_logits, cal_labels)
        else:
            global_temp = 1.0
        print(f"  Global temperature: {global_temp:.3f}")
        
        # Fit tier-conditioned temperatures
        if len(cal_logits) > 0:
            tier_temps = fit_tier_temperatures(
                cal_logits, cal_labels, cal_tiers, global_temp, MIN_TIER_SAMPLES
            )
        else:
            tier_temps = {}
        print(f"  Tier temperatures: {tier_temps}")
        
        # Evaluate on test data
        # First, certify all test windows to get tiers
        test_tiers = []
        test_cert_metadata = []
        
        pe_test = PhysicsEngine()  # Fresh engine for test subject
        for w in test_data:
            cert = certify_window(
                pe_test, w["accel"], w["gyro"], w["gyro_complete"], w["timestamps"]
            )
            test_tiers.append(cert["tier"])
            test_cert_metadata.append(cert)
        
        # Evaluate conditions A, B, C
        fold_results = {}
        for cond in ["A", "B", "C"]:
            if cond == "A":
                result = evaluate_condition(model, X_test_norm, y_test, "A")
            elif cond == "B":
                result = evaluate_condition(model, X_test_norm, y_test, "B", global_temp=global_temp)
            else:
                result = evaluate_condition(
                    model, X_test_norm, y_test, "C",
                    global_temp=global_temp, tier_temps=tier_temps, tiers=test_tiers
                )
            
            fold_results[cond] = result
            all_results[cond].append(result)
            
            print(f"  Condition {cond}: top1={result['top1_accuracy']:.4f}, "
                  f"macro_f1={result['macro_f1']:.4f}, nll={result['nll']:.4f}, "
                  f"ece={result['ece']:.4f}")
        
        # Generate tokens for test windows
        for i, w in enumerate(test_data):
            _, logits = model.forward(X_test_norm[i])
            probs = softmax(logits, 1.0)  # Raw probabilities for token
            pred = np.argmax(probs)
            entropy = compute_entropy(probs)
            
            token = {
                "subject_id": str(w["subject_id"]),
                "window_start": int(w["start_idx"]),
                "window_end": int(w["end_idx"]),
                "timestamp_start": int(w["timestamps"][0]),
                "timestamp_end": int(w["timestamps"][-1]),
                "predicted_action": int(pred),
                "predicted_action_name": str(ACTIVITY_NAMES[pred]),
                "action_probabilities": [float(p) for p in probs.tolist()],
                "top_probability": float(np.max(probs)),
                "entropy": float(entropy),
                "s2s_tier": str(test_tiers[i]),
                "s2s_score": int(test_cert_metadata[i]["score"]),
                "s2s_laws_failed": [str(law) for law in test_cert_metadata[i]["laws_failed"]],
                "gyro_complete": bool(w["gyro_complete"]),
            }
            all_tokens.append(token)
        
        fold_details.append({
            "test_subject": test_subject,
            "calibration_subjects": cal_subjects,
            "training_subjects": train_subjects,
            "n_train": len(train_data),
            "n_cal": len(cal_data),
            "n_test": len(test_data),
            "global_temp": global_temp,
            "tier_temps": tier_temps,
            "results": fold_results,
        })
    
    # Aggregate results across folds
    print("\n" + "=" * 70)
    print("Aggregated Results Across All Folds")
    print("=" * 70)
    
    aggregated = {}
    for cond in ["A", "B", "C"]:
        if len(all_results[cond]) == 0:
            continue
        
        # Collect metrics across folds
        top1_accs = [r["top1_accuracy"] for r in all_results[cond]]
        macro_f1s = [r["macro_f1"] for r in all_results[cond]]
        balanced_accs = [r["balanced_accuracy"] for r in all_results[cond]]
        nlls = [r["nll"] for r in all_results[cond]]
        briers = [r["brier_score"] for r in all_results[cond]]
        eces = [r["ece"] for r in all_results[cond]]
        entropies = [r["mean_entropy"] for r in all_results[cond]]
        
        aggregated[cond] = {
            "top1_accuracy_mean": float(np.mean(top1_accs)),
            "top1_accuracy_std": float(np.std(top1_accs)),
            "macro_f1_mean": float(np.mean(macro_f1s)),
            "macro_f1_std": float(np.std(macro_f1s)),
            "balanced_accuracy_mean": float(np.mean(balanced_accs)),
            "balanced_accuracy_std": float(np.std(balanced_accs)),
            "nll_mean": float(np.mean(nlls)),
            "nll_std": float(np.std(nlls)),
            "brier_score_mean": float(np.mean(briers)),
            "brier_score_std": float(np.std(briers)),
            "ece_mean": float(np.mean(eces)),
            "ece_std": float(np.std(eces)),
            "mean_entropy_mean": float(np.mean(entropies)),
            "mean_entropy_std": float(np.std(entropies)),
            "n_folds": len(all_results[cond]),
        }
        
        print(f"\nCondition {cond}:")
        print(f"  Top-1 Accuracy: {aggregated[cond]['top1_accuracy_mean']:.4f} ± {aggregated[cond]['top1_accuracy_std']:.4f}")
        print(f"  Macro-F1: {aggregated[cond]['macro_f1_mean']:.4f} ± {aggregated[cond]['macro_f1_std']:.4f}")
        print(f"  Balanced Accuracy: {aggregated[cond]['balanced_accuracy_mean']:.4f} ± {aggregated[cond]['balanced_accuracy_std']:.4f}")
        print(f"  NLL: {aggregated[cond]['nll_mean']:.4f} ± {aggregated[cond]['nll_std']:.4f}")
        print(f"  Brier Score: {aggregated[cond]['brier_score_mean']:.4f} ± {aggregated[cond]['brier_score_std']:.4f}")
        print(f"  ECE: {aggregated[cond]['ece_mean']:.4f} ± {aggregated[cond]['ece_std']:.4f}")
        print(f"  Mean Entropy: {aggregated[cond]['mean_entropy_mean']:.4f} ± {aggregated[cond]['mean_entropy_std']:.4f}")
    
    # Aggregate tier metrics across all test windows
    print("\n" + "=" * 70)
    print("Per-Tier Analysis (Aggregated Across All Test Windows)")
    print("=" * 70)
    
    # Collect all test tokens with their tiers
    tier_tokens = defaultdict(list)
    for token in all_tokens:
        tier_tokens[token["s2s_tier"]].append(token)
    
    for tier in sorted(tier_tokens.keys()):
        tokens = tier_tokens[tier]
        n = len(tokens)
        
        # Compute error rate (we need ground truth, but tokens don't have it)
        # For now, just report count and mean entropy
        entropies = [t["entropy"] for t in tokens]
        top_probs = [t["top_probability"] for t in tokens]
        
        print(f"\n{tier}:")
        print(f"  Count: {n}")
        print(f"  Mean Entropy: {np.mean(entropies):.4f}")
        print(f"  Mean Top Probability: {np.mean(top_probs):.4f}")
    
    # Save results
    print("\n" + "=" * 70)
    print("Saving Results")
    print("=" * 70)
    
    # Prepare output JSON
    output = {
        "experiment": "PAT_PAMAP2_v1.8.0",
        "version": "1.8.0",
        "commit": "bafb53f1e9096d88345bce4a7ae093c98abb9c51",
        "config": {
            "window_size": WIN,
            "sampling_rate": HZ,
            "n_classes": N_CLASSES,
            "epochs": EPOCHS,
            "random_seed": RANDOM_SEED,
            "min_tier_samples": MIN_TIER_SAMPLES,
            "segment": "hand",
            "accel_columns": COL_HAND_ACCEL,
            "gyro_columns": COL_HAND_GYRO,
        },
        "dataset": {
            "data_dir": DATA_DIR,
            "n_subjects": len(subjects),
            "subjects": subjects,
            "subject_stats": subject_stats,
            "total_windows": len(all_windows),
        },
        "evaluation": {
            "method": "leave-one-subject-out",
            "n_folds": len(fold_details),
            "fold_details": fold_details,
        },
        "aggregated_results": aggregated,
        "tier_analysis": {
            tier: {
                "count": len(tokens),
                "mean_entropy": float(np.mean([t["entropy"] for t in tokens])),
                "mean_top_probability": float(np.mean([t["top_probability"] for t in tokens])),
            }
            for tier, tokens in tier_tokens.items()
        },
    }
    
    # Save JSON results
    results_path = os.path.join(OUTPUT_DIR, "results_pat_pamap2_v180.json")
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved results to: {results_path}")
    
    # Save tokens as JSONL
    tokens_path = os.path.join(OUTPUT_DIR, "pat_tokens_pamap2_v180.jsonl")
    with open(tokens_path, "w") as f:
        for token in all_tokens:
            f.write(json.dumps(token) + "\n")
    print(f"Saved {len(all_tokens)} tokens to: {tokens_path}")
    
    # Print sample tokens
    print("\n" + "=" * 70)
    print("Sample Tokens (first 3)")
    print("=" * 70)
    for i, token in enumerate(all_tokens[:3]):
        print(f"\nToken {i+1}:")
        print(f"  Subject: {token['subject_id']}")
        print(f"  Window: {token['window_start']}-{token['window_end']}")
        print(f"  Predicted: {token['predicted_action_name']} (prob={token['top_probability']:.3f})")
        print(f"  Entropy: {token['entropy']:.3f}")
        print(f"  S2S Tier: {token['s2s_tier']}, Score: {token['s2s_score']}")
        print(f"  Laws Failed: {token['s2s_laws_failed']}")
    
    print("\n" + "=" * 70)
    print("Experiment Complete")
    print("=" * 70)


if __name__ == "__main__":
    main()
