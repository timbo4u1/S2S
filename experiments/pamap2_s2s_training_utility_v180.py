#!/usr/bin/env python3
"""
PAMAP2 S2S Training Utility v1.8.0 — Downstream Training Utility Experiment

Tests whether S2S physical-quality filtering improves downstream
action-classification performance beyond random data retention.

Primary contrast:
- B: S2S-filtered training data (GOLD, SILVER, BRONZE)
- C: Random training subset matched to B by subject and activity

Conditions:
- A: Unfiltered baseline (all windows including REJECTED)
- B: S2S-filtered (exclude REJECTED)
- C: Random matched-retention control (5 replicates per fold)

Evaluation:
- 8-fold leave-one-subject-out
- Same test windows for all conditions
- No test-subject leakage
- Deterministic seeds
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
RANDOM_SEED = 42
N_RANDOM_CONTROLS = 5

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
    """
    feats = []
    
    for ax in range(3):
        col = acc_win[:, ax]
        feats.extend([
            np.mean(col),
            np.std(col),
            np.max(col) - np.min(col),
        ])
    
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
        "status": result.get("status", "UNKNOWN"),
    }


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute softmax with temperature scaling."""
    logits = np.array(logits, dtype=np.float64) / temperature
    logits -= np.max(logits)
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
    """Compute Expected Calibration Error (ECE) with equal-width bins."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)
    
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    
    for i in range(n_bins):
        bin_mask = (confidences >= bin_edges[i]) & (confidences < bin_edges[i + 1])
        if np.sum(bin_mask) > 0:
            bin_acc = np.mean(accuracies[bin_mask])
            bin_conf = np.mean(confidences[bin_mask])
            ece += np.sum(bin_mask) / len(labels) * abs(bin_acc - bin_conf)
    
    return float(ece)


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
              n_epochs: int = EPOCHS,
              seed: int = RANDOM_SEED) -> MLP:
    """Train MLP classifier with deterministic seed."""
    np.random.seed(seed)
    model = MLP(X_train.shape[1], 128, N_CLASSES, lr=0.005)
    
    for epoch in range(n_epochs):
        perm = np.random.permutation(len(X_train))
        
        for i in perm:
            h, logits = model.forward(X_train[i])
            probs = softmax(logits, 1.0)
            target = np.zeros(N_CLASSES)
            target[y_train[i]] = 1.0
            model.backward(X_train[i], h, probs, target)
        
        if (epoch + 1) % 20 == 0:
            val_correct = 0
            for i in range(len(X_val)):
                _, logits = model.forward(X_val[i])
                pred = np.argmax(softmax(logits, 1.0))
                if pred == y_val[i]:
                    val_correct += 1
            val_acc = val_correct / len(X_val)
            print(f"    Epoch {epoch+1}/{n_epochs}  val_acc={val_acc:.3f}")
    
    return model


def evaluate_model(model: MLP, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
    """
    Evaluate trained model on test data.
    
    Returns comprehensive metrics including per-class and per-tier analysis.
    """
    all_probs = []
    all_preds = []
    all_entropies = []
    all_nlls = []
    all_briers = []
    
    for i in range(len(X_test)):
        _, logits = model.forward(X_test[i])
        probs = softmax(logits, 1.0)
        pred = np.argmax(probs)
        label = y_test[i]
        
        all_probs.append(probs)
        all_preds.append(pred)
        all_entropies.append(compute_entropy(probs))
        all_nlls.append(compute_nll(probs, label))
        all_briers.append(compute_brier_score(probs, label, N_CLASSES))
    
    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    
    # Accuracy metrics
    top1_acc = np.mean(all_preds == y_test)
    
    # Macro-F1
    f1_scores = []
    per_class_metrics = {}
    for cls in range(N_CLASSES):
        tp = np.sum((all_preds == cls) & (y_test == cls))
        fp = np.sum((all_preds == cls) & (y_test != cls))
        fn = np.sum((all_preds != cls) & (y_test == cls))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        f1_scores.append(f1)
        per_class_metrics[ACTIVITY_NAMES[cls]] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(np.sum(y_test == cls)),
        }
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
    
    # Confusion matrix
    confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    for pred, label in zip(all_preds, y_test):
        confusion[label, pred] += 1
    
    return {
        "top1_accuracy": float(top1_acc),
        "macro_f1": float(macro_f1),
        "balanced_accuracy": float(balanced_acc),
        "nll": float(mean_nll),
        "brier_score": float(mean_brier),
        "ece": float(ece),
        "mean_entropy": float(mean_entropy),
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": confusion.tolist(),
        "n_samples": len(y_test),
    }


def create_condition_datasets(
    train_windows: List[Dict],
    condition: str,
    random_seed: int = RANDOM_SEED
) -> Tuple[List[Dict], Dict]:
    """
    Create training dataset for a specific condition.
    
    Conditions:
    - A: All windows (unfiltered)
    - B: S2S-filtered (exclude REJECTED)
    - C: Random matched-retention (matched to B by subject-activity)
    
    Returns:
        filtered_windows: List of windows for training
        metadata: Dict with filtering statistics
    """
    if condition == "A":
        # Unfiltered: use all windows
        return train_windows, {
            "condition": "A",
            "total_windows": len(train_windows),
            "retained_windows": len(train_windows),
            "retention_rate": 1.0,
        }
    
    elif condition == "B":
        # S2S-filtered: exclude REJECTED
        filtered = [w for w in train_windows if w.get("s2s_tier") != "REJECTED"]
        return filtered, {
            "condition": "B",
            "total_windows": len(train_windows),
            "retained_windows": len(filtered),
            "retention_rate": len(filtered) / len(train_windows) if len(train_windows) > 0 else 0,
            "excluded_rejected": len(train_windows) - len(filtered),
        }
    
    elif condition == "C":
        # Random matched-retention: match B by subject-activity
        # First, get B's retention counts by subject-activity
        b_filtered = [w for w in train_windows if w.get("s2s_tier") != "REJECTED"]
        
        # Count B's windows by subject-activity
        b_counts = defaultdict(int)
        for w in b_filtered:
            key = (w["subject_id"], w["label"])
            b_counts[key] += 1
        
        # Group all windows by subject-activity
        all_groups = defaultdict(list)
        for w in train_windows:
            key = (w["subject_id"], w["label"])
            all_groups[key].append(w)
        
        # Randomly select windows to match B's counts
        np.random.seed(random_seed)
        selected_windows = []
        
        for key, count in b_counts.items():
            group = all_groups[key]
            if len(group) < count:
                raise ValueError(f"Cannot match B count for {key}: need {count}, have {len(group)}")
            
            # Randomly select 'count' windows from group
            indices = np.random.choice(len(group), size=count, replace=False)
            selected_windows.extend([group[i] for i in indices])
        
        return selected_windows, {
            "condition": "C",
            "total_windows": len(train_windows),
            "retained_windows": len(selected_windows),
            "retention_rate": len(selected_windows) / len(train_windows) if len(train_windows) > 0 else 0,
            "random_seed": random_seed,
        }
    
    else:
        raise ValueError(f"Unknown condition: {condition}")


def compute_paired_statistics(values_a: List[float], values_b: List[float]) -> Dict:
    """
    Compute paired statistics for two conditions.
    
    Returns mean difference, std, and bootstrap CI.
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


def compute_sign_flip_permutation_test(values_a: List[float], values_b: List[float], n_permutations: int = 10000) -> Dict:
    """
    Compute sign-flip permutation test for paired data.
    
    Tests whether the mean difference is significantly different from zero.
    """
    diffs = np.array(values_a) - np.array(values_b)
    observed_mean = np.mean(diffs)
    
    # Sign-flip permutations
    count_extreme = 0
    for _ in range(n_permutations):
        signs = np.random.choice([-1, 1], size=len(diffs))
        permuted_mean = np.mean(diffs * signs)
        if abs(permuted_mean) >= abs(observed_mean):
            count_extreme += 1
    
    p_value = count_extreme / n_permutations
    
    return {
        "observed_mean": float(observed_mean),
        "p_value": float(p_value),
        "n_permutations": n_permutations,
        "significant": p_value < 0.05,
    }


def main():
    """Main experiment execution."""
    print("=" * 70)
    print("PAMAP2 S2S Training Utility v1.8.0")
    print("Downstream Training Utility Experiment")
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
    
    # Certify all windows with S2S PhysicsEngine
    print("\nCertifying windows with S2S PhysicsEngine...")
    pe = PhysicsEngine()
    
    for i, w in enumerate(all_windows):
        cert = certify_window(pe, w["accel"], w["gyro"], w["gyro_complete"], w["timestamps"])
        w["s2s_tier"] = cert["tier"]
        w["s2s_score"] = cert["score"]
        w["s2s_laws_failed"] = cert["laws_failed"]
        
        if (i + 1) % 500 == 0:
            print(f"  Certified {i+1}/{len(all_windows)} windows")
    
    print(f"  Certified all {len(all_windows)} windows")
    
    # Group windows by subject
    subject_windows = defaultdict(list)
    for w in all_windows:
        subject_windows[w["subject_id"]].append(w)
    
    subjects = sorted(subject_windows.keys())
    print(f"\nSubjects: {subjects}")
    print(f"Windows per subject: {[(s, len(subject_windows[s])) for s in subjects]}")
    
    # Leave-one-subject-out evaluation
    print("\n" + "=" * 70)
    print("Leave-One-Subject-Out Evaluation")
    print("=" * 70)
    
    all_results = {"A": [], "B": [], "C": []}
    fold_details = []
    
    for test_subject in subjects:
        print(f"\n--- Test subject: {test_subject} ---")
        
        # Partition subjects
        other_subjects = [s for s in subjects if s != test_subject]
        
        # Use all other subjects for training (no calibration needed for this experiment)
        train_subjects = other_subjects
        
        print(f"  Training subjects: {train_subjects}")
        print(f"  Test subject: {test_subject}")
        
        # Collect training and test data
        train_data = []
        test_data = subject_windows[test_subject]
        
        for s in train_subjects:
            train_data.extend(subject_windows[s])
        
        print(f"  Train windows: {len(train_data)}")
        print(f"  Test windows: {len(test_data)}")
        
        if len(train_data) == 0 or len(test_data) == 0:
            print("  SKIPPING: Insufficient data for this fold")
            continue
        
        # Extract features and labels for test data (same for all conditions)
        X_test = np.array([featurize(w["accel"], w["gyro"]) for w in test_data])
        y_test = np.array([w["label"] for w in test_data])
        test_tiers = [w["s2s_tier"] for w in test_data]
        
        # Evaluate conditions A, B, and C (with 5 random controls)
        fold_results = {"A": None, "B": None, "C": []}
        
        # Condition A: Unfiltered baseline
        print(f"  Training condition A (unfiltered)...")
        train_a, meta_a = create_condition_datasets(train_data, "A")
        X_train_a = np.array([featurize(w["accel"], w["gyro"]) for w in train_a])
        y_train_a = np.array([w["label"] for w in train_a])
        
        # Normalize using training data only
        mu_a = X_train_a.mean(axis=0)
        sigma_a = X_train_a.std(axis=0) + 1e-8
        X_train_a_norm = (X_train_a - mu_a) / sigma_a
        X_test_norm_a = (X_test - mu_a) / sigma_a
        
        # Train model for condition A
        model_a = train_mlp(X_train_a_norm, y_train_a, X_test_norm_a, y_test, seed=RANDOM_SEED)
        result_a = evaluate_model(model_a, X_test_norm_a, y_test)
        fold_results["A"] = result_a
        all_results["A"].append(result_a)
        
        print(f"    A: top1={result_a['top1_accuracy']:.4f}, macro_f1={result_a['macro_f1']:.4f}, "
              f"balanced_acc={result_a['balanced_accuracy']:.4f}")
        
        # Condition B: S2S-filtered
        print(f"  Training condition B (S2S-filtered)...")
        train_b, meta_b = create_condition_datasets(train_data, "B")
        X_train_b = np.array([featurize(w["accel"], w["gyro"]) for w in train_b])
        y_train_b = np.array([w["label"] for w in train_b])
        
        # Normalize using training data only
        mu_b = X_train_b.mean(axis=0)
        sigma_b = X_train_b.std(axis=0) + 1e-8
        X_train_b_norm = (X_train_b - mu_b) / sigma_b
        X_test_norm_b = (X_test - mu_b) / sigma_b
        
        # Train model for condition B
        model_b = train_mlp(X_train_b_norm, y_train_b, X_test_norm_b, y_test, seed=RANDOM_SEED)
        result_b = evaluate_model(model_b, X_test_norm_b, y_test)
        fold_results["B"] = result_b
        all_results["B"].append(result_b)
        
        print(f"    B: top1={result_b['top1_accuracy']:.4f}, macro_f1={result_b['macro_f1']:.4f}, "
              f"balanced_acc={result_b['balanced_accuracy']:.4f}")
        print(f"    B retention: {meta_b['retained_windows']}/{meta_b['total_windows']} "
              f"({meta_b['retention_rate']*100:.1f}%)")
        
        # Condition C: Random matched-retention (5 replicates)
        print(f"  Training condition C (random matched-retention, {N_RANDOM_CONTROLS} replicates)...")
        for rep in range(N_RANDOM_CONTROLS):
            random_seed = RANDOM_SEED + rep
            train_c, meta_c = create_condition_datasets(train_data, "C", random_seed=random_seed)
            X_train_c = np.array([featurize(w["accel"], w["gyro"]) for w in train_c])
            y_train_c = np.array([w["label"] for w in train_c])
            
            # Normalize using training data only
            mu_c = X_train_c.mean(axis=0)
            sigma_c = X_train_c.std(axis=0) + 1e-8
            X_train_c_norm = (X_train_c - mu_c) / sigma_c
            X_test_norm_c = (X_test - mu_c) / sigma_c
            
            # Train model for condition C
            model_c = train_mlp(X_train_c_norm, y_train_c, X_test_norm_c, y_test, seed=RANDOM_SEED)
            result_c = evaluate_model(model_c, X_test_norm_c, y_test)
            fold_results["C"].append(result_c)
            all_results["C"].append(result_c)
            
            print(f"    C{rep+1}: top1={result_c['top1_accuracy']:.4f}, macro_f1={result_c['macro_f1']:.4f}, "
                  f"balanced_acc={result_c['balanced_accuracy']:.4f}")
        
        # Store fold details
        fold_details.append({
            "test_subject": test_subject,
            "training_subjects": train_subjects,
            "n_train": len(train_data),
            "n_test": len(test_data),
            "condition_a_meta": meta_a,
            "condition_b_meta": meta_b,
            "condition_c_meta": [meta_c for _ in range(N_RANDOM_CONTROLS)],
            "results": fold_results,
        })
    
    # Aggregate results
    print("\n" + "=" * 70)
    print("Aggregated Results")
    print("=" * 70)
    
    aggregated = {}
    for cond in ["A", "B", "C"]:
        if len(all_results[cond]) == 0:
            continue
        
        # For C, we have 5 replicates per fold, so we need to average within each fold first
        if cond == "C":
            # Group by fold (each fold has 5 replicates)
            fold_results_c = [[] for _ in range(len(subjects))]
            idx = 0
            for fold_idx, fold in enumerate(fold_details):
                for rep in range(N_RANDOM_CONTROLS):
                    if idx < len(all_results["C"]):
                        fold_results_c[fold_idx].append(all_results["C"][idx])
                        idx += 1
            
            # Average within each fold
            averaged_results = []
            for fold_results in fold_results_c:
                if fold_results:
                    avg_result = {
                        "top1_accuracy": np.mean([r["top1_accuracy"] for r in fold_results]),
                        "macro_f1": np.mean([r["macro_f1"] for r in fold_results]),
                        "balanced_accuracy": np.mean([r["balanced_accuracy"] for r in fold_results]),
                        "nll": np.mean([r["nll"] for r in fold_results]),
                        "brier_score": np.mean([r["brier_score"] for r in fold_results]),
                        "ece": np.mean([r["ece"] for r in fold_results]),
                        "mean_entropy": np.mean([r["mean_entropy"] for r in fold_results]),
                    }
                    averaged_results.append(avg_result)
            
            results_to_aggregate = averaged_results
        else:
            results_to_aggregate = all_results[cond]
        
        # Collect metrics
        top1_accs = [r["top1_accuracy"] for r in results_to_aggregate]
        macro_f1s = [r["macro_f1"] for r in results_to_aggregate]
        balanced_accs = [r["balanced_accuracy"] for r in results_to_aggregate]
        nlls = [r["nll"] for r in results_to_aggregate]
        briers = [r["brier_score"] for r in results_to_aggregate]
        eces = [r["ece"] for r in results_to_aggregate]
        entropies = [r["mean_entropy"] for r in results_to_aggregate]
        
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
            "n_folds": len(results_to_aggregate),
        }
        
        print(f"\nCondition {cond}:")
        print(f"  Top-1 Accuracy: {aggregated[cond]['top1_accuracy_mean']:.4f} ± {aggregated[cond]['top1_accuracy_std']:.4f}")
        print(f"  Macro-F1: {aggregated[cond]['macro_f1_mean']:.4f} ± {aggregated[cond]['macro_f1_std']:.4f}")
        print(f"  Balanced Accuracy: {aggregated[cond]['balanced_accuracy_mean']:.4f} ± {aggregated[cond]['balanced_accuracy_std']:.4f}")
        print(f"  NLL: {aggregated[cond]['nll_mean']:.4f} ± {aggregated[cond]['nll_std']:.4f}")
        print(f"  Brier Score: {aggregated[cond]['brier_score_mean']:.4f} ± {aggregated[cond]['brier_score_std']:.4f}")
        print(f"  ECE: {aggregated[cond]['ece_mean']:.4f} ± {aggregated[cond]['ece_std']:.4f}")
    
    # Compute paired statistics
    print("\n" + "=" * 70)
    print("Paired Statistical Comparisons")
    print("=" * 70)
    
    # Extract per-subject metrics for each condition
    subject_metrics = {"A": {}, "B": {}, "C": {}}
    
    for fold in fold_details:
        test_subj = fold["test_subject"]
        
        # Condition A
        if fold["results"]["A"]:
            subject_metrics["A"][test_subj] = fold["results"]["A"]
        
        # Condition B
        if fold["results"]["B"]:
            subject_metrics["B"][test_subj] = fold["results"]["B"]
        
        # Condition C (average 5 replicates)
        if fold["results"]["C"]:
            avg_result = {
                "top1_accuracy": np.mean([r["top1_accuracy"] for r in fold["results"]["C"]]),
                "macro_f1": np.mean([r["macro_f1"] for r in fold["results"]["C"]]),
                "balanced_accuracy": np.mean([r["balanced_accuracy"] for r in fold["results"]["C"]]),
                "nll": np.mean([r["nll"] for r in fold["results"]["C"]]),
                "brier_score": np.mean([r["brier_score"] for r in fold["results"]["C"]]),
                "ece": np.mean([r["ece"] for r in fold["results"]["C"]]),
                "mean_entropy": np.mean([r["mean_entropy"] for r in fold["results"]["C"]]),
            }
            subject_metrics["C"][test_subj] = avg_result
    
    # Compute paired comparisons
    paired_stats = {}
    
    # B vs C (primary contrast)
    if "B" in subject_metrics and "C" in subject_metrics:
        common_subjects = set(subject_metrics["B"].keys()) & set(subject_metrics["C"].keys())
        if common_subjects:
            b_macro_f1 = [subject_metrics["B"][s]["macro_f1"] for s in sorted(common_subjects)]
            c_macro_f1 = [subject_metrics["C"][s]["macro_f1"] for s in sorted(common_subjects)]
            b_balanced_acc = [subject_metrics["B"][s]["balanced_accuracy"] for s in sorted(common_subjects)]
            c_balanced_acc = [subject_metrics["C"][s]["balanced_accuracy"] for s in sorted(common_subjects)]
            
            paired_stats["B_vs_C"] = {
                "macro_f1": compute_paired_statistics(b_macro_f1, c_macro_f1),
                "balanced_accuracy": compute_paired_statistics(b_balanced_acc, c_balanced_acc),
                "macro_f1_permutation": compute_sign_flip_permutation_test(b_macro_f1, c_macro_f1),
                "balanced_accuracy_permutation": compute_sign_flip_permutation_test(b_balanced_acc, c_balanced_acc),
            }
            
            print(f"\nB vs C (primary contrast):")
            print(f"  Macro-F1 difference: {paired_stats['B_vs_C']['macro_f1']['mean_difference']:.4f} "
                  f"[{paired_stats['B_vs_C']['macro_f1']['ci_95_low']:.4f}, "
                  f"{paired_stats['B_vs_C']['macro_f1']['ci_95_high']:.4f}]")
            print(f"  Balanced accuracy difference: {paired_stats['B_vs_C']['balanced_accuracy']['mean_difference']:.4f} "
                  f"[{paired_stats['B_vs_C']['balanced_accuracy']['ci_95_low']:.4f}, "
                  f"{paired_stats['B_vs_C']['balanced_accuracy']['ci_95_high']:.4f}]")
            print(f"  Macro-F1 permutation p-value: {paired_stats['B_vs_C']['macro_f1_permutation']['p_value']:.4f}")
            print(f"  Balanced accuracy permutation p-value: {paired_stats['B_vs_C']['balanced_accuracy_permutation']['p_value']:.4f}")
    
    # B vs A
    if "B" in subject_metrics and "A" in subject_metrics:
        common_subjects = set(subject_metrics["B"].keys()) & set(subject_metrics["A"].keys())
        if common_subjects:
            b_macro_f1 = [subject_metrics["B"][s]["macro_f1"] for s in sorted(common_subjects)]
            a_macro_f1 = [subject_metrics["A"][s]["macro_f1"] for s in sorted(common_subjects)]
            b_balanced_acc = [subject_metrics["B"][s]["balanced_accuracy"] for s in sorted(common_subjects)]
            a_balanced_acc = [subject_metrics["A"][s]["balanced_accuracy"] for s in sorted(common_subjects)]
            
            paired_stats["B_vs_A"] = {
                "macro_f1": compute_paired_statistics(b_macro_f1, a_macro_f1),
                "balanced_accuracy": compute_paired_statistics(b_balanced_acc, a_balanced_acc),
            }
            
            print(f"\nB vs A:")
            print(f"  Macro-F1 difference: {paired_stats['B_vs_A']['macro_f1']['mean_difference']:.4f}")
            print(f"  Balanced accuracy difference: {paired_stats['B_vs_A']['balanced_accuracy']['mean_difference']:.4f}")
    
    # C vs A
    if "C" in subject_metrics and "A" in subject_metrics:
        common_subjects = set(subject_metrics["C"].keys()) & set(subject_metrics["A"].keys())
        if common_subjects:
            c_macro_f1 = [subject_metrics["C"][s]["macro_f1"] for s in sorted(common_subjects)]
            a_macro_f1 = [subject_metrics["A"][s]["macro_f1"] for s in sorted(common_subjects)]
            c_balanced_acc = [subject_metrics["C"][s]["balanced_accuracy"] for s in sorted(common_subjects)]
            a_balanced_acc = [subject_metrics["A"][s]["balanced_accuracy"] for s in sorted(common_subjects)]
            
            paired_stats["C_vs_A"] = {
                "macro_f1": compute_paired_statistics(c_macro_f1, a_macro_f1),
                "balanced_accuracy": compute_paired_statistics(c_balanced_acc, a_balanced_acc),
            }
            
            print(f"\nC vs A:")
            print(f"  Macro-F1 difference: {paired_stats['C_vs_A']['macro_f1']['mean_difference']:.4f}")
            print(f"  Balanced accuracy difference: {paired_stats['C_vs_A']['balanced_accuracy']['mean_difference']:.4f}")
    
    # Save results
    print("\n" + "=" * 70)
    print("Saving Results")
    print("=" * 70)
    
    output = {
        "experiment": "PAMAP2_S2S_Training_Utility_v1.8.0",
        "version": "1.8.0",
        "commit": "bafb53f1e9096d88345bce4a7ae093c98abb9c51",
        "config": {
            "window_size": WIN,
            "sampling_rate": HZ,
            "n_classes": N_CLASSES,
            "epochs": EPOCHS,
            "random_seed": RANDOM_SEED,
            "n_random_controls": N_RANDOM_CONTROLS,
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
        "paired_statistics": paired_stats,
        "subject_metrics": subject_metrics,
    }
    
    results_path = os.path.join(OUTPUT_DIR, "results_pamap2_s2s_training_utility_v180.json")
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"Saved results to: {results_path}")
    
    print("\n" + "=" * 70)
    print("Experiment Complete")
    print("=" * 70)


if __name__ == "__main__":
    main()
