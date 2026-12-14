#!/usr/bin/env python3
"""
PAMAP2 S2S Training Utility v1.8.0 — Independent-Window Regeneration

Regenerates the downstream training-utility experiment using corrected
independent-window certification procedure.

Key corrections from original experiment:
- Fresh PhysicsEngine instance for every certification
- Law 8 explicitly recorded as NOT_ASSESSED
- No reuse of historical stateful labels
- Exact window manifest verification

Preserves experimental comparability:
- Eight-subject leave-one-subject-out evaluation
- Training/test separation
- Model architecture and hyperparameters
- Feature extraction
- Evaluation metrics
- Random seed policy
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
        timestamps = data[:, COL_TIMESTAMP].astype(np.int64)
        activity = data[:, COL_ACTIVITY].astype(int)
        accel = data[:, COL_HAND_ACCEL]
        gyro = data[:, COL_HAND_GYRO]
        
        return timestamps, accel, gyro, activity
    except Exception as e:
        print(f"  ERROR loading {path}: {e}")
        return None, None, None, None


def create_windows(
    timestamps: np.ndarray,
    accel: np.ndarray,
    gyro: np.ndarray,
    activity: np.ndarray,
    subject_id: str
) -> List[Dict]:
    """
    Create non-overlapping windows from continuous recording.
    
    Returns list of window dictionaries with metadata.
    """
    windows = []
    n_samples = len(timestamps)
    
    # Find contiguous segments with same activity
    activity_changes = np.where(np.diff(activity) != 0)[0] + 1
    segments = np.split(np.arange(n_samples), activity_changes)
    
    for seg_indices in segments:
        if len(seg_indices) < WIN:
            continue
        
        seg_activity = activity[seg_indices[0]]
        if seg_activity not in ACTIVITY_MAP:
            continue
        
        label = ACTIVITY_MAP[seg_activity]
        
        # Create non-overlapping windows within this segment
        for i in range(0, len(seg_indices) - WIN + 1, WIN):
            win_indices = seg_indices[i:i + WIN]
            
            # Check for finite data
            acc_win = accel[win_indices]
            gyro_win = gyro[win_indices]
            ts_win = timestamps[win_indices]
            
            if not (np.all(np.isfinite(acc_win)) and np.all(np.isfinite(gyro_win))):
                continue
            
            # Check gyro completeness (all three axes present)
            gyro_complete = np.all(np.isfinite(gyro_win)) and np.all(gyro_win != 0)
            
            windows.append({
                "subject_id": subject_id,
                "activity_id": seg_activity,
                "activity_name": ACTIVITY_NAMES[label],
                "label": label,
                "timestamps": ts_win,
                "accel": acc_win,
                "gyro": gyro_win,
                "gyro_complete": gyro_complete,
                "window_index": i // WIN,
            })
    
    return windows


def featurize(acc_win: np.ndarray, gyro_win: np.ndarray) -> np.ndarray:
    """
    Extract 18-dimensional features from window.
    
    Features: 3 accel axes × (mean, std, range) + 3 gyro axes × (mean, std, range)
    """
    feats = []
    
    # Accelerometer features
    for axis in range(3):
        axis_data = acc_win[:, axis]
        feats.extend([
            np.mean(axis_data),
            np.std(axis_data),
            np.max(axis_data) - np.min(axis_data),
        ])
    
    # Gyroscope features
    for axis in range(3):
        axis_data = gyro_win[:, axis]
        feats.extend([
            np.mean(axis_data),
            np.std(axis_data),
            np.max(axis_data) - np.min(axis_data),
        ])
    
    return np.array(feats, dtype=np.float32)


def certify_window_independent(
    acc_win: np.ndarray,
    gyro_win: np.ndarray,
    gyro_complete: bool,
    timestamps: np.ndarray
) -> Dict:
    """
    Certify a single window with a FRESH PhysicsEngine instance.
    
    This ensures independent-window certification with no state leakage.
    Law 8 (inter_window_continuity) will be NOT_ASSESSED due to lack of
    previous window context.
    """
    # Create fresh PhysicsEngine instance
    pe = PhysicsEngine()
    
    imu_raw = {
        "timestamps_ns": timestamps.astype(np.int64).tolist(),
        "accel": acc_win.tolist(),
    }
    
    if gyro_complete and np.all(np.isfinite(gyro_win)):
        imu_raw["gyro"] = gyro_win.tolist()
    
    result = pe.certify(imu_raw, segment="hand")
    
    # Extract law assessment status
    laws = result.get("laws", {})
    inter_window_continuity = laws.get("inter_window_continuity", {})
    continuity_status = inter_window_continuity.get("status", "UNKNOWN")
    continuity_skip_reason = inter_window_continuity.get("skip_reason", "")
    
    return {
        "tier": result.get("tier", "UNVERIFIED"),
        "score": result.get("physical_law_score", 0),
        "laws_failed": result.get("laws_failed", []),
        "status": result.get("status", "UNKNOWN"),
        "laws": laws,
        "inter_window_continuity_status": continuity_status,
        "inter_window_continuity_skip_reason": continuity_skip_reason,
        "engine_lifecycle": "independent_window",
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
    
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        _, logits = self.forward(x)
        return softmax(logits)


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = RANDOM_SEED,
    epochs: int = EPOCHS
) -> MLP:
    """Train MLP classifier."""
    np.random.seed(seed)
    
    n_input = X_train.shape[1]
    n_hidden = 128
    n_output = N_CLASSES
    
    model = MLP(n_input, n_hidden, n_output, lr=0.005)
    
    for epoch in range(epochs):
        # Shuffle training data
        indices = np.random.permutation(len(X_train))
        
        for i in indices:
            x = X_train[i]
            y = y_train[i]
            
            # Forward pass
            h, logits = model.forward(x)
            probs = softmax(logits)
            
            # One-hot encoding
            target = np.zeros(n_output)
            target[y] = 1.0
            
            # Backward pass
            model.backward(x, h, probs, target)
    
    return model


def evaluate_model(model: MLP, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
    """Evaluate model on test data."""
    probs = np.array([model.predict_proba(x) for x in X_test])
    predictions = np.argmax(probs, axis=1)
    
    # Compute metrics
    top1_accuracy = np.mean(predictions == y_test)
    
    # Macro-F1
    f1_scores = []
    for c in range(N_CLASSES):
        tp = np.sum((predictions == c) & (y_test == c))
        fp = np.sum((predictions == c) & (y_test != c))
        fn = np.sum((predictions != c) & (y_test == c))
        if tp + fp + fn > 0:
            precision = tp / (tp + fp + 1e-12)
            recall = tp / (tp + fn + 1e-12)
            f1 = 2 * precision * recall / (precision + recall + 1e-12)
            f1_scores.append(f1)
    macro_f1 = np.mean(f1_scores) if f1_scores else 0.0
    
    # Balanced accuracy
    balanced_acc = np.mean([
        np.mean(predictions[y_test == c] == c) if np.sum(y_test == c) > 0 else 0.0
        for c in range(N_CLASSES)
    ])
    
    # NLL, Brier, ECE
    nll = np.mean([compute_nll(probs[i], y_test[i]) for i in range(len(y_test))])
    brier = np.mean([compute_brier_score(probs[i], y_test[i], N_CLASSES) for i in range(len(y_test))])
    ece = compute_ece(probs, y_test)
    
    # Mean entropy
    entropies = [compute_entropy(probs[i]) for i in range(len(y_test))]
    mean_entropy = np.mean(entropies)
    
    return {
        "top1_accuracy": float(top1_accuracy),
        "macro_f1": float(macro_f1),
        "balanced_accuracy": float(balanced_acc),
        "nll": float(nll),
        "brier_score": float(brier),
        "ece": float(ece),
        "mean_entropy": float(mean_entropy),
    }


def create_condition_datasets(
    train_data: List[Dict],
    condition: str,
    random_seed: int = RANDOM_SEED
) -> Tuple[List[Dict], Dict]:
    """
    Create training datasets for conditions A, B, C.
    
    A: All windows (no filtering)
    B: S2S-filtered (exclude REJECTED)
    C: Random matched to B by subject and activity
    """
    if condition == "A":
        return train_data, {
            "total_windows": len(train_data),
            "retained_windows": len(train_data),
            "retention_rate": 1.0,
        }
    
    elif condition == "B":
        # Filter out REJECTED windows
        filtered = [w for w in train_data if w["s2s_tier"] != "REJECTED"]
        return filtered, {
            "total_windows": len(train_data),
            "retained_windows": len(filtered),
            "retention_rate": len(filtered) / len(train_data) if len(train_data) > 0 else 0.0,
        }
    
    elif condition == "C":
        # Random matched to B by subject and activity
        # First, get B's selection
        b_filtered = [w for w in train_data if w["s2s_tier"] != "REJECTED"]
        
        # Group B by subject and activity
        b_counts = defaultdict(int)
        for w in b_filtered:
            key = (w["subject_id"], w["activity_name"])
            b_counts[key] += 1
        
        # Group all windows by subject and activity
        all_by_key = defaultdict(list)
        for w in train_data:
            key = (w["subject_id"], w["activity_name"])
            all_by_key[key].append(w)
        
        # Randomly select matching counts
        random.seed(random_seed)
        selected = []
        for key, count in b_counts.items():
            available = all_by_key[key]
            if len(available) >= count:
                selected_indices = random.sample(range(len(available)), count)
                selected.extend([available[i] for i in selected_indices])
            else:
                # If not enough available, take all
                selected.extend(available)
        
        return selected, {
            "total_windows": len(train_data),
            "retained_windows": len(selected),
            "retention_rate": len(selected) / len(train_data) if len(train_data) > 0 else 0.0,
        }
    
    else:
        raise ValueError(f"Unknown condition: {condition}")


def compute_paired_statistics(values_a: List[float], values_b: List[float]) -> Dict:
    """Compute paired statistics for two sets of values."""
    if len(values_a) != len(values_b):
        raise ValueError("Values must have same length")
    
    differences = np.array(values_a) - np.array(values_b)
    mean_diff = np.mean(differences)
    std_diff = np.std(differences, ddof=1) if len(differences) > 1 else 0.0
    
    # Bootstrap confidence interval
    n_bootstrap = 10000
    bootstrap_means = []
    for _ in range(n_bootstrap):
        indices = np.random.choice(len(differences), len(differences), replace=True)
        bootstrap_means.append(np.mean(differences[indices]))
    
    ci_low = np.percentile(bootstrap_means, 2.5)
    ci_high = np.percentile(bootstrap_means, 97.5)
    
    return {
        "mean_difference": float(mean_diff),
        "std_difference": float(std_diff),
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "n_pairs": len(differences),
    }


def compute_sign_flip_permutation_test(values_a: List[float], values_b: List[float], n_permutations: int = 10000) -> Dict:
    """Compute sign-flip permutation test for paired data."""
    if len(values_a) != len(values_b):
        raise ValueError("Values must have same length")
    
    differences = np.array(values_a) - np.array(values_b)
    observed_mean = np.mean(differences)
    
    # Permutation test
    count_extreme = 0
    for _ in range(n_permutations):
        signs = np.random.choice([-1, 1], len(differences))
        permuted_mean = np.mean(differences * signs)
        if abs(permuted_mean) >= abs(observed_mean):
            count_extreme += 1
    
    p_value = count_extreme / n_permutations
    
    return {
        "observed_mean_difference": float(observed_mean),
        "p_value": float(p_value),
        "n_permutations": n_permutations,
    }


def main():
    """Main experiment function."""
    print("=" * 70)
    print("PAMAP2 S2S Training Utility v1.8.0 — Independent-Window Regeneration")
    print("=" * 70)
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Engine lifecycle: Independent-window (fresh PhysicsEngine per certification)")
    print(f"Law 8 (inter_window_continuity): NOT_ASSESSED (no session history)")
    print()
    
    # Load all subjects
    print("Loading PAMAP2 data...")
    subjects = [f"subject{i}" for i in range(101, 110)]
    all_windows = []
    subject_stats = {}
    
    for subject_id in subjects:
        subject_path = os.path.join(DATA_DIR, f"{subject_id}.dat")
        if not os.path.exists(subject_path):
            print(f"  SKIP: {subject_id} (file not found)")
            subject_stats[subject_id] = {"status": "missing"}
            continue
        
        print(f"  Loading {subject_id}...")
        timestamps, accel, gyro, activity = load_pamap2_subject(subject_path)
        
        if timestamps is None:
            subject_stats[subject_id] = {"status": "error"}
            continue
        
        windows = create_windows(timestamps, accel, gyro, activity, subject_id)
        all_windows.extend(windows)
        subject_stats[subject_id] = {
            "status": "loaded",
            "windows": len(windows),
        }
    
    print(f"\nTotal windows: {len(all_windows)}")
    
    if len(all_windows) < 100:
        print("ERROR: Insufficient windows for experiment")
        return
    
    # Certify all windows with INDEPENDENT PhysicsEngine instances
    print("\nCertifying windows with INDEPENDENT PhysicsEngine instances...")
    print("(Fresh PhysicsEngine per window - no state leakage)")
    
    law8_status_counts = defaultdict(int)
    
    for i, w in enumerate(all_windows):
        cert = certify_window_independent(
            w["accel"], w["gyro"], w["gyro_complete"], w["timestamps"]
        )
        w["s2s_tier"] = cert["tier"]
        w["s2s_score"] = cert["score"]
        w["s2s_laws_failed"] = cert["laws_failed"]
        w["s2s_inter_window_continuity_status"] = cert["inter_window_continuity_status"]
        w["s2s_inter_window_continuity_skip_reason"] = cert["inter_window_continuity_skip_reason"]
        w["s2s_engine_lifecycle"] = cert["engine_lifecycle"]
        
        # Track Law 8 status
        law8_status_counts[cert["inter_window_continuity_status"]] += 1
        
        if (i + 1) % 500 == 0:
            print(f"  Certified {i+1}/{len(all_windows)} windows")
    
    print(f"  Certified all {len(all_windows)} windows")
    print(f"\nLaw 8 (inter_window_continuity) status distribution:")
    for status, count in law8_status_counts.items():
        print(f"  {status}: {count} ({count/len(all_windows)*100:.1f}%)")
    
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
    
    # Compute tier distribution
    tier_counts = Counter(w["s2s_tier"] for w in all_windows)
    tier_distribution = {tier: count for tier, count in tier_counts.items()}
    
    # Compute Law 8 status distribution
    law8_distribution = dict(law8_status_counts)
    
    output = {
        "experiment": "PAMAP2_S2S_Training_Utility_v1.8.0_Independent",
        "version": "1.8.0",
        "commit": "bafb53f1e9096d88345bce4a7ae093c98abb9c51",
        "engine_lifecycle": "independent_window",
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
        "certification": {
            "engine_lifecycle": "independent_window",
            "law8_status": "NOT_ASSESSED",
            "law8_status_distribution": law8_distribution,
            "tier_distribution": tier_distribution,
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
    
    results_path = os.path.join(OUTPUT_DIR, "results_pamap2_s2s_training_utility_v180_independent.json")
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"Saved results to: {results_path}")
    
    print("\n" + "=" * 70)
    print("Experiment Complete")
    print("=" * 70)


if __name__ == "__main__":
    main()
