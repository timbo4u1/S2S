"""Classification metrics and set-level uncertainty for 3F.3A.1.

Deterministic: no wall-clock, no randomness except the seeded bootstrap.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.cross_embodiment.milestone_3f3 import spec


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     labels: Sequence[str]) -> np.ndarray:
    lab = {c: i for i, c in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[lab[t], lab[p]] += 1
    return cm


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str],
                           labels: Sequence[str]) -> dict:
    """Macro-F1, balanced accuracy, accuracy, per-class P/R/F1, confusion."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(labels)
    cm = confusion_matrix(y_true, y_pred, labels)
    per_class = {}
    f1s, recalls, precs = [], [], []
    for i, c in enumerate(labels):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[c] = {"precision": float(prec), "recall": float(rec),
                        "f1": float(f1), "support": support}
        f1s.append(f1)
        recalls.append(rec)
        precs.append(prec)
    acc = float((y_true == y_pred).mean()) if y_true.size else 0.0
    return {
        "n": int(y_true.size),
        "accuracy": acc,
        "macro_f1": float(np.mean(f1s)),
        "macro_precision": float(np.mean(precs)),
        "macro_recall": float(np.mean(recalls)),
        "balanced_accuracy": float(np.mean(recalls)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": labels,
    }


def _macro_f1_from_pairs(pairs: List[Tuple[str, str]],
                         labels: Sequence[str]) -> float:
    yt = [p[0] for p in pairs]
    yp = [p[1] for p in pairs]
    return classification_metrics(yt, yp, labels)["macro_f1"]


def set_level_bootstrap(pairs_by_set: Dict[str, List[Tuple[str, str]]],
                        labels: Sequence[str],
                        n_boot: int = spec.BOOTSTRAP_N,
                        seed: int = spec.BOOTSTRAP_SEED) -> dict:
    """Bootstrap macro-F1 resampling SETS (not windows).

    pairs_by_set: {set_id: [(y_true, y_pred), ...]} for out-of-fold preds.
    """
    rng = np.random.default_rng(seed)
    set_ids = sorted(pairs_by_set)
    point = _macro_f1_from_pairs(
        [p for sid in set_ids for p in pairs_by_set[sid]], labels)
    stats = []
    for _ in range(n_boot):
        sample = rng.choice(set_ids, size=len(set_ids), replace=True)
        pairs = [p for sid in sample for p in pairs_by_set[sid]]
        stats.append(_macro_f1_from_pairs(pairs, labels))
    stats = np.asarray(stats)
    return {
        "point_macro_f1": float(point),
        "ci95": [float(np.percentile(stats, 2.5)),
                 float(np.percentile(stats, 97.5))],
        "n_sets": len(set_ids),
        "n_boot": n_boot,
        "seed": seed,
    }


def paired_set_level_delta(correct_a_by_set: Dict[str, List[int]],
                           correct_e_by_set: Dict[str, List[int]],
                           n_boot: int = spec.BOOTSTRAP_N,
                           seed: int = spec.BOOTSTRAP_SEED) -> dict:
    """Paired per-window correctness delta (E - A) aggregated at set level.

    correct_*_by_set: {set_id: [0/1 correctness per window]}. Resamples sets,
    never windows. Returns mean delta, set-level bootstrap CI, per-set detail.
    """
    set_ids = sorted(set(correct_a_by_set) & set(correct_e_by_set))
    if not set_ids:
        raise ValueError("no overlapping sets for paired comparison")
    per_set = {}
    for sid in set_ids:
        a = np.asarray(correct_a_by_set[sid], dtype=np.float64)
        e = np.asarray(correct_e_by_set[sid], dtype=np.float64)
        if a.shape != e.shape:
            raise ValueError(f"set {sid}: paired window count mismatch")
        per_set[sid] = {"n_windows": int(a.size),
                        "acc_a": float(a.mean()), "acc_e": float(e.mean()),
                        "delta": float(e.mean() - a.mean())}
    point = float(np.mean([v["delta"] for v in per_set.values()]))
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        sample = rng.choice(set_ids, size=len(set_ids), replace=True)
        stats.append(float(np.mean(
            [per_set[s]["delta"] for s in sample])))
    stats = np.asarray(stats)
    return {"mean_delta": point,
            "ci95": [float(np.percentile(stats, 2.5)),
                     float(np.percentile(stats, 97.5))],
            "n_sets": len(set_ids),
            "n_boot": n_boot, "seed": seed,
            "per_set": per_set}


def fold_spread(fold_metrics: List[dict]) -> dict:
    """Mean/std of macro-F1 and balanced-accuracy across folds."""
    f1 = np.array([m["macro_f1"] for m in fold_metrics])
    ba = np.array([m["balanced_accuracy"] for m in fold_metrics])
    return {"macro_f1_mean": float(f1.mean()), "macro_f1_std": float(f1.std()),
            "balanced_accuracy_mean": float(ba.mean()),
            "balanced_accuracy_std": float(ba.std()),
            "n_folds": len(fold_metrics)}
