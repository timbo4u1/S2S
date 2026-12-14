"""Experiment runner for 3F.3A.1.

Runs majority baseline + pre-registered classical models for configs A-E over
the frozen three-fold allocation. Writes small machine-readable outputs only;
large intermediates stay outside the repo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from experiments.cross_embodiment.milestone_3f2b import mmfit_adapter
from experiments.cross_embodiment.milestone_3f3 import features, folds, models
from experiments.cross_embodiment.milestone_3f3 import metrics as mtr
from experiments.cross_embodiment.milestone_3f3 import spec
from experiments.cross_embodiment.milestone_3f3.video_features import (
    decode_video_descriptors,
)

OUT_DIR = Path(__file__).resolve().parent / "outputs"
LABELS = list(spec.RETAINED_ACTIVITIES)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _window_meta(windows: List[features.WindowRecord]) -> Dict[str, dict]:
    return {w.window_id: {"set_idx": w.set_idx, "activity": w.activity,
                          "fold": w.fold, "w_start": w.w_start,
                          "w_end": w.w_end} for w in windows}


def run_config(windows, cfg, meta, estimators=("logreg", "hgb"),
               collect_preds=False):
    """Run one config across all folds. Returns results dict."""
    X_all, ids_all, accounting = features.assemble_matrix(windows, cfg)
    id_to_row = {wid: i for i, wid in enumerate(ids_all)}
    y_all = np.array([meta[wid]["activity"] for wid in ids_all])
    fold_all = np.array([meta[wid]["fold"] for wid in ids_all])
    set_all = np.array([f"set{meta[wid]['set_idx']}" for wid in ids_all])

    results = {"config": cfg, "accounting": {
        k: v for k, v in accounting.items() if k != "window_ids"},
        "models": {}}
    fold_entry_preds: Dict[str, dict] = {}

    for est_name in ("majority",) + tuple(estimators):
        fold_metrics = []
        oof_pairs = []          # (y_true, y_pred, set_id) pooled
        pairs_by_set: Dict[str, list] = {}
        for f in (0, 1, 2):
            tr = fold_all != f
            te = fold_all == f
            if est_name == "majority":
                pred = models.majority_predict(y_all[tr], int(te.sum()))
            else:
                clf = models.make_estimator(est_name)
                clf.fit(X_all[tr], y_all[tr])
                pred = clf.predict(X_all[te])
            yt = y_all[te]
            fm = mtr.classification_metrics(yt.tolist(), pred.tolist(), LABELS)
            fm["fold"] = f
            fm["n_train_windows"] = int(tr.sum())
            fm["n_test_windows"] = int(te.sum())
            fold_metrics.append(fm)
            for t, p, sid in zip(yt.tolist(), pred.tolist(),
                                 set_all[te].tolist()):
                oof_pairs.append((t, p))
                pairs_by_set.setdefault(sid, []).append((t, p))
            if collect_preds:
                te_ids = [ids_all[i] for i in np.flatnonzero(te)]
                preds_by_id = dict(zip(te_ids, pred.tolist()))
                fold_entry_preds.setdefault(est_name, {}).update(
                    preds_by_id)
        agg = mtr.classification_metrics(
            [p[0] for p in oof_pairs], [p[1] for p in oof_pairs], LABELS)
        boot = mtr.set_level_bootstrap(pairs_by_set, LABELS)
        entry = {
            "folds": fold_metrics,
            "aggregate_oof": agg,
            "fold_spread": mtr.fold_spread(fold_metrics),
            "set_bootstrap": boot,
        }
        if collect_preds:
            entry["oof_predictions"] = fold_entry_preds.get(est_name, {})
        results["models"][est_name] = entry
    return results


def comparable_counts(windows, cfg_pairs):
    """Usable-window counts per config and per pairwise comparison."""
    per_cfg = {}
    id_sets = {}
    for cfg in spec.CONFIGS:
        _, ids, acc = features.assemble_matrix(windows, cfg)
        id_sets[cfg] = set(ids)
        per_cfg[cfg] = {"n_usable": len(ids),
                        "n_total": acc["n_windows_total"],
                        "excluded_by_block": acc["excluded_by_block"]}
    pairs = {}
    for a, b in cfg_pairs:
        pairs[f"{a}_vs_{b}"] = len(id_sets[a] & id_sets[b])
    return {"per_config": per_cfg, "pairwise_intersections": pairs}


def main(data_root=None, skip_video: bool = False):
    root = mmfit_adapter.resolve_data_root(data_root)
    sets = folds.load_label_sets(data_root=root)
    fold_check = folds.validate_frozen_allocation(sets)
    windows, audit = features.build_windows(
        sets, data_root=root,
        video_desc=None if skip_video else decode_video_descriptors(
            data_root=root)[0],
        need_video=not skip_video)
    meta = _window_meta(windows)

    cfg_pairs = [("A", "C"), ("B", "C"), ("C", "D"), ("C", "E"), ("A", "E")]
    comp = comparable_counts(windows, cfg_pairs)

    all_results = {"spec_version": spec.SPEC_VERSION,
                   "fold_validation": fold_check,
                   "window_audit": audit,
                   "comparable_subsets": comp,
                   "configs": {}}
    for cfg in spec.CONFIGS:
        print(f"[3f3a.1] running config {cfg} ...", flush=True)
        all_results["configs"][cfg] = run_config(windows, cfg, meta)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "experiment_results.json"
    out_path.write_text(json.dumps(all_results, indent=2))

    manifest = {
        "milestone": "3F.3A.1",
        "spec_version": spec.SPEC_VERSION,
        "data_root_env": "S2S_MMFIT_DATA_ROOT",
        "resolved_data_root": str(root),
        "inputs_sha256": {
            "w19_labels.csv": _sha256_file(
                root / "mm-fit" / "w19" / "w19_labels.csv"),
            "w19_rgb.mp4": _sha256_file(root / "video" / "w19_rgb.mp4"),
        },
        "wearable_streams_sha256": {
            fn: rec["sha256"] for fn, rec in
            mmfit_adapter.load_wearable_streams(
                data_root=root, session=spec.SESSION_ID).items()},
        "fold_allocation": "spec.FROZEN_FOLDS (plan Appendix B)",
        "window_geometry": {"window_frames": spec.WINDOW_FRAMES,
                            "stride": spec.WINDOW_STRIDE,
                            "min_stream_samples": spec.MIN_STREAM_SAMPLES},
        "models": spec.MODELS,
        "seed": spec.SEED,
        "bootstrap": {"n": spec.BOOTSTRAP_N, "seed": spec.BOOTSTRAP_SEED,
                      "unit": "label_set"},
        "results_file": str(out_path),
        "results_sha256": _sha256_file(out_path),
        "scope": ("exploratory within-participant single-session; "
                  "no participant-independent, synchronization, or "
                  "robot-transfer claims"),
    }
    (OUT_DIR / "reproducibility_manifest.json").write_text(
        json.dumps(manifest, indent=2))
    print(f"[3f3a.1] wrote {out_path}")
    return all_results


def _matched_population(windows):
    """Windows usable by ALL matched configs (imu+video+hr present)."""
    ids = None
    for cfg in spec.MATCHED_CONFIGS:
        _, cids, _ = features.assemble_matrix(windows, cfg)
        s = set(cids)
        ids = s if ids is None else (ids & s)
    keep = [w for w in windows if w.window_id in ids]
    return keep, sorted(ids)


def _coverage_report(filtered_windows):
    """Per-fold held-out class coverage on the filtered population."""
    out = {}
    for f in (0, 1, 2):
        acts = sorted({w.activity for w in filtered_windows if w.fold == f})
        out[str(f)] = {"n_test_windows": sum(
            1 for w in filtered_windows if w.fold == f),
            "classes": acts,
            "all_8_classes": acts == sorted(spec.RETAINED_ACTIVITIES)}
    return out


def run_matched_e(data_root=None):
    """Protocol-conformant planned-E run on the HR-eligible matched set.

    Configs: A (IMU), C (IMU+RGB), E_IMU_HR_PLANNED (IMU+derived HR) —
    identical windows, identical frozen folds, train+test restricted to the
    matched population. Writes separate artifacts; never overwrites the
    original A-E results.
    """
    root = mmfit_adapter.resolve_data_root(data_root)
    sets = folds.load_label_sets(data_root=root)
    fold_check = folds.validate_frozen_allocation(sets)
    windows, audit = features.build_windows(
        sets, data_root=root,
        video_desc=decode_video_descriptors(data_root=root)[0],
        need_video=True)

    filtered, matched_ids = _matched_population(windows)
    meta = _window_meta(filtered)

    # Verify exact window-ID equality across the three matched configs.
    id_sets = {}
    for cfg in spec.MATCHED_CONFIGS:
        _, cids, _ = features.assemble_matrix(filtered, cfg)
        id_sets[cfg] = set(cids)
    base = id_sets[spec.MATCHED_CONFIGS[0]]
    id_equality = all(s == base for s in id_sets.values())
    if set(matched_ids) != base:
        id_equality = False

    coverage = _coverage_report(filtered)

    results = {"fold_validation": fold_check,
               "matched_population": {
        "n_windows": len(matched_ids),
        "window_ids_sha256": hashlib.sha256(
            "\n".join(matched_ids).encode()).hexdigest(),
        "excluded_hr_missing": audit.get("missing_hr_samples", 0),
        "config_window_id_equality": id_equality,
        "per_config_usable": {c: len(id_sets[c])
                              for c in spec.MATCHED_CONFIGS},
        "fold_coverage": coverage,
        "note": ("train and test restricted to HR-eligible windows; frozen "
                 "fold assignment unchanged; folds not rebalanced")},
        "configs": {}}

    oof_preds = {}
    for cfg in spec.MATCHED_CONFIGS:
        print(f"[3f3a.1-E] running matched config {cfg} ...", flush=True)
        res = run_config(filtered, cfg, meta, collect_preds=True)
        results["configs"][cfg] = res
        for est, entry in res["models"].items():
            oof_preds[(cfg, est)] = entry.pop("oof_predictions", {})

    # Paired comparisons on identical held-out windows, set-level aggregation.
    comparisons = {}
    for est in ("majority", "logreg", "hgb"):
        # E_planned vs A (primary HR-incremental) and vs C (contextual)
        for cmp_name, base_cfg in (("E_vs_A_matched", "A"),
                                   ("E_vs_C_matched", "C")):
            ca, ce = {}, {}
            pa = oof_preds.get((base_cfg, est), {})
            pe = oof_preds.get((spec.E_PLANNED_ID, est), {})
            for wid, p in pa.items():
                w = meta[wid]
                ca.setdefault(f"set{w['set_idx']}", []).append(
                    int(p == w["activity"]))
            for wid, p in pe.items():
                w = meta[wid]
                ce.setdefault(f"set{w['set_idx']}", []).append(
                    int(p == w["activity"]))
            comparisons[f"{est}:{cmp_name}"] = mtr.paired_set_level_delta(
                ca, ce)
    results["paired_comparisons"] = comparisons

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "experiment_results_E_imu_hr_matched.json"
    out_path.write_text(json.dumps(results, indent=2))

    manifest = {
        "milestone": "3F.3A.1_E_IMU_HR_CORRECTION",
        "spec_version": spec.SPEC_VERSION,
        "purpose": ("protocol-conformant planned E = IMU + derived HR; "
                    "matched A/C comparison on identical HR-eligible "
                    "windows; separate artifact, original E run preserved"),
        "resolved_data_root": str(root),
        "matched_population": results["matched_population"],
        "models": spec.MODELS,
        "seed": spec.SEED,
        "bootstrap": {"n": spec.BOOTSTRAP_N, "seed": spec.BOOTSTRAP_SEED,
                      "unit": "label_set"},
        "results_file": str(out_path),
        "results_sha256": _sha256_file(out_path),
        "scope": ("exploratory within-participant single-session; "
                  "derived BPM is not raw PPG; no sync/certification claims"),
    }
    (OUT_DIR / "reproducibility_manifest_E_imu_hr_matched.json").write_text(
        json.dumps(manifest, indent=2))
    print(f"[3f3a.1-E] wrote {out_path}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--skip-video", action="store_true",
                    help="IMU/HR only (A config); skips video decode")
    args = ap.parse_args()
    main(data_root=args.data_root, skip_video=args.skip_video)
