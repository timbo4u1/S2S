#!/usr/bin/env python3
"""6B.6 — DSADS (dev-exposed) per-window audit for the C8 failure.

Re-certifies every valid DSADS window under frozen v1.3 and
candidate 6b.4 (v143) and records, for every deteriorated window,
the full law_details of the failing laws plus raw-window features
needed for pointwise_jerk FP attribution. DSADS is consumed/
development-exposed — this is diagnostic re-analysis, not a new
holdout evaluation.

Output: dsads_window_audit_6b6.jsonl (one row per deteriorated
window) + dsads_window_audit_6b6_summary.json (aggregation check).
"""
import sys, json, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "detector_validity_6b5"))
OUT = Path(__file__).resolve().parent

from dsads_holdout_eval import (load_session, windows_from_session,
                                 certify, view, deteriorated,
                                 SUBJECTS, ACTIVITIES, WIN, FS)
from s2s_standard_v1_3.s2s_physics_v1_4_3 import PhysicsEngineV143
from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine

TIER_RANK = {"GOLD": 3, "SILVER": 2, "BRONZE": 1, "REJECTED": 0}


def window_features(a, g, t):
    """Raw features for FP attribution."""
    dt = np.diff(t) / 1e9
    feats = {
        "n": len(a),
        "fs_eff": float(1.0 / np.median(dt)) if len(dt) else None,
        "dt_min_ms": float(dt.min() * 1000) if len(dt) else None,
        "dt_max_ms": float(dt.max() * 1000) if len(dt) else None,
        "acc_absmax": float(np.abs(a).max()),
        "acc_ptp": float((a.max(0) - a.min(0)).max()),
        "acc_mean": [float(x) for x in a.mean(0)],
        "jerk_max": float(np.abs(np.diff(a, axis=0)).max())
        if len(a) > 1 else 0.0,
        "jerk_p99": float(np.percentile(
            np.abs(np.diff(a, axis=0)).max(1), 99))
        if len(a) > 1 else 0.0,
        "gyro_absmax": float(np.abs(g).max()),
    }
    # per-axis max |first difference| and its index (spike locus)
    if len(a) > 1:
        d1 = np.abs(np.diff(a, axis=0))
        mi = np.unravel_index(np.argmax(d1), d1.shape)
        feats["max_diff_val"] = float(d1[mi])
        feats["max_diff_axis"] = int(mi[1])
        feats["max_diff_idx"] = int(mi[0])
    return feats


def main():
    t0 = time.time()
    rows = []
    summary = {"n_windows": 0, "n_deteriorated": 0,
               "per_subject": {}, "per_session": {}}
    for subj in SUBJECTS:
        for act in ACTIVITIES:
            ts, acc, gyr = load_session(subj, act)
            wins = windows_from_session(ts, acc, gyr)
            s_det = s_n = 0
            for wi, (wa, wg, wt) in enumerate(wins):
                s_n += 1
                v13 = view(certify(PhysicsEngine, wa, wg, wt))
                r43 = certify(PhysicsEngineV143, wa, wg, wt)
                v43 = view(r43)
                det = deteriorated(v13, v43)
                if det:
                    s_det += 1
                    row = {
                        "subject": subj, "activity": act,
                        "window": wi,
                        "tier13": v13["tier"], "tier43": v43["tier"],
                        "failed13": v13["failed"],
                        "failed43": v43["failed"],
                        "na43": v43["na"],
                        "law_details": {
                            l: r43.get("law_details", {}).get(l)
                            for l in v43["failed"]},
                        "features": window_features(wa, wg, wt),
                    }
                    rows.append(row)
            skey = f"{subj}/{act}"
            summary["per_session"][skey] = {
                "windows": s_n, "deteriorated": s_det}
            ps = summary["per_subject"].setdefault(
                subj, {"windows": 0, "deteriorated": 0})
            ps["windows"] += s_n
            ps["deteriorated"] += s_det
            summary["n_windows"] += s_n
            summary["n_deteriorated"] += s_det
            print(f"{skey}: {s_n}w {s_det}det", flush=True)
    with open(OUT / "dsads_window_audit_6b6.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    # FRR + bootstrap identical to eval
    rates = [v["deteriorated"] / v["windows"]
             for v in summary["per_subject"].values()]
    rng = np.random.default_rng(20260716)
    idx = rng.integers(0, len(rates), (10000, len(rates)))
    boots = np.asarray(rates)[idx].mean(1)
    summary["subject_mean_frr"] = float(np.mean(rates))
    summary["ci95"] = [float(np.percentile(boots, 2.5)),
                       float(np.percentile(boots, 97.5))]
    summary["elapsed_s"] = time.time() - t0
    (OUT / "dsads_window_audit_6b6_summary.json").write_text(
        json.dumps(summary, indent=1, default=str))
    print("windows", summary["n_windows"],
          "deteriorated", summary["n_deteriorated"],
          "FRR", summary["subject_mean_frr"], summary["ci95"])


if __name__ == "__main__":
    main()
