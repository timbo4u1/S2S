#!/usr/bin/env python3
"""7A.3 replication runner — frozen per
ML_SELECTION_PREREGISTRATION_7A3.md.

Independent dataset: RealWorld HAR 2016 (15 subjects, 8 activity
sessions, chest/forearm/shin merged acc+gyro streams, 128-sample
non-overlapping temporal windows).

Arms per LOSO fold (held-out subject fully excluded from training,
selection, normalization):
  A  = all label-valid train windows            (3 seeds)
  B  = |D| uniform-random draws                 (10 draws x 3)
  C  = conventional-filtered pool, natural size (3 seeds)
  D  = HAL-CONDITIONAL windows                  (3 seeds)
  E  = |D| composition-matched random draws     (10 draws x 3)

E sampling: uniform without replacement within each
(subject,class) stratum matching D's exact counts — the
corrected BstratR procedure from 7A.2. Temporal position is
never a selection feature.

Model: identical to 7A — MLP 54->128->8, SGD lr=0.005, batch=1,
60 epochs, per-arm-subset z-normalization, seeds {42,43,44}.
"""
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ml_selection_7a2"))
sys.path.insert(0, str(HERE.parent / "ml_selection_7a"))

from run_experiment_7a import (  # noqa: E402
    EPOCHS, MODEL_SEEDS, N_CLASSES, N_DRAWS,
    metrics, normalize, train_mlp)
from run_bstrat_random_7a2 import (  # noqa: E402
    stratified_draw_random, temporal_positions)

BOOT_SEED = 20261213
N_BOOT = 10000
N_PERM = 10000
MASTER_SEED_BASE = 9100   # per-fold rng for E child seeds


def main():
    t0 = time.time()
    meta = defaultdict(list)
    for line in open(HERE / "windows_index.jsonl"):
        m = json.loads(line)
        meta[m["subject"]].append(m)
    data = {}
    for s in sorted(meta):
        z = np.load(HERE / f"features_{s}.npz")
        X, y = z["X"].astype(np.float64), z["y"]
        assert len(meta[s]) == len(y), (s, len(meta[s]), len(y))
        assert all(meta[s][i]["label"] == int(y[i])
                   for i in range(len(y)))
        data[s] = {"X": X, "y": y, "meta": meta[s]}
    subjects = sorted(s for s in data if len(data[s]["y"]) > 0)
    excluded = {s: len(data[s]["y"]) for s in data
                if s not in subjects}
    print(f"subjects with data: {subjects}; empty: {excluded}",
          flush=True)

    all_runs, fold_summaries = [], []
    manifests = open(HERE / "selection_manifests_7a3.jsonl", "w")

    for fold, test_subj in enumerate(subjects):
        train_subs = [s for s in subjects if s != test_subj]
        pool, pool_keys = [], []
        Xtr_all, ytr_all = [], []
        for s in train_subs:
            d = data[s]
            for i in range(len(d["y"])):
                pool.append((s, i))
                pool_keys.append((s, int(d["y"][i])))
                Xtr_all.append(d["X"][i])
                ytr_all.append(int(d["y"][i]))
        Xtr_all = np.asarray(Xtr_all)
        ytr_all = np.asarray(ytr_all)
        Xte, yte = data[test_subj]["X"], data[test_subj]["y"]

        hal = np.array([data[s]["meta"][i]["hal_verdict"]
                        == "CONDITIONAL" for s, i in pool])
        conv = np.array([data[s]["meta"][i]["conventional"]["pass"]
                         for s, i in pool])
        D_idx = np.where(hal)[0]
        C_idx = np.where(conv)[0]
        nD = len(D_idx)
        d_counts = Counter(pool_keys[i] for i in D_idx)

        # ---- draws ----
        rngB = np.random.RandomState(5000 + 100 * fold)
        draws_B = [rngB.choice(len(pool), nD, replace=False)
                   for _ in range(N_DRAWS)]
        master = np.random.RandomState(MASTER_SEED_BASE + 100 * fold)
        draws_E, draw_seeds, draw_stats = [], [], []
        tpos = temporal_positions(
            {s: data[s]["meta"] for s in train_subs})
        for d_i in range(N_DRAWS):
            child_seed = int(master.randint(0, 2 ** 31 - 1))
            rng = np.random.RandomState(child_seed)
            idx = np.array(stratified_draw_random(
                rng, pool_keys, d_counts))
            draws_E.append(idx)
            draw_seeds.append(child_seed)
            fr = [tpos[pool[j]] for j in idx]
            draw_stats.append({
                "draw": d_i, "seed": child_seed,
                "n_windows": int(len(idx)),
                "mean_temporal_fracpos": float(np.mean(fr)),
                "fracpos_deciles": [
                    float(np.mean(np.asarray(fr) <= q / 10))
                    for q in range(1, 11)]})
            got = Counter(pool_keys[j] for j in idx)
            assert got == d_counts, \
                f"fold {fold} draw {d_i} composition mismatch"
            assert len(set(idx.tolist())) == len(idx)
        # D temporal profile for comparison
        frD = [tpos[pool[j]] for j in D_idx]
        d_stats = {
            "n_windows": int(nD),
            "mean_temporal_fracpos": float(np.mean(frD)),
            "fracpos_deciles": [
                float(np.mean(np.asarray(frD) <= q / 10))
                for q in range(1, 11)]}

        fold_res = {"fold": fold, "test_subject": test_subj,
                    "n_pool": int(len(pool)), "n_D": int(nD),
                    "n_C": int(len(C_idx)),
                    "e_draw_seeds": draw_seeds,
                    "e_draw_stats": draw_stats, "d_stats": d_stats,
                    "runs": []}

        def run_arm(arm, subset_idx, draw, seed):
            Xs = Xtr_all[subset_idx]
            ys = ytr_all[subset_idx]
            Xn, Ten = normalize(Xs, Xte)
            model = train_mlp(Xn, ys, seed)
            met = metrics(model, Ten, yte)
            rec = {"arm": arm, "draw": draw, "seed": seed, **met,
                   "n_train": int(len(subset_idx))}
            all_runs.append({"fold": fold,
                             "test_subject": test_subj, **rec})
            fold_res["runs"].append(rec)

        for arm, idx in (("A", np.arange(len(pool))),
                         ("C", C_idx), ("D", D_idx)):
            for seed in MODEL_SEEDS:
                run_arm(arm, idx, -1, seed)
        for arm, draws in (("B", draws_B), ("E", draws_E)):
            for d_i, idx in enumerate(draws):
                for seed in MODEL_SEEDS:
                    run_arm(arm, idx, d_i, seed)

        # ---- selection manifests (subset is seed-invariant) ----
        subsets = {"A": [np.arange(len(pool))], "C": [C_idx],
                   "D": [D_idx], "B": draws_B, "E": draws_E}
        for arm, idxs in subsets.items():
            for d_i, idx in enumerate(idxs):
                for pi in idx:
                    s, ri = pool[pi]
                    m = data[s]["meta"][ri]
                    manifests.write(json.dumps({
                        "fold": fold, "test_subject": test_subj,
                        "arm": arm, "draw": d_i,
                        "subject": s,
                        "window_index": m["window_index"],
                        "session": m["session"],
                        "ordinal": m["ordinal"],
                        "t_start_s": m["t_start_s"],
                        "t_end_s": m["t_end_s"],
                        "label": m["label"],
                        "hal_verdict": m["hal_verdict"],
                        "conventional_pass":
                            m["conventional"]["pass"],
                        "devices": {
                            k: {"segment_id": v["segment_id"],
                                "verdict": v["verdict"]}
                            for k, v in m["devices"].items()},
                    }) + "\n")

        arms = defaultdict(list)
        for r in fold_res["runs"]:
            arms[r["arm"]].append(r)
        fsum = {"fold": fold, "test_subject": test_subj,
                "n_pool": fold_res["n_pool"], "n_D": fold_res["n_D"],
                "n_C": fold_res["n_C"], "arms": {}}
        for arm, rs in arms.items():
            pc = defaultdict(list)
            for r in rs:
                for c, v in r["per_class_f1"].items():
                    pc[c].append(v)
            fsum["arms"][arm] = {
                "macro_f1_mean": float(np.mean(
                    [r["macro_f1"] for r in rs])),
                "macro_f1_sd": float(np.std(
                    [r["macro_f1"] for r in rs])),
                "balanced_acc_mean": float(np.mean(
                    [r["balanced_accuracy"] for r in rs])),
                "worst_class_f1_mean": float(np.mean(
                    [r["worst_class_f1"] for r in rs])),
                "per_class_f1_mean": {
                    str(c): float(np.mean(vs))
                    for c, vs in sorted(pc.items())},
                "n_runs": len(rs)}
        fold_summaries.append(fsum)
        print(f"fold {fold} test={test_subj} done "
              f"({time.time()-t0:.0f}s)", flush=True)

    manifests.close()

    def series(arm, metric):
        return np.array([f["arms"][arm][f"{metric}_mean"]
                         for f in fold_summaries])

    def contrast(a, b, metric):
        d = series(a, metric) - series(b, metric)
        rng = np.random.RandomState(BOOT_SEED)
        boots = [d[rng.randint(0, len(d), len(d))].mean()
                 for _ in range(N_BOOT)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rng2 = np.random.RandomState(BOOT_SEED)
        cnt = 0
        for _ in range(N_PERM):
            s = rng2.choice([-1, 1], len(d))
            if abs((d * s).mean()) >= abs(d.mean()):
                cnt += 1
        return {"mean_diff": float(d.mean()),
                "ci95": [float(lo), float(hi)],
                "perm_p": float((cnt + 1) / (N_PERM + 1)),
                "per_fold_diffs": [float(x) for x in d]}

    results = {"config": {"epochs": EPOCHS, "n_classes": N_CLASSES,
                          "model_seeds": MODEL_SEEDS,
                          "n_draws": N_DRAWS,
                          "boot_seed": BOOT_SEED,
                          "subjects_with_data": subjects,
                          "subjects_empty": excluded,
                          "dataset": "realworld2016"},
               "folds": fold_summaries, "runs": all_runs,
               "contrasts": {}}
    for metric in ("macro_f1", "balanced_acc"):
        for a, b in (("D", "E"), ("D", "B"), ("D", "C"), ("D", "A"),
                     ("B", "E")):
            results["contrasts"][f"{a}_vs_{b}_{metric}"] = \
                contrast(a, b, metric)

    out = HERE / "experiment_results_7a3.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"wrote {out} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
