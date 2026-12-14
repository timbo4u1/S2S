#!/usr/bin/env python3
"""7A.2 randomized Bstrat control — EXPLORATORY follow-up.

Corrects the defective deterministic stratified_draw in
run_experiment_7a.py (avail[:need] always took the temporal
prefix; all 10 "draws" were identical subsets).

Design: identical to Arm B / original Bstrat — 10 independent
subset draws x 3 model seeds = 30 runs per fold, 240 runs total
across the same 8 LOSO folds. Comparator arms (D, B) are NOT
rerun; existing 7A results are the fixed reference.

Sampling: within each (subject, class) stratum, candidate pool
windows are shuffled with a reproducible RNG and `need` windows
are taken uniformly without replacement. No temporal position is
used as a selection feature.
"""
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PARENT / "ml_selection_7a"))

from run_experiment_7a import (  # noqa: E402
    EPOCHS, MODEL_SEEDS, N_CLASSES, N_DRAWS,
    metrics, normalize, train_mlp)

OUT_DIR = HERE
MASTER_SEED_BASE = 9100          # fold rng: 9100 + 100*fold
DRAW_SEED_BASE_NOTE = "child seeds drawn from fold rng"


def stratified_draw_random(rng, pool_keys, d_counts):
    """Uniform without-replacement within each (subj,class)
    stratum. Returns pool indices; size == sum(d_counts.values())."""
    by_key = defaultdict(list)
    for i, k in enumerate(pool_keys):
        by_key[k].append(i)
    chosen = []
    for k, need in d_counts.items():
        avail = by_key.get(k, [])
        if need > len(avail):          # cannot happen: D subset of pool
            raise ValueError(f"stratum {k} need {need} > avail {len(avail)}")
        perm = rng.permutation(len(avail))[:need]
        chosen.extend(avail[j] for j in perm)
    if len(chosen) != sum(d_counts.values()):
        raise AssertionError("size mismatch")
    return chosen


def temporal_positions(meta_by_subj):
    """rank-based temporal fraction per subject (0..1)."""
    pos = {}
    for s, metas in meta_by_subj.items():
        order = sorted(range(len(metas)),
                       key=lambda i: metas[i]["t_start_s"])
        n = len(order)
        for rank, i in enumerate(order):
            pos[(s, i)] = rank / max(n - 1, 1)
    return pos


def main():
    t0 = time.time()
    meta = defaultdict(list)
    for line in open(PARENT / "ml_selection_7a" / "windows_index.jsonl"):
        m = json.loads(line)
        meta[m["subject"]].append(m)
    data = {}
    for s in sorted(meta):
        z = np.load(PARENT / "ml_selection_7a" / f"features_{s}.npz")
        X, y = z["X"].astype(np.float64), z["y"]
        assert len(meta[s]) == len(y)
        data[s] = {"X": X, "y": y, "meta": meta[s]}
    subjects = sorted(s for s in data if len(data[s]["y"]) > 0)
    print(f"subjects: {subjects}", flush=True)

    all_runs, fold_summaries, draw_details = [], [], []
    man = open(OUT_DIR / "bstrat_random_manifests.jsonl", "w")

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

        hal = np.array([data[s]["meta"][i]["hal_verdict"] == "CONDITIONAL"
                        for s, i in pool])
        D_idx = np.where(hal)[0]
        nD = len(D_idx)
        d_counts = Counter(pool_keys[i] for i in D_idx)

        # ---- randomized draws: 10 independent subsets ----
        master = np.random.RandomState(MASTER_SEED_BASE + 100 * fold)
        draws, draw_seeds, draw_stats = [], [], []
        tpos = temporal_positions({s: data[s]["meta"] for s in train_subs})
        for d_i in range(N_DRAWS):
            child_seed = int(master.randint(0, 2 ** 31 - 1))
            rng = np.random.RandomState(child_seed)
            idx = np.array(stratified_draw_random(rng, pool_keys, d_counts))
            draws.append(idx)
            draw_seeds.append(child_seed)
            fr = [tpos[pool[j]] for j in idx]
            draw_stats.append({
                "draw": d_i, "seed": child_seed,
                "n_windows": int(len(idx)),
                "mean_temporal_fracpos": float(np.mean(fr)),
                "fracpos_quartiles": [float(np.percentile(fr, q))
                                      for q in (0, 25, 50, 75, 100)]})
            # verify exact (subject,class) match to D
            got = Counter(pool_keys[j] for j in idx)
            assert got == d_counts, f"fold {fold} draw {d_i} mismatch"
            assert len(set(idx.tolist())) == len(idx)

        fold_res = {"fold": fold, "test_subject": test_subj,
                    "n_pool": len(pool), "n_D": int(nD),
                    "draw_seeds": draw_seeds, "draw_stats": draw_stats,
                    "runs": []}

        for d_i, idx in enumerate(draws):
            for seed in MODEL_SEEDS:
                Xs = Xtr_all[idx]
                ys = ytr_all[idx]
                Xn, Ten = normalize(Xs, Xte)
                model = train_mlp(Xn, ys, seed)
                met = metrics(model, Ten, yte)
                rec = {"arm": "BstratR", "draw": d_i, "seed": seed,
                       **met, "n_train": int(len(idx))}
                all_runs.append({"fold": fold,
                                 "test_subject": test_subj, **rec})
                fold_res["runs"].append(rec)
            # selection manifest for the subset (seed-invariant)
            for j in idx:
                s, ri = pool[j]
                m = data[s]["meta"][ri]
                man.write(json.dumps({
                    "milestone": "7A.2", "arm": "BstratR",
                    "fold": fold, "test_subject": test_subj,
                    "draw": d_i, "draw_seed": draw_seeds[d_i],
                    "model_seeds": MODEL_SEEDS,
                    "subject": s, "window_index": m["window_index"],
                    "row_start": m["row_start"],
                    "row_end_exclusive": m["row_end_exclusive"],
                    "t_start_s": m["t_start_s"],
                    "t_end_s": m["t_end_s"],
                    "label": m["label"],
                    "hal_verdict": m["hal_verdict"],
                    "temporal_fracpos": tpos[(s, ri)],
                    "devices": {k: {"segment_id": v["segment_id"],
                                    "verdict": v["verdict"],
                                    "record_key": v["record_key"],
                                    "passport_ordinal": v["ordinal"],
                                    "content_hash": v["content_hash"]}
                                for k, v in m["devices"].items()},
                }) + "\n")
        print(f"fold {fold} test={test_subj} done "
              f"({time.time()-t0:.0f}s)", flush=True)
        draw_details.append({
            "fold": fold, "test_subject": test_subj,
            "n_pool": len(pool), "n_D": int(nD),
            "draw_seeds": draw_seeds,
            "draw_stats": draw_stats})
    man.close()

    # per-fold summaries (mean over draws x seeds)
    for fr in [r for r in all_runs]:
        pass
    folds = []
    for f in range(len(subjects)):
        rs = [r for r in all_runs if r["fold"] == f]
        pc = defaultdict(list)
        for r in rs:
            for c, v in r["per_class_f1"].items():
                pc[c].append(v)
        folds.append({
            "fold": f, "test_subject": subjects[f],
            "macro_f1_mean": float(np.mean([r["macro_f1"] for r in rs])),
            "macro_f1_sd": float(np.std([r["macro_f1"] for r in rs])),
            "balanced_acc_mean": float(np.mean(
                [r["balanced_accuracy"] for r in rs])),
            "worst_class_f1_mean": float(np.mean(
                [r["worst_class_f1"] for r in rs])),
            "per_class_f1_mean": {str(c): float(np.mean(vs))
                                  for c, vs in sorted(pc.items())},
            "n_runs": len(rs)})

    # ---- exploratory stats vs fixed 7A results ----
    ref = json.loads((PARENT / "ml_selection_7a" /
                      "experiment_results_7a.json").read_text())
    d_means = {f["test_subject"]: f["arms"]["D"]["macro_f1_mean"]
               for f in ref["folds"]}
    b_means = {f["test_subject"]: f["arms"]["B"]["macro_f1_mean"]
               for f in ref["folds"]}
    rng = np.random.RandomState(20261214)
    BOOT, PERM = 10000, 10000

    def contrast(name, ref_means):
        d = np.array([fr["macro_f1_mean"] - ref_means[fr["test_subject"]]
                      for fr in folds])
        boots = [d[rng.randint(0, len(d), len(d))].mean()
                 for _ in range(BOOT)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        cnt = sum(1 for _ in range(PERM)
                  if abs((d * rng.choice([-1, 1], len(d))).mean())
                  >= abs(d.mean()))
        return {"contrast": name,
                "mean_diff": float(d.mean()),
                "ci95": [float(lo), float(hi)],
                "perm_p": float((cnt + 1) / (PERM + 1)),
                "per_fold_diffs": [float(x) for x in d],
                "per_fold_bstratr": [fr["macro_f1_mean"] for fr in folds],
                "per_fold_reference": [ref_means[fr["test_subject"]]
                                       for fr in folds]}

    results = {
        "classification": "EXPLORATORY — follow-up to observed "
                          "secondary result; not preregistered",
        "config": {"epochs": EPOCHS, "n_classes": N_CLASSES,
                   "model_seeds": MODEL_SEEDS, "n_draws": N_DRAWS,
                   "n_subset_draws_per_fold": N_DRAWS,
                   "n_runs_total": len(all_runs),
                   "master_seed_base": MASTER_SEED_BASE,
                   "draw_seed_derivation": DRAW_SEED_BASE_NOTE,
                   "subjects": subjects},
        "draw_details": draw_details,
        "folds": folds,
        "runs": all_runs,
        "contrasts": {"BstratR_vs_D": contrast("BstratR_vs_D", d_means),
                      "BstratR_vs_B": contrast("BstratR_vs_B", b_means)},
    }
    (OUT_DIR / "bstrat_random_results_7a2.json").write_text(
        json.dumps(results, indent=1))
    print(json.dumps(results["contrasts"], indent=1)[:3000])
    print(f"total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
