#!/usr/bin/env python3
"""7A experiment runner — frozen per ML_SELECTION_PREREGISTRATION_7A.md.

Arms per LOSO fold (held-out subject fully excluded from training,
selection, normalization):
  A  = all label-valid train windows
  B  = |D| uniform-random draws (10 draws x 3 seeds)
  Bstrat = |D| draws matching D's (subject,class) counts (10x3)
  C1 = conventional-filtered pool, natural size (3 seeds)
  C2 = |D| uniform draws from C1 pool (10x3)
  D  = HAL-CONDITIONAL windows (3 seeds)

Model: MLP 54->128->8, SGD lr=0.005, batch=1, 60 epochs,
per-arm-subset z-normalization, seeds {42,43,44}.
"""
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EPOCHS = 60
N_CLASSES = 8
MODEL_SEEDS = [42, 43, 44]
N_DRAWS = 10
BOOT_SEED = 20261213
N_BOOT = 10000
N_PERM = 10000

sys.path.insert(0, str(HERE))


def softmax(logits):
    z = logits - logits.max()
    e = np.exp(z)
    return e / e.sum()


class MLP:
    def __init__(self, n_input, n_hidden, n_output, lr=0.005):
        self.lr = lr
        self.W1 = np.random.randn(n_hidden, n_input) * math.sqrt(2.0 / n_input)
        self.b1 = np.zeros(n_hidden)
        self.W2 = np.random.randn(n_output, n_hidden) * math.sqrt(2.0 / n_hidden)
        self.b2 = np.zeros(n_output)

    def forward(self, x):
        h = np.maximum(0, self.W1 @ x + self.b1)
        return h, self.W2 @ h + self.b2

    def backward(self, x, h, probs, target):
        d = probs - target
        self.W2 -= self.lr * np.outer(d, h)
        self.b2 -= self.lr * d
        dh = (self.W2.T @ d) * (h > 0)
        self.W1 -= self.lr * np.outer(dh, x)
        self.b1 -= self.lr * dh

    def predict_proba(self, x):
        _, logits = self.forward(x)
        return softmax(logits)


def train_mlp(Xtr, ytr, seed):
    np.random.seed(seed)
    m = MLP(Xtr.shape[1], 128, N_CLASSES, lr=0.005)
    for _ in range(EPOCHS):
        for i in np.random.permutation(len(Xtr)):
            h, logits = m.forward(Xtr[i])
            t = np.zeros(N_CLASSES)
            t[ytr[i]] = 1.0
            m.backward(Xtr[i], h, softmax(logits), t)
    return m


def metrics(model, Xte, yte):
    preds = np.array([np.argmax(model.predict_proba(x)) for x in Xte])
    f1s = []
    per_class = {}
    for c in range(N_CLASSES):
        tp = int(np.sum((preds == c) & (yte == c)))
        fp = int(np.sum((preds == c) & (yte != c)))
        fn = int(np.sum((preds != c) & (yte == c)))
        if tp + fp + fn > 0:
            p = tp / (tp + fp + 1e-12)
            r = tp / (tp + fn + 1e-12)
            f1 = 2 * p * r / (p + r + 1e-12)
            f1s.append(f1)
            per_class[c] = float(f1)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    bal = float(np.mean([
        np.mean(preds[yte == c] == c) if np.sum(yte == c) > 0 else 0.0
        for c in range(N_CLASSES)]))
    return {"macro_f1": macro_f1, "balanced_accuracy": bal,
            "accuracy": float(np.mean(preds == yte)),
            "per_class_f1": per_class,
            "worst_class_f1": float(min(f1s)) if f1s else 0.0}


def normalize(Xtr, Xte):
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-8] = 1e-8
    return (Xtr - mu) / sd, (Xte - mu) / sd


def stratified_draw(rng, pool_keys, d_counts):
    """Match D's (subject,class) counts from pool; fill deficits
    randomly from leftovers. pool_keys: list of (subj, cls)."""
    by_key = defaultdict(list)
    for i, k in enumerate(pool_keys):
        by_key[k].append(i)
    chosen, used = [], set()
    for k, need in d_counts.items():
        avail = [i for i in by_key.get(k, []) if i not in used]
        take = avail[:need]
        chosen.extend(take)
        used.update(take)
    deficit = sum(d_counts.values()) - len(chosen)
    if deficit > 0:
        rest = [i for i in range(len(pool_keys)) if i not in used]
        rng.shuffle(rest)
        chosen.extend(rest[:deficit])
    return chosen


def main():
    t0 = time.time()
    # ---- load index (ordered meta per subject) + features ----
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
    excluded = {s: len(data[s]["y"]) for s in data if s not in subjects}
    print(f"subjects with data: {subjects}; empty: {excluded}",
          flush=True)

    all_runs = []
    fold_summaries = []
    manifests = open(HERE / "selection_manifests.jsonl", "w")

    for fold, test_subj in enumerate(subjects):
        train_subs = [s for s in subjects if s != test_subj]
        # build pool: list of (subj, row) in stable order
        pool = []           # (subj, row_idx)
        pool_keys = []      # (subj, class)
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
        Xte = data[test_subj]["X"]
        yte = data[test_subj]["y"]

        hal = np.array([data[s]["meta"][i]["hal_verdict"] == "CONDITIONAL"
                        for s, i in pool])
        conv = np.array([data[s]["meta"][i]["conventional"]["pass"]
                         for s, i in pool])
        D_idx = np.where(hal)[0]
        C1_idx = np.where(conv)[0]
        nD = len(D_idx)
        d_counts = Counter(pool_keys[i] for i in D_idx)

        # ---- arm index sets ----
        arm_sets = {"A": np.arange(len(pool)), "D": D_idx,
                    "C1": C1_idx}
        rngB = np.random.RandomState(5000 + 100 * fold)
        rngS = np.random.RandomState(7000 + 100 * fold)
        rngC = np.random.RandomState(5000 + 100 * fold)  # same as B
        draws = {
            "B": [rngB.choice(len(pool), nD, replace=False)
                  for _ in range(N_DRAWS)],
            "Bstrat": [np.array(stratified_draw(rngS, pool_keys,
                                              d_counts))
                       for _ in range(N_DRAWS)],
            "C2": [rngC.choice(len(C1_idx), nD, replace=False)
                   for _ in range(N_DRAWS)],
        }
        # C2 draws index into C1_idx
        draws["C2"] = [C1_idx[d] for d in draws["C2"]]

        fold_res = {"fold": fold, "test_subject": test_subj,
                    "n_pool": len(pool), "n_D": int(nD),
                    "n_C1": int(len(C1_idx)), "runs": []}

        def run_arm(arm, subset_idx, draw, seed):
            Xs = Xtr_all[subset_idx]
            ys = ytr_all[subset_idx]
            Xn, Ten = normalize(Xs, Xte)
            model = train_mlp(Xn, ys, seed)
            met = metrics(model, Ten, yte)
            rec = {"arm": arm, "draw": draw, "seed": seed, **met,
                   "n_train": int(len(subset_idx))}
            all_runs.append({"fold": fold, "test_subject": test_subj,
                             **rec})
            fold_res["runs"].append(rec)

        # Arm A, C1, D: 3 seeds each
        for arm, idx in (("A", arm_sets["A"]), ("C1", arm_sets["C1"]),
                         ("D", arm_sets["D"])):
            for seed in MODEL_SEEDS:
                run_arm(arm, idx, -1, seed)
        # random arms: draws x seeds
        for arm in ("B", "Bstrat", "C2"):
            for d_i, idx in enumerate(draws[arm]):
                for seed in MODEL_SEEDS:
                    run_arm(arm, idx, d_i, seed)

        # ---- per-subset selection manifests (subset is seed-invariant)
        subsets = {"A": [arm_sets["A"]], "C1": [arm_sets["C1"]],
                   "D": [arm_sets["D"]]}
        for arm in ("B", "Bstrat", "C2"):
            subsets[arm] = draws[arm]
        for arm, idxs in subsets.items():
            for d_i, idx in enumerate(idxs):
                for pi in idx:
                    s, ri = pool[pi]
                    m = data[s]["meta"][ri]
                    manifests.write(json.dumps({
                        "fold": fold, "test_subject": test_subj,
                        "arm": arm, "draw": d_i,
                        "subject": s, "window_index": m["window_index"],
                        "row_start": m["row_start"],
                        "row_end_exclusive": m["row_end_exclusive"],
                        "t_start_s": m["t_start_s"],
                        "t_end_s": m["t_end_s"],
                        "label": m["label"],
                        "hal_verdict": m["hal_verdict"],
                        "conventional_pass": m["conventional"]["pass"],
                        "devices": {k: {"segment_id": v["segment_id"],
                                        "verdict": v["verdict"],
                                        "record_key": v["record_key"],
                                        "passport_ordinal": v["ordinal"],
                                        "content_hash": v["content_hash"]}
                                    for k, v in m["devices"].items()},
                    }) + "\n")

        # per-arm fold means
        arms = defaultdict(list)
        for r in fold_res["runs"]:
            arms[r["arm"]].append(r)
        fsum = {"fold": fold, "test_subject": test_subj,
                "n_pool": len(pool), "n_D": int(nD), "n_C1": int(len(C1_idx)),
                "arms": {}}
        for arm, rs in arms.items():
            pc = defaultdict(list)
            for r in rs:
                for c, v in r["per_class_f1"].items():
                    pc[c].append(v)
            fsum["arms"][arm] = {
                "macro_f1_mean": float(np.mean([r["macro_f1"] for r in rs])),
                "macro_f1_sd": float(np.std([r["macro_f1"] for r in rs])),
                "balanced_acc_mean": float(np.mean([r["balanced_accuracy"] for r in rs])),
                "worst_class_f1_mean": float(np.mean(
                    [r["worst_class_f1"] for r in rs])),
                "per_class_f1_mean": {str(c): float(np.mean(vs))
                                      for c, vs in sorted(pc.items())},
                "n_runs": len(rs)}
        fold_summaries.append(fsum)
        print(f"fold {fold} test={test_subj} done "
              f"({time.time()-t0:.0f}s)", flush=True)

    manifests.close()

    # ---- stats: paired per-fold contrasts ----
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
                          "subjects_empty": excluded},
               "folds": fold_summaries, "runs": all_runs,
               "contrasts": {}}
    for metric in ("macro_f1", "balanced_acc"):
        for a, b in (("D", "B"), ("D", "Bstrat"), ("D", "C2"),
                     ("D", "A"), ("B", "C2"), ("D", "C1")):
            results["contrasts"][f"{a}_vs_{b}_{metric}"] = \
                contrast(a, b, metric)

    out = HERE / "experiment_results_7a.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"wrote {out} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
