#!/usr/bin/env python3
"""Milestone 8.2.7.5 Phase B: selection-utility replication.

Identical policy config to 8.2.7.4 (MLP 18->1024x4->16, Adam lr1e-3,
batch 256, 20k steps, horizon 8, exec 4, /512 norm, max 300 eval
steps). New seeds: train {101..105}, eval {200000..200049}.

Arms I1-I7 built from Phase A detection results + ground truth
(oracle only). Resumable per (arm, seed) in results/results.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DELIV = HERE.parent
DATA = DELIV / "data" / "pusht_v3"
CORRUPT = DELIV / "data" / "pusht_v3_corrupted_314159"
RESULTS = DELIV / "results"

TRAIN_SEEDS = [101, 102, 103, 104, 105]
EVAL_SEEDS = list(range(200000, 200050))
TRAIN_STEPS = 20000
BATCH = 256
LR = 1e-3
HORIZON = 8
EXEC_HORIZON = 4
MAX_EVAL_STEPS = 300
OBS_DIM = 18
ACT_DIM = 2

sys.path.insert(0, str(HERE))


def load_rows(root):
    import pyarrow.parquet as pq
    return pq.read_table(
        root / "data" / "chunk-000" / "file-000.parquet").to_pydict()


def episode_spans(rows):
    spans, cur, start = {}, None, 0
    for i, e in enumerate(rows["episode_index"]):
        if e != cur:
            if cur is not None:
                spans[cur] = (start, i)
            cur, start = e, i
    spans[cur] = (start, len(rows["episode_index"]))
    return spans


def _windows(cols, spans, retain):
    X, Y = [], []
    for e in retain:
        s, t = spans[e]
        for i in range(s, t - HORIZON + 1):
            st = np.concatenate([
                np.asarray(cols["observation.state"][i],
                           dtype=np.float32),
                np.asarray(cols["observation.environment_state"][i],
                           dtype=np.float32)]) / 512.0
            ac = np.asarray(
                [cols["action"][j] for j in range(i, i + HORIZON)],
                dtype=np.float32).reshape(-1) / 512.0
            X.append(st)
            Y.append(ac)
    return np.asarray(X), np.asarray(Y)


def _make_model(seed):
    import torch
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(OBS_DIM, 1024), torch.nn.ReLU(),
        torch.nn.Linear(1024, 1024), torch.nn.ReLU(),
        torch.nn.Linear(1024, 1024), torch.nn.ReLU(),
        torch.nn.Linear(1024, 1024), torch.nn.ReLU(),
        torch.nn.Linear(1024, HORIZON * ACT_DIM))


def _train(X, Y, seed, steps=TRAIN_STEPS):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed % (2**31))
    model = _make_model(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    xt = torch.tensor(X)
    yt = torch.tensor(Y)
    n = xt.shape[0]
    gen = torch.Generator().manual_seed(seed)
    for step in range(steps):
        idx = torch.randint(0, n, (BATCH,), generator=gen)
        loss = torch.nn.functional.mse_loss(model(xt[idx]),
                                            yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 5000 == 0:
            print(f"    step {step} loss {loss.item():.5f}",
                  flush=True)
    return model


def _predict_chunk(model, obs):
    import torch
    with torch.no_grad():
        o = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        a = model(o).squeeze(0).numpy().reshape(HORIZON, ACT_DIM)
    return a * 512.0


def _evaluate(model, seeds=EVAL_SEEDS):
    import gymnasium as gym
    import gym_pusht  # noqa: F401
    env = gym.make("gym_pusht/PushT-v0",
                   obs_type="environment_state_agent_pos",
                   render_mode=None)
    try:
        recs = []
        for s in seeds:
            obs, info = env.reset(seed=s)
            max_cov = 0.0
            steps = 0
            terminated = False
            while not terminated and steps < MAX_EVAL_STEPS:
                o = np.concatenate([
                    np.asarray(obs["agent_pos"], dtype=np.float32),
                    np.asarray(obs["environment_state"],
                               dtype=np.float32)]) / 512.0
                chunk = _predict_chunk(model, o)
                for k in range(EXEC_HORIZON):
                    act = np.clip(chunk[k], 0, 512).astype(
                        np.float32)
                    obs, rew, terminated, trunc, info = env.step(act)
                    steps += 1
                    max_cov = max(max_cov,
                                  float(info["coverage"]))
                    if terminated:
                        break
                if terminated:
                    break
            recs.append({"seed": s, "max_coverage": max_cov,
                         "success": bool(max_cov >= 0.95),
                         "steps": steps})
        return recs
    finally:
        env.close()


def _summarize(recs):
    cov = [r["max_coverage"] for r in recs]
    suc = [r["success"] for r in recs]
    return {"n": len(recs),
            "success_rate": sum(suc) / len(suc),
            "mean_max_coverage": float(np.mean(cov)),
            "coverage_std": float(np.std(cov))}


def _random_matched(all_eps, spans, remove_set, seed, tag):
    """Pre-registered procedure (same as 8.2.7.4): 5000 seeded
    candidate subsets of size |remove_set|, minimize removed-row
    difference, lexicographic tie-break."""
    rng = np.random.default_rng(seed)
    target_rows = sum(spans[e][1] - spans[e][0] for e in remove_set)
    k = len(remove_set)
    best, best_key = None, None
    eps_arr = np.array(sorted(all_eps))
    for _ in range(5000):
        sub = sorted(int(x) for x in rng.choice(eps_arr, size=k,
                                                replace=False))
        rows = sum(spans[e][1] - spans[e][0] for e in sub)
        key = (abs(rows - target_rows), sub)
        if best_key is None or key < best_key:
            best_key, best = key, sub
    meta = {"procedure": "5000 seeded candidates, min |rows diff|, "
                       "lexicographic tie-break",
            "seed": seed, "tag": tag,
            "target_removed_rows": target_rows,
            "chosen_removed_rows": sum(
                spans[e][1] - spans[e][0] for e in best),
            "matched_to": sorted(remove_set)}
    return best, meta


def build_arms():
    det = json.loads((RESULTS / "detection_results.json")
                     .read_text())
    truth = {int(k): v for k, v in json.loads(
        (RESULTS / "ground_truth_corruption_map.json")
        .read_text())["map"].items()}
    spans = episode_spans(load_rows(CORRUPT))
    all_eps = sorted(spans)

    g1 = set(det["g1_s2s_constant_only"]["tp"]
             + det["g1_s2s_constant_only"]["fp"])
    g3 = set(det["g3_combined"]["tp"]
             + det["g3_combined"]["fp"])
    oracle = sorted(truth)

    r3, m3 = _random_matched(all_eps, spans, sorted(g1), 778001,
                             "random_matched_constant")
    r6, m6 = _random_matched(all_eps, spans, sorted(g3), 778002,
                             "random_matched_combined")

    def rows_of(eps):
        return sum(spans[e][1] - spans[e][0] for e in eps)

    arms = {
        "clean_full": {"dataset": "clean", "retain": all_eps,
                       "remove": [],
                       "note": "all ORIGINAL episodes"},
        "corrupted_none": {"dataset": "corrupted", "retain": all_eps,
                           "remove": [],
                           "note": "all corrupted episodes kept"},
        "s2s_constant_only": {
            "dataset": "corrupted",
            "retain": [e for e in all_eps if e not in g1],
            "remove": sorted(g1),
            "note": "G1: 18-channel all-CONSTANT rule"},
        "random_matched_constant": {
            "dataset": "corrupted",
            "retain": [e for e in all_eps if e not in r3],
            "remove": r3, "note": m3},
        "s2s_combined": {
            "dataset": "corrupted",
            "retain": [e for e in all_eps if e not in g3],
            "remove": sorted(g3),
            "note": "G3 union (experimental combined diagnostic "
                    "selector; NOT official training_selection API)"},
        "random_matched_combined": {
            "dataset": "corrupted",
            "retain": [e for e in all_eps if e not in r6],
            "remove": r6, "note": m6},
        "synthetic_oracle_all": {
            "dataset": "corrupted",
            "retain": [e for e in all_eps if e not in oracle],
            "remove": oracle,
            "note": "synthetic_oracle_all: hidden ground-truth map"},
    }
    arm_rows = {}
    for name, a in arms.items():
        arm_rows[name] = {
            "dataset": a["dataset"],
            "n_episodes": len(a["retain"]),
            "retained_rows": rows_of(a["retain"]),
            "removed_episodes": len(a["remove"]),
            "removed_rows": rows_of(a["remove"]),
        }
    out = {"arms": {k: {"retain": v["retain"], "remove": v["remove"],
                        "dataset": v["dataset"], "note": v["note"]}
                    for k, v in arms.items()},
           "arm_rows": arm_rows}
    (RESULTS / "arms_phase_b.json").write_text(json.dumps(out,
                                                        indent=1))
    return out["arms"]


def stage_train():
    import torch  # noqa
    arms = json.loads((RESULTS / "arms_phase_b.json")
                      .read_text())["arms"] \
        if (RESULTS / "arms_phase_b.json").exists() \
        else build_arms()
    cols_clean = load_rows(DATA)
    cols_corr = load_rows(CORRUPT)
    spans = episode_spans(cols_clean)
    out_path = RESULTS / "results.json"
    results = json.loads(out_path.read_text()) \
        if out_path.exists() else {"arms": {}, "config": {
            "train_steps": TRAIN_STEPS, "batch": BATCH, "lr": LR,
            "horizon": HORIZON, "exec_horizon": EXEC_HORIZON,
            "max_eval_steps": MAX_EVAL_STEPS,
            "train_seeds": TRAIN_SEEDS, "eval_seeds": EVAL_SEEDS,
            "success_threshold": 0.95,
            "corruption_seed": 314159,
            "model": "MLP 18->1024x4->16 ReLU, MSE, Adam lr1e-3 "
                     "(identical to 8.2.7.4 frozen config)",
            "obs_norm": "/512", "act_norm": "/512"}}
    results.setdefault("arms", {})

    if "untrained_floor" not in results["arms"]:
        print("evaluating untrained floor...", flush=True)
        model = _make_model(999)
        recs = _evaluate(model)
        results["arms"]["untrained_floor"] = {
            "summary": _summarize(recs), "rollouts": recs}
        out_path.write_text(json.dumps(results, indent=1))
        print("floor:", results["arms"]["untrained_floor"]
              ["summary"], flush=True)

    for arm, spec in arms.items():
        retain = spec["retain"]
        cols = cols_clean if spec["dataset"] == "clean" else cols_corr
        X, Y = _windows(cols, spans, retain)
        print(f"arm {arm}: {len(retain)} eps, {X.shape[0]} windows",
              flush=True)
        arm_res = results["arms"].setdefault(arm, {"seeds": {}})
        for seed in TRAIN_SEEDS:
            key = str(seed)
            if key in arm_res["seeds"]:
                continue
            print(f"  training {arm} seed {seed}...", flush=True)
            model = _train(X, Y, seed)
            recs = _evaluate(model)
            arm_res["seeds"][key] = {
                "summary": _summarize(recs), "rollouts": recs}
            out_path.write_text(json.dumps(results, indent=1))
            print(f"  {arm} seed {seed}: "
                  f"success={arm_res['seeds'][key]['summary']['success_rate']:.3f} "
                  f"cov={arm_res['seeds'][key]['summary']['mean_max_coverage']:.3f}",
                  flush=True)
    print("train stage complete")


def stage_report():
    results = json.loads((RESULTS / "results.json").read_text())
    arms = json.loads((RESULTS / "arms_phase_b.json")
                      .read_text())
    summary = {}
    print("\n=== per-arm success rates ===")
    for arm, a in results["arms"].items():
        if arm == "untrained_floor":
            s = a["summary"]
            summary[arm] = s
            print(f"{arm:26s} success={s['success_rate']:.3f} "
                  f"cov={s['mean_max_coverage']:.3f}")
            continue
        seeds = a.get("seeds", {})
        if not seeds:
            continue
        sr = [v["summary"]["success_rate"] for v in seeds.values()]
        cv = [v["summary"]["mean_max_coverage"]
              for v in seeds.values()]
        summary[arm] = {"success_rate_mean": float(np.mean(sr)),
                        "success_rate_std": float(np.std(sr)),
                        "coverage_mean": float(np.mean(cv)),
                        "per_seed": sr}
        print(f"{arm:26s} success={np.mean(sr):.3f}±{np.std(sr):.3f} "
              f"cov={np.mean(cv):.3f} per-seed={[round(x,2) for x in sr]}")
    pairs = [("s2s_combined", "random_matched_combined"),
             ("s2s_constant_only", "random_matched_constant")]
    paired = {}
    for s_arm, r_arm in pairs:
        if s_arm in summary and r_arm in summary:
            diffs = [s - r for s, r in zip(
                summary[s_arm]["per_seed"],
                summary[r_arm]["per_seed"])]
            paired[s_arm] = {"vs": r_arm, "diffs": diffs,
                             "mean_diff": float(np.mean(diffs)),
                             "wins": sum(1 for d in diffs if d > 0)}
            print(f"paired {s_arm}-{r_arm}: diffs="
                  f"{[round(d,3) for d in diffs]} "
                  f"mean={np.mean(diffs):.3f} wins={paired[s_arm]['wins']}/5")
    out = {"arm_summary": summary, "arm_rows": arms["arm_rows"],
           "paired": paired}
    (RESULTS / "summary_phase_b.json").write_text(
        json.dumps(out, indent=1))


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "train"
    if stage == "arms":
        build_arms()
    elif stage == "train":
        stage_train()
    elif stage == "report":
        stage_report()


if __name__ == "__main__":
    main()
