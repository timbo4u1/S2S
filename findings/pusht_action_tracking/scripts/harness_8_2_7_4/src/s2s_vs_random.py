#!/usr/bin/env python3
"""S2S-vs-random-vs-oracle PushT selection-utility experiment (8.2.7.4).

Corrected harness implementing the pre-registered protocol:
  - exact frozen wheel s2s_admission-0.2.0rc1 (sha256 verified)
  - pinned LeRobot v3 PushT dataset (commit ace8c161...)
  - episode-localized s2s.signal_diagnostics.v1.1 on the FULL dataset
  - pre-registered 18-channel all-CONSTANT removal rule (experiment-
    specific selector built on S2S evidence; NOT a production policy)
  - corruption seed separate from training seeds
  - documented temporal interpolation (np.interp), NOT np.resize
  - random arm matched by episode count AND removed-row volume via a
    pre-registered deterministic candidate procedure
  - clean_full reference arm added
  - simulator success = max coverage >= 0.95, reported separately from
    mean max coverage
  - paired training seeds and identical eval seeds across arms
  - envs closed cleanly

NOTE: the "supplied s2s_vs_random.py" referenced by the milestone was
not present on this machine; this harness was authored to the
milestone's registered configuration. The official S2S selection API
(training_selection.select_episodes) consumes admission-manifest
verdicts, NOT signal diagnostics -> arm F6 is reported NOT_AVAILABLE.

Stages:
  python s2s_vs_random.py verify     # wheel+dataset pins
  python s2s_vs_random.py prepare    # corrupt + diagnose + select arms
  python s2s_vs_random.py train      # train+eval all arms (resumable)
  python s2s_vs_random.py report     # aggregate results.json summary
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DELIV = HERE.parent
DATA = DELIV / "data" / "pusht_v3"
CORRUPT = DELIV / "data" / "pusht_v3_corrupted"
RESULTS = DELIV / "results"
WHEEL = DELIV / "wheel_ref" / "s2s_admission-0.2.0rc1-py3-none-any.whl"
WHEEL_SHA256 = ("eea52ac32d0814917ddf116c1e7baab809e095d4944eb7d1761b"
                "024e3eb3f4f3")
HF_COMMIT = "ace8c161a68bc025c21a5f29f85b86a9a2c5e64b"

CORRUPTION_SEED = 20261228          # fixed, separate from train seeds
TRAIN_SEEDS = [0, 1, 2, 3, 4]
EVAL_SEEDS = list(range(50))        # identical reset seeds every arm
TRAIN_STEPS = 20000
BATCH = 256
LR = 1e-3
HORIZON = 8
EXEC_HORIZON = 4
MAX_EVAL_STEPS = 300
OBS_DIM = 18                        # 2 state + 16 env_state
ACT_DIM = 2
CORRUPT_FRACTION = 0.40
FAULTS = ["frozen_observation", "zeroed_observation",
          "temporal_action_shift", "cross_episode_action_substitution"]
OBS_FEATURES = ["observation.state", "observation.environment_state"]
N_OBS_CHANNELS = 18                  # 2 + 16


# ---------------------------------------------------------------------------
# stage: verify
# ---------------------------------------------------------------------------
def stage_verify():
    import pyarrow.parquet as pq
    ok = True
    wh = Path(WHEEL)
    if not wh.is_file():
        # fall back to the audited wheel inside the 8.2.8.5 archive dir
        wh = Path.home() / ("s2s_dataset_discovery/"
                            "lerobot_release_candidate_8_2_8_5/wheel/"
                            "s2s_admission-0.2.0rc1-py3-none-any.whl")
    h = hashlib.sha256(wh.read_bytes()).hexdigest()
    print(f"wheel: {wh}")
    print(f"wheel sha256: {h}")
    print(f"wheel sha256 match: {h == WHEEL_SHA256}")
    ok &= (h == WHEEL_SHA256)
    import importlib.metadata as im
    ver = im.version("s2s-admission")
    import s2s_admission.lerobot_v3 as lv
    print(f"installed s2s-admission: {ver}")
    print(f"module path: {lv.__file__}")
    print(f"version ok: {ver == '0.2.0rc1'}")
    ok &= (ver == "0.2.0rc1")
    info = json.loads((DATA / "meta" / "info.json").read_text())
    print("codebase_version:", info["codebase_version"])
    print("total_episodes:", info["total_episodes"],
          "total_frames:", info["total_frames"])
    ok &= info["codebase_version"] == "v3.0"
    feats = info["features"]
    ok &= (feats["observation.state"]["shape"] == [2]
           and feats["observation.environment_state"]["shape"] == [16]
           and feats["action"]["shape"] == [2])
    t = pq.read_table(DATA / "data" / "chunk-000" / "file-000.parquet")
    print("data rows:", t.num_rows, "cols:", t.schema.names)
    print(f"VERIFY {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# dataset IO
# ---------------------------------------------------------------------------
def load_rows(root):
    import pyarrow.parquet as pq
    t = pq.read_table(
        root / "data" / "chunk-000" / "file-000.parquet")
    return t.to_pydict()


def episode_spans(rows):
    """episode_index -> (start, end) row positions (contiguous)."""
    spans = {}
    cur, start = None, 0
    for i, e in enumerate(rows["episode_index"]):
        if e != cur:
            if cur is not None:
                spans[cur] = (start, i)
            cur, start = e, i
    spans[cur] = (start, len(rows["episode_index"]))
    return spans


def write_dataset(root, cols):
    import pyarrow as pa
    import pyarrow.parquet as pq
    root = Path(root)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True,
                                                     exist_ok=True)
    # copy metadata unchanged
    for rel in ("meta/info.json", "meta/tasks.parquet",
                "meta/episodes/chunk-000/file-000.parquet"):
        src = DATA / rel
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
    arrays = {}
    for k, vals in cols.items():
        if isinstance(vals[0], list):
            arrays[k] = pa.array(vals, type=pa.list_(
                pa.float64(), len(vals[0])))
        else:
            arrays[k] = pa.array(vals)
    pq.write_table(pa.table(arrays),
                   root / "data" / "chunk-000" / "file-000.parquet")


# ---------------------------------------------------------------------------
# stage: prepare (corrupt + diagnose + select)
# ---------------------------------------------------------------------------
def _corrupt(cols, spans, seed):
    """Inject the four registered fault types. Returns
    (corruption_map, stats). cols is mutated in place (lists of rows)."""
    rng = np.random.default_rng(seed)
    eps = sorted(spans)
    n_corrupt = int(len(eps) * CORRUPT_FRACTION)
    order = rng.permutation(len(eps))
    chosen = sorted(int(eps[i]) for i in order[:n_corrupt])
    # assign faults round-robin over a seeded shuffle -> ~balanced
    fa = rng.permutation(n_corrupt)
    fault_of = {}
    for rank, epos in enumerate(chosen):
        fault_of[epos] = FAULTS[int(fa[rank]) % len(FAULTS)]

    def ep_slice(e):
        s, t = spans[e]
        return slice(s, t)

    def get_obs(col, sl):
        return np.asarray(cols[col][sl], dtype=np.float64)

    def set_obs(col, sl, arr):
        cols[col][sl] = arr.tolist()

    stats = {"episodes": {}, "rows_affected": {}}
    donors = {}
    for e in chosen:
        sl = ep_slice(e)
        f = fault_of[e]
        n = sl.stop - sl.start
        stats["episodes"][str(e)] = f
        stats["rows_affected"][str(e)] = n
        if f == "frozen_observation":
            for col in OBS_FEATURES:
                a = get_obs(col, sl)
                set_obs(col, sl, np.repeat(a[:1], n, axis=0))
        elif f == "zeroed_observation":
            for col in OBS_FEATURES:
                a = get_obs(col, sl)
                set_obs(col, sl, np.zeros_like(a))
        elif f == "temporal_action_shift":
            a = np.asarray(cols["action"][sl], dtype=np.float64)
            cols["action"][sl] = np.roll(a, 15, axis=0).tolist()
        elif f == "cross_episode_action_substitution":
            # donor: different episode, seeded choice, fixed per target
            if e not in donors:
                others = [x for x in eps if x != e]
                donors[e] = int(rng.choice(others))
            d = donors[e]
            ds, de = spans[d]
            src = np.asarray(cols["action"][ds:de], dtype=np.float64)
            tgt_len = n
            # documented linear temporal interpolation (np.interp) to
            # align differing lengths - NOT np.resize
            xs = np.linspace(0, 1, src.shape[0])
            xt = np.linspace(0, 1, tgt_len)
            out = np.stack([np.interp(xt, xs, src[:, j])
                            for j in range(src.shape[1])], axis=1)
            cols["action"][sl] = out.tolist()
        else:
            raise ValueError(f)
    counts = {f: sum(1 for v in fault_of.values() if v == f)
              for f in FAULTS}
    stats["fault_counts"] = counts
    stats["n_corrupted"] = len(chosen)
    stats["corruption_seed"] = seed
    stats["donor_map"] = {str(k): v for k, v in donors.items()}
    return fault_of, stats


def _validate_corruption(orig, corr, spans, fault_of):
    """Registered corruption-property checks."""
    problems = []
    for k in ("index", "episode_index", "frame_index", "timestamp"):
        if orig[k] != corr[k]:
            problems.append(f"{k} changed")
    for e, (s, t) in spans.items():
        n = t - s
        for col in ("observation.state", "observation.environment_state",
                    "action"):
            o, c = orig[col][s:t], corr[col][s:t]
            if len(c) != n:
                problems.append(f"ep{e} {col} length changed")
            for row in c:
                for v in row:
                    if not np.isfinite(v):
                        problems.append(f"ep{e} {col} nonfinite")
                        break
    for e, f in fault_of.items():
        s, t = spans[e]
        if f == "frozen_observation":
            for col in OBS_FEATURES:
                a = np.asarray(corr[col][s:t])
                if not np.all(a == a[0]):
                    problems.append(f"ep{e} {f} {col} not constant")
        elif f == "zeroed_observation":
            for col in OBS_FEATURES:
                if np.any(np.asarray(corr[col][s:t]) != 0):
                    problems.append(f"ep{e} {f} {col} not zero")
    return problems


def _s2s_select(corr_root):
    """Run real s2s.signal_diagnostics.v1.1 on the corrupted dataset;
    apply the pre-registered rule: remove episode iff ALL 18
    observation channels are flagged CONSTANT in episode_channels."""
    from s2s_admission import signal_diagnostics as sd
    rep = sd.diagnose_lerobot_v3(corr_root, batch_size=8192)
    (RESULTS / "diag_corrupted.json").write_text(
        json.dumps(rep, indent=1))
    per_ep = {}
    for ec in rep["episode_channels"]:
        if ec.get("feature") not in OBS_FEATURES:
            continue
        e = ec["episode_index"]
        per_ep.setdefault(e, []).append(ec)
    selected_remove = []
    detail = {}
    for e, entries in sorted(per_ep.items()):
        const = [x for x in entries if "CONSTANT" in (x.get("flags")
                                                     or [])]
        detail[str(e)] = {
            "n_obs_channels": len(entries),
            "n_constant": len(const),
            "constant_channels": sorted(
                f"{x['feature']}[{x['channel']}]" for x in const),
        }
        if len(entries) == N_OBS_CHANNELS and len(const) == N_OBS_CHANNELS:
            selected_remove.append(e)
    (RESULTS / "s2s_selection_detail.json").write_text(
        json.dumps(detail, indent=1, sort_keys=True))
    return rep, selected_remove


def _random_matched(all_eps, spans, s2s_remove, seed=777):
    """Pre-registered procedure: draw up to 5000 seeded candidate
    subsets of size |s2s_remove| from all episodes; choose the subset
    minimizing |removed_rows - s2s_removed_rows|, tie-broken by the
    lexicographically smallest sorted episode list. Deterministic; not
    chosen based on simulator results."""
    rng = np.random.default_rng(seed)
    target_rows = sum(spans[e][1] - spans[e][0] for e in s2s_remove)
    k = len(s2s_remove)
    best, best_key = None, None
    eps_arr = np.array(sorted(all_eps))
    for _ in range(5000):
        sub = sorted(int(x) for x in rng.choice(eps_arr, size=k,
                                                replace=False))
        rows = sum(spans[e][1] - spans[e][0] for e in sub)
        key = (abs(rows - target_rows), sub)
        if best_key is None or key < best_key:
            best_key, best = key, sub
    return best, {"procedure": "5000 seeded candidates, min |rows diff|, "
                  "lexicographic tie-break", "seed": seed,
                  "target_removed_rows": target_rows,
                  "chosen_removed_rows": sum(
                      spans[e][1] - spans[e][0] for e in best)}


def stage_prepare():
    import pyarrow.parquet as pq  # noqa
    t0 = time.time()
    cols = load_rows(DATA)
    spans = episode_spans(cols)
    orig_hash = hashlib.sha256(
        (DATA / "data" / "chunk-000" / "file-000.parquet")
        .read_bytes()).hexdigest()
    # corrupted copy: fresh column dict (lists are mutable)
    corr_cols = {k: list(v) for k, v in cols.items()}
    fault_of, stats = _corrupt(corr_cols, spans, CORRUPTION_SEED)
    problems = _validate_corruption(cols, corr_cols, spans, fault_of)
    stats["validation_problems"] = problems
    stats["corrupted_parquet_sha256_before"] = orig_hash
    if CORRUPT.exists():
        import shutil
        shutil.rmtree(CORRUPT)
    write_dataset(CORRUPT, corr_cols)
    corr_hash = hashlib.sha256(
        (CORRUPT / "data" / "chunk-000" / "file-000.parquet")
        .read_bytes()).hexdigest()
    stats["corrupted_parquet_sha256_after"] = corr_hash
    (RESULTS / "corruption_stats.json").write_text(
        json.dumps(stats, indent=1))
    (RESULTS / "ground_truth_corruption_map.json").write_text(
        json.dumps({"seed": CORRUPTION_SEED,
                    "map": {str(k): v for k, v in
                            sorted(fault_of.items())},
                    "fault_counts": stats["fault_counts"],
                    "note": "oracle/ground-truth only; never read by "
                            "diagnostics or selector"}, indent=1))
    print(f"corruption: {stats['n_corrupted']} eps "
          f"{stats['fault_counts']} problems={problems}")

    rep, s2s_remove = _s2s_select(CORRUPT)
    all_eps = sorted(spans)
    rand_remove, rand_meta = _random_matched(all_eps, spans, s2s_remove)
    oracle_remove = sorted(fault_of)

    def rows_of(eps):
        return sum(spans[e][1] - spans[e][0] for e in eps)

    arms = {
        "clean_full": {"retain": all_eps, "remove": [],
                       "note": "all ORIGINAL episodes (uncorrupted)"},
        "corrupted_none": {"retain": all_eps, "remove": [],
                           "note": "all corrupted episodes kept"},
        "random_matched": {"retain": [e for e in all_eps
                                      if e not in rand_remove],
                           "remove": rand_remove,
                           "note": rand_meta},
        "s2s_diagnostic": {"retain": [e for e in all_eps
                                      if e not in s2s_remove],
                           "remove": s2s_remove,
                           "note": "18-channel all-CONSTANT rule on "
                                   "s2s.signal_diagnostics.v1.1 "
                                   "episode_channels"},
        "oracle_all": {"retain": [e for e in all_eps
                                  if e not in oracle_remove],
                       "remove": oracle_remove,
                       "note": "synthetic_oracle_all: hidden "
                               "ground-truth corruption map"},
        "admission_engine": "NOT_AVAILABLE",
    }
    arm_rows = {}
    for name, a in arms.items():
        if a == "NOT_AVAILABLE":
            continue
        arm_rows[name] = {
            "n_episodes": len(a["retain"]),
            "retained_rows": rows_of(a["retain"]),
            "removed_episodes": len(a["remove"]),
            "removed_rows": rows_of(a["remove"]),
        }
    # detection quality (ground truth, post-hoc reporting only)
    truth_set = set(fault_of)
    s2s_set = set(s2s_remove)
    tp = len(s2s_set & truth_set)
    fp = len(s2s_set - truth_set)
    fn = len(truth_set - s2s_set)
    per_fault = {}
    for f in FAULTS:
        members = {e for e, v in fault_of.items() if v == f}
        hit = members & s2s_set
        per_fault[f] = {"corrupted": len(members),
                        "detected": len(hit),
                        "recall": (len(hit) / len(members)
                                   if members else None)}
    detect = {
        "s2s_removed": sorted(s2s_remove),
        "precision": tp / (tp + fp) if (tp + fp) else None,
        "recall": tp / (tp + fn) if (tp + fn) else None,
        "clean_false_positive_rate":
            fp / (len(all_eps) - len(truth_set)),
        "clean_episodes_removed": fp,
        "corrupted_episodes_retained": fn,
        "per_fault": per_fault,
        "selection_rows": rows_of(s2s_remove),
    }
    (RESULTS / "detection_quality.json").write_text(
        json.dumps(detect, indent=1))
    (RESULTS / "arms.json").write_text(json.dumps({
        "arms": {k: ({"retain": v["retain"], "remove": v["remove"],
                      "note": v["note"]} if v != "NOT_AVAILABLE"
                     else "NOT_AVAILABLE")
                 for k, v in arms.items()},
        "arm_rows": arm_rows,
        "random_matched_meta": rand_meta,
    }, indent=1))
    print(f"s2s removes {len(s2s_remove)} eps "
          f"(rows {rows_of(s2s_remove)}); random removes "
          f"{len(rand_remove)} eps (rows {rows_of(rand_remove)}); "
          f"oracle removes {len(oracle_remove)}")
    print(f"detection: P={detect['precision']:.3f} "
          f"R={detect['recall']:.3f} FPR={detect['clean_false_positive_rate']:.3f}")
    print(f"prepare done in {time.time()-t0:.1f}s")


# ---------------------------------------------------------------------------
# stage: train + evaluate
# ---------------------------------------------------------------------------
def _windows(cols, spans, retain):
    """Build (X,Y) windows: obs[t] -> actions[t:t+HORIZON]."""
    X, Y = [], []
    for e in retain:
        s, t = spans[e]
        n = t - s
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
        loss = torch.nn.functional.mse_loss(model(xt[idx]), yt[idx])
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
    return a * 512.0  # denormalize


def _evaluate(model, seeds=EVAL_SEEDS):
    """Rollouts on gym_pusht/PushT-v0 obs_type=environment_state_agent_pos.
    Success = max coverage >= 0.95. Returns per-rollout records."""
    import gymnasium as gym  # gym-pusht registers gym_pusht/PushT-v0
    import gym_pusht  # noqa: F401  (registers env)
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
                # must match training order: [observation.state(=agent_pos)
                # ; observation.environment_state]
                o = np.concatenate([
                    np.asarray(obs["agent_pos"],
                               dtype=np.float32),
                    np.asarray(obs["environment_state"],
                               dtype=np.float32)]) / 512.0
                chunk = _predict_chunk(model, o)
                for k in range(EXEC_HORIZON):
                    act = np.clip(chunk[k], 0, 512).astype(np.float32)
                    obs, rew, terminated, trunc, info = env.step(act)
                    steps += 1
                    max_cov = max(max_cov, float(info["coverage"]))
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


def _untrained_floor(seeds=EVAL_SEEDS):
    """Untrained network floor: fixed init seed, no training."""
    model = _make_model(999)
    return _evaluate(model, seeds)


def _summarize(recs):
    cov = [r["max_coverage"] for r in recs]
    suc = [r["success"] for r in recs]
    return {"n": len(recs),
            "success_rate": sum(suc) / len(suc),
            "mean_max_coverage": float(np.mean(cov)),
            "coverage_std": float(np.std(cov))}


def stage_train():
    import torch  # noqa: F401
    arms = json.loads((RESULTS / "arms.json").read_text())["arms"]
    # dataset row spans over ORIGINAL ordering (episodes keep ids)
    cols_orig = load_rows(DATA)
    spans = episode_spans(cols_orig)
    out_path = RESULTS / "results.json"
    results = json.loads(out_path.read_text()) \
        if out_path.exists() else {"arms": {}, "config": {
            "train_steps": TRAIN_STEPS, "batch": BATCH, "lr": LR,
            "horizon": HORIZON, "exec_horizon": EXEC_HORIZON,
            "max_eval_steps": MAX_EVAL_STEPS,
            "train_seeds": TRAIN_SEEDS, "eval_seeds": EVAL_SEEDS,
            "success_threshold": 0.95,
            "corruption_seed": CORRUPTION_SEED,
            "model": "MLP 18->1024x4->16 ReLU, MSE, Adam lr1e-3 "
                     "(architecture selected on clean_full validation "
                     "before full run; identical across all arms)",
            "obs_norm": "/512", "act_norm": "/512"}}
    results.setdefault("arms", {})

    # untrained floor once
    if "untrained_floor" not in results["arms"]:
        print("evaluating untrained floor...", flush=True)
        recs = _untrained_floor()
        results["arms"]["untrained_floor"] = {
            "summary": _summarize(recs), "rollouts": recs}
        out_path.write_text(json.dumps(results, indent=1))
        print("floor:", results["arms"]["untrained_floor"]["summary"])

    for arm, spec in arms.items():
        if spec == "NOT_AVAILABLE":
            continue
        retain = spec["retain"]
        # corrupted_none uses corrupted dataset cols; clean_full uses
        # original cols (uncorrupted). Both share spans/order.
        cols = (cols_orig if arm == "clean_full"
                else load_rows(CORRUPT))
        X, Y = _windows(cols, spans, retain)
        print(f"arm {arm}: {len(retain)} eps, {X.shape[0]} windows",
              flush=True)
        arm_res = results["arms"].setdefault(arm, {"seeds": {}})
        for seed in TRAIN_SEEDS:
            key = str(seed)
            if key in arm_res["seeds"]:
                continue
            print(f"  training {arm} seed {seed} "
                  f"({X.shape[0]} windows)...", flush=True)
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
    arms = json.loads((RESULTS / "arms.json").read_text())
    detect = json.loads((RESULTS / "detection_quality.json")
                        .read_text())
    print("\n=== per-arm success rates (mean over seeds) ===")
    summary = {}
    for arm, a in results["arms"].items():
        if arm == "untrained_floor":
            s = a["summary"]
            summary[arm] = s
            print(f"{arm:18s} success={s['success_rate']:.3f} "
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
        print(f"{arm:18s} success={np.mean(sr):.3f}±{np.std(sr):.3f} "
              f"cov={np.mean(cv):.3f}  per-seed={[round(x,2) for x in sr]}")
    # paired s2s - random
    if "s2s_diagnostic" in summary and "random_matched" in summary:
        diffs = [s - r for s, r in zip(
            summary["s2s_diagnostic"]["per_seed"],
            summary["random_matched"]["per_seed"])]
        wins = sum(1 for d in diffs if d > 0)
        print(f"\npaired s2s-random diffs: {[round(d,3) for d in diffs]}")
        print(f"mean diff {np.mean(diffs):.3f}, s2s wins {wins}/5")
    print("\n=== arm sizes ===")
    for k, v in arms["arm_rows"].items():
        print(k, v)
    print("\n=== detection ===")
    print(json.dumps({k: v for k, v in detect.items()
                      if k != "s2s_removed"}, indent=1))
    # verdict inputs
    out = {"arm_summary": summary, "detection": detect,
           "arm_rows": arms["arm_rows"],
           "paired_diffs": (diffs if 'diffs' in dir() else None)}
    (RESULTS / "summary.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["verify", "prepare", "train",
                                      "report"])
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.stage == "verify":
        sys.exit(stage_verify())
    elif args.stage == "prepare":
        stage_prepare()
    elif args.stage == "train":
        stage_train()
    elif args.stage == "report":
        stage_report()


if __name__ == "__main__":
    main()
