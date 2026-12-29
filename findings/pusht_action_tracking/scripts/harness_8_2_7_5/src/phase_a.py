#!/usr/bin/env python3
"""Milestone 8.2.7.5 Phase A: tracking diagnostic validation.

Stages:
  baseline   - semantic reconfirm + clean tracking errors + freeze
               threshold = 3*median(E_episode) on clean data
  corrupt    - new corruption realization (seed 314159) + validation
  detect     - G1 (18ch CONSTANT), G2 (tracking), G3 (union) on the
               new corrupted dataset; gate evaluation
"""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DELIV = HERE.parent
DATA = DELIV / "data" / "pusht_v3"
CORRUPT = DELIV / "data" / "pusht_v3_corrupted_314159"
RESULTS = DELIV / "results"
RESULTS.mkdir(exist_ok=True)

CORRUPTION_SEED = 314159
CORRUPT_FRACTION = 0.40
FAULTS = ["frozen_observation", "zeroed_observation",
          "temporal_action_shift", "cross_episode_action_substitution"]
OBS_FEATURES = ["observation.state", "observation.environment_state"]
N_OBS_CHANNELS = 18
THRESHOLD_MULT = 3.0

sys.path.insert(0, str(HERE))
from tracking_diagnostic import episode_tracking_table  # noqa: E402


# --- dataset IO (same layout helpers as 8.2.7.4) -------------------------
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


def write_dataset(root, cols):
    import pyarrow as pa
    import pyarrow.parquet as pq
    root = Path(root)
    for rel in ("meta/info.json", "meta/tasks.parquet",
                "meta/episodes/chunk-000/file-000.parquet"):
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((DATA / rel).read_bytes())
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    arrays = {}
    for k, vals in cols.items():
        if isinstance(vals[0], list):
            arrays[k] = pa.array(vals, type=pa.list_(
                pa.float64(), len(vals[0])))
        else:
            arrays[k] = pa.array(vals)
    pq.write_table(pa.table(arrays),
                   root / "data" / "chunk-000" / "file-000.parquet")


# --- semantic reconfirmation (sec C) -------------------------------------
def semantic_check(cols, spans):
    """Independent reconfirmation that obs.state=agent pos and
    action=PD target in the same [0,512] frame, action[t] drives
    state[t]->state[t+1]."""
    st = np.asarray(cols["observation.state"], float)
    es = np.asarray(cols["observation.environment_state"], float)
    ac = np.asarray(cols["action"], float)
    out = {
        "state_range": [float(st.min()), float(st.max())],
        "env_state_range": [float(es.min()), float(es.max())],
        "action_range": [float(ac.min()), float(ac.max())],
        "state_within_0_512": bool(st.min() >= 0 and st.max() <= 512),
        "action_within_0_512": bool(ac.min() >= 0 and ac.max() <= 512),
    }
    cos = []
    for e, (s, t) in spans.items():
        if t - s < 2:
            continue
        disp = st[s + 1:t] - st[s:t - 1]
        tgt = ac[s:t - 1] - st[s:t - 1]
        dn = np.linalg.norm(disp, axis=1)
        tn = np.linalg.norm(tgt, axis=1)
        ok = (dn > 1e-6) & (tn > 1e-6)
        if ok.any():
            cos.append((disp[ok] * tgt[ok]).sum(1)
                       / (dn[ok] * tn[ok]))
    cos = np.concatenate(cos)
    out["cos_disp_vs_action_minus_pos"] = {
        "mean": float(cos.mean()), "median": float(np.median(cos)),
        "frac_gt_0.5": float((cos > 0.5).mean())}
    # action leads state: E(k) should dip vs naive same-time distance
    return out


# --- corruption (identical definitions to 8.2.7.4, new seed) -------------
def _corrupt(cols, spans, seed):
    rng = np.random.default_rng(seed)
    eps = sorted(spans)
    n_corrupt = int(len(eps) * CORRUPT_FRACTION)
    order = rng.permutation(len(eps))
    chosen = sorted(int(eps[i]) for i in order[:n_corrupt])
    fa = rng.permutation(n_corrupt)
    fault_of = {e: FAULTS[int(fa[r]) % len(FAULTS)]
                for r, e in enumerate(chosen)}

    def sl(e):
        s, t = spans[e]
        return slice(s, t)

    stats = {"episodes": {}, "rows_affected": {}, "donor_map": {}}
    donors = {}
    for e in chosen:
        s = sl(e)
        n = s.stop - s.start
        f = fault_of[e]
        stats["episodes"][str(e)] = f
        stats["rows_affected"][str(e)] = n
        if f == "frozen_observation":
            for col in OBS_FEATURES:
                a = np.asarray(cols[col][s], float)
                cols[col][s] = np.repeat(a[:1], n, axis=0).tolist()
        elif f == "zeroed_observation":
            for col in OBS_FEATURES:
                a = np.asarray(cols[col][s], float)
                cols[col][s] = np.zeros_like(a).tolist()
        elif f == "temporal_action_shift":
            a = np.asarray(cols["action"][s], float)
            cols["action"][s] = np.roll(a, 15, axis=0).tolist()
        elif f == "cross_episode_action_substitution":
            if e not in donors:
                donors[e] = int(rng.choice([x for x in eps if x != e]))
            d = donors[e]
            ds, de = spans[d]
            src = np.asarray(cols["action"][ds:de], float)
            xs = np.linspace(0, 1, src.shape[0])
            xt = np.linspace(0, 1, n)
            out = np.stack([np.interp(xt, xs, src[:, j])
                            for j in range(src.shape[1])], axis=1)
            cols["action"][s] = out.tolist()
    stats["fault_counts"] = {f: sum(1 for v in fault_of.values()
                                     if v == f) for f in FAULTS}
    stats["n_corrupted"] = len(chosen)
    stats["corruption_seed"] = seed
    stats["donor_map"] = {str(k): v for k, v in donors.items()}
    return fault_of, stats


def _validate(orig, corr, spans, fault_of):
    problems = []
    for k in ("index", "episode_index", "frame_index", "timestamp"):
        if orig[k] != corr[k]:
            problems.append(f"{k} changed")
    for e, (s, t) in spans.items():
        for col in ("observation.state", "observation.environment_state",
                    "action"):
            for row in corr[col][s:t]:
                if not all(np.isfinite(v) for v in row):
                    problems.append(f"ep{e} {col} nonfinite")
    for e, f in fault_of.items():
        s, t = spans[e]
        if f == "frozen_observation":
            for col in OBS_FEATURES:
                a = np.asarray(corr[col][s:t])
                if not np.all(a == a[0]):
                    problems.append(f"ep{e} not constant")
        elif f == "zeroed_observation":
            for col in OBS_FEATURES:
                if np.any(np.asarray(corr[col][s:t]) != 0):
                    problems.append(f"ep{e} not zero")
    return problems


# --- stage: baseline ------------------------------------------------------
def stage_baseline():
    cols = load_rows(DATA)
    spans = episode_spans(cols)
    sem = semantic_check(cols, spans)
    (RESULTS / "semantic_validation.json").write_text(
        json.dumps(sem, indent=1))
    tab = episode_tracking_table(cols, spans)
    (RESULTS / "tracking_clean.json").write_text(json.dumps(
        {str(k): v for k, v in tab.items()}, indent=1))
    assessed = [v["e_episode"] for v in tab.values()
                if v["status"] == "ASSESSED"]
    med = float(np.median(assessed))
    thr = THRESHOLD_MULT * med
    frozen = {"median_e_episode": med, "multiplier": THRESHOLD_MULT,
              "threshold": thr, "n_assessed": len(assessed),
              "n_episodes": len(tab),
              "n_not_assessed": len(tab) - len(assessed),
              "clean_flagged_ids": sorted(
                  int(k) for k, v in tab.items()
                  if v["status"] == "ASSESSED" and v["e_episode"] > thr)}
    (RESULTS / "threshold_frozen.json").write_text(
        json.dumps(frozen, indent=1))
    # clean-side flag rate under frozen threshold (sec G baseline)
    print(json.dumps({k: v for k, v in frozen.items()
                      if k != "clean_flagged_ids"}, indent=1))
    print("clean flagged:", frozen["clean_flagged_ids"])
    return thr


# --- stage: corrupt -------------------------------------------------------
def stage_corrupt():
    cols = load_rows(DATA)
    spans = episode_spans(cols)
    corr_cols = {k: list(v) for k, v in cols.items()}
    fault_of, stats = _corrupt(corr_cols, spans, CORRUPTION_SEED)
    problems = _validate(cols, corr_cols, spans, fault_of)
    stats["validation_problems"] = problems
    if CORRUPT.exists():
        shutil.rmtree(CORRUPT)
    write_dataset(CORRUPT, corr_cols)
    stats["corrupted_parquet_sha256"] = hashlib.sha256(
        (CORRUPT / "data" / "chunk-000" / "file-000.parquet")
        .read_bytes()).hexdigest()
    (RESULTS / "corruption_stats.json").write_text(
        json.dumps(stats, indent=1))
    (RESULTS / "ground_truth_corruption_map.json").write_text(
        json.dumps({"seed": CORRUPTION_SEED,
                    "map": {str(k): v for k, v in
                            sorted(fault_of.items())},
                    "fault_counts": stats["fault_counts"]}, indent=1))
    print(f"corrupt: {stats['n_corrupted']} eps "
          f"{stats['fault_counts']} problems={problems}")


# --- stage: detect ---------------------------------------------------------
def stage_detect():
    thr = json.loads((RESULTS / "threshold_frozen.json")
                     .read_text())["threshold"]
    cols = load_rows(CORRUPT)
    spans = episode_spans(cols)
    truth = {int(k): v for k, v in json.loads(
        (RESULTS / "ground_truth_corruption_map.json")
        .read_text())["map"].items()}
    all_eps = sorted(spans)
    clean_set = set(all_eps) - set(truth)

    # G2 tracking
    tab = episode_tracking_table(cols, spans)
    (RESULTS / "tracking_corrupted.json").write_text(json.dumps(
        {str(k): v for k, v in tab.items()}, indent=1))
    g2_flag = {e for e, v in tab.items()
               if v["status"] == "ASSESSED" and v["e_episode"] > thr}
    g2_notassessed = {e for e, v in tab.items()
                      if v["status"] == "NOT_ASSESSED"}

    # G1 s2s 18-channel CONSTANT
    from s2s_admission import signal_diagnostics as sd
    rep = sd.diagnose_lerobot_v3(CORRUPT, batch_size=8192)
    (RESULTS / "diag_corrupted.json").write_text(
        json.dumps(rep, indent=1))
    per_ep = {}
    for ec in rep["episode_channels"]:
        if ec.get("feature") in OBS_FEATURES:
            per_ep.setdefault(ec["episode_index"], []).append(ec)
    g1_flag = set()
    g1_detail = {}
    for e, entries in per_ep.items():
        const = [x for x in entries if "CONSTANT" in (x.get("flags")
                                                     or [])]
        g1_detail[e] = {"n_obs_channels": len(entries),
                        "n_constant": len(const)}
        if (len(entries) == N_OBS_CHANNELS
                and len(const) == N_OBS_CHANNELS):
            g1_flag.add(e)
    (RESULTS / "g1_selection_detail.json").write_text(
        json.dumps({str(k): v for k, v in g1_detail.items()},
                   indent=1, sort_keys=True))

    g3_flag = g1_flag | g2_flag

    def metrics(flag_set, name):
        tp = flag_set & set(truth)
        fp = flag_set - set(truth)
        fn = set(truth) - flag_set
        per_fault = {}
        for f in FAULTS:
            mem = {e for e, v in truth.items() if v == f}
            per_fault[f] = {"corrupted": len(mem),
                            "detected": len(mem & flag_set),
                            "recall": (len(mem & flag_set) / len(mem)
                                       if mem else None)}
        return {
            "rule": name,
            "n_episodes_assessed": len(all_eps),
            "n_flagged": len(flag_set),
            "tp": sorted(tp), "fp": sorted(fp), "fn": sorted(fn),
            "precision": len(tp) / len(flag_set) if flag_set else None,
            "recall": len(tp) / len(truth) if truth else None,
            "clean_fpr": (len(fp) / len(clean_set)
                          if clean_set else None),
            "per_fault": per_fault,
            "not_assessed": sorted(g2_notassessed)
            if name == "tracking_only" else [],
        }

    res = {
        "threshold": thr,
        "g1_s2s_constant_only": metrics(g1_flag, "g1"),
        "g2_tracking_only": metrics(g2_flag, "g2"),
        "g3_combined": metrics(g3_flag, "g3"),
    }
    # tracking error distributions
    for tag, table in (("clean", json.loads(
            (RESULTS / "tracking_clean.json").read_text())),
            ("corrupted", {str(k): v for k, v in tab.items()})):
        vals = [v["e_episode"] for v in table.values()
                if v["status"] == "ASSESSED"]
        lags = [v["best_lag"] for v in table.values()
                if v["status"] == "ASSESSED"]
        res[f"dist_{tag}"] = {
            "e_episode": {"min": float(min(vals)),
                          "p25": float(np.percentile(vals, 25)),
                          "median": float(np.median(vals)),
                          "p75": float(np.percentile(vals, 75)),
                          "max": float(max(vals))},
            "best_lag_hist": {str(k): lags.count(k)
                              for k in (1, 2, 3, 4, 5)},
            "n_assessed": len(vals)}
    (RESULTS / "detection_results.json").write_text(
        json.dumps(res, indent=1))

    # gate evaluation (sec H). Clean-data FPR is measured on the
    # ORIGINAL clean dataset (all 206 episodes) under the frozen
    # threshold - frozen clean-flagged ids were recorded at baseline.
    frozen = json.loads((RESULTS / "threshold_frozen.json")
                        .read_text())
    clean_fpr = (len(frozen["clean_flagged_ids"]) / 206
                 if frozen["n_episodes"] == 206 else None)
    g2 = res["g2_tracking_only"]
    gate = {
        "clean_fpr_le_0.05": (clean_fpr is not None and clean_fpr <= 0.05),
        "precision_ge_0.90": (g2["precision"] is not None
                              and g2["precision"] >= 0.90),
        "shift_recall_ge_0.80":
            g2["per_fault"]["temporal_action_shift"]["recall"] is not None
            and g2["per_fault"]["temporal_action_shift"]["recall"] >= 0.80,
        "sub_recall_ge_0.80":
            g2["per_fault"]["cross_episode_action_substitution"]
            ["recall"] is not None
            and g2["per_fault"]["cross_episode_action_substitution"]
            ["recall"] >= 0.80,
    }
    gate["all_pass"] = all(gate[k] for k in list(gate)[:4])
    gate["clean_dataset_fpr"] = clean_fpr
    gate["clean_flagged_ids"] = frozen["clean_flagged_ids"]
    (RESULTS / "phase_a_gate.json").write_text(json.dumps(gate,
                                                        indent=1))
    print(json.dumps(gate, indent=1))
    for name in ("g1_s2s_constant_only", "g2_tracking_only",
                 "g3_combined"):
        m = res[name]
        print(name, "flagged", m["n_flagged"],
              "P=", m["precision"], "R=", m["recall"],
              "FPR=", m["clean_fpr"])


def main():
    stage = sys.argv[1]
    if stage == "baseline":
        stage_baseline()
    elif stage == "corrupt":
        stage_corrupt()
    elif stage == "detect":
        stage_detect()
    else:
        raise SystemExit("usage: phase_a.py baseline|corrupt|detect")


if __name__ == "__main__":
    main()
