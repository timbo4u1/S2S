#!/usr/bin/env python3
"""Milestone 8.2.7.8 section B: ALOHA episode 708 comparative audit.

Cohort selection uses ONLY right-gripper action statistics — never
state values or tracking errors. Deterministic z-score Euclidean
nearest neighbours. Runs on a locally acquired pinned parquet; does
not download anything.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
DELIV = HERE.parent
# ALOHA dataset root: override with ALOHA_DATA_ROOT env var pointing
# at the directory containing data/chunk-000/file-000.parquet and
# meta/episodes/chunk-000/file-000.parquet.
import os
ALOHA = Path(os.environ.get(
    "ALOHA_DATA_ROOT",
    Path("data/aloha")))
PARQ = ALOHA / "data" / "chunk-000" / "file-000.parquet"
EP_PARQ = ALOHA / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
OUT = DELIV / "results"
OUT.mkdir(exist_ok=True)
FIG = DELIV / "figures"
FIG.mkdir(exist_ok=True)
EPS = 708
RG_ACT, RG_STATE = 13, 13
LG_ACT, LG_STATE = 6, 6
LAGS = (1, 2, 3, 4, 5)
TOP_K = 10
EXPECTED_SHA = ("07837875cbfc560b45ddb981b5a00fd21d2202b0b8068b8221d8cf5"
                "e4f4477bc")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_all():
    t = pq.read_table(PARQ, columns=["observation.state", "action",
                                    "episode_index", "frame_index"])
    d = t.to_pydict()
    return (np.asarray(d["observation.state"], np.float64),
            np.asarray(d["action"], np.float64),
            np.asarray(d["episode_index"]),
            np.asarray(d["frame_index"]))


def episode_slices(ep):
    """Return dict ep_id -> (start,end) row offsets (episodes contiguous)."""
    out, start = {}, 0
    for i in range(1, len(ep) + 1):
        if i == len(ep) or ep[i] != ep[start]:
            out[int(ep[start])] = (start, i)
            start = i
    return out


def action_features(a):
    """Right-gripper ACTION-only feature vector."""
    x = a[:, RG_ACT]
    return np.array([x.mean(), x.min(), x.max(), x.std(),
                     x.max() - x.min(), len(np.unique(x)), len(x)],
                    dtype=np.float64)


def track_err(a, s, k):
    if len(a) <= k:
        return None
    return float(np.mean(np.abs(s[k:] - a[:-k])))


def describe(ep_id, st, ac, fi, task):
    s, a = st[:, RG_STATE], ac[:, RG_ACT]
    n = len(s)
    errs = {k: track_err(a, s, k) for k in LAGS}
    finite = [v for v in errs.values() if v is not None]
    # extended exploratory lags (clearly labelled, not the frozen metric)
    ext = {k: track_err(a, s, k) for k in (10, 20, 50)}
    return {
        "episode": ep_id, "task": task, "n_frames": int(n),
        "duration_s": round(float(fi[-1] - fi[0]) / 50.0, 3)
        if n > 1 else 0.0,
        "action": {
            "mean": float(a.mean()), "min": float(a.min()),
            "max": float(a.max()), "std": float(a.std()),
            "range": float(a.max() - a.min()),
            "n_unique": int(len(np.unique(a))),
            "n_transitions": int(np.sum(a[1:] != a[:-1])),
        },
        "state": {
            "mean": float(s.mean()), "min": float(s.min()),
            "max": float(s.max()), "std": float(s.std()),
            "range": float(s.max() - s.min()),
            "n_unique": int(len(np.unique(s))),
            "n_transitions": int(np.sum(s[1:] != s[:-1])),
            "is_constant": bool(len(np.unique(s)) == 1),
        },
        "mean_abs_state_minus_action": float(np.mean(np.abs(s - a))),
        "tracking_err_lags_1_5": {str(k): v for k, v in errs.items()},
        "min_tracking_err": min(finite) if finite else None,
        "exploratory_err_lags_10_20_50":
            {str(k): v for k, v in ext.items()},
        # left gripper context
        "left_gripper_state_n_unique":
            int(len(np.unique(st[:, LG_STATE]))),
        "left_gripper_state_n_transitions":
            int(np.sum(st[1:, LG_STATE] != st[:-1, LG_STATE])),
    }


def main():
    actual = sha256(PARQ)
    assert actual == EXPECTED_SHA, f"parquet hash mismatch: {actual}"

    st, ac, ep, fi = load_all()
    spans = episode_slices(ep)

    # task labels from episodes meta
    et = pq.read_table(EP_PARQ, columns=["episode_index", "tasks"])
    ed = et.to_pydict()
    tasks = {}
    for i, eid in enumerate(ed["episode_index"]):
        tv = ed["tasks"][i]
        tasks[int(eid)] = tv[0] if isinstance(tv, list) and tv else str(tv)

    ids = sorted(spans)
    # ---- action-only feature matrix ----
    F = np.stack([action_features(ac[spans[i][0]:spans[i][1]])
                  for i in ids])
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    i708 = ids.index(EPS)
    dist = np.linalg.norm(Z - Z[i708], axis=1)
    order = np.argsort(dist)
    cohort = [ids[j] for j in order if ids[j] != EPS][:TOP_K]
    task708 = tasks.get(EPS)
    task_matched = [i for i in ids
                    if tasks.get(i) == task708 and i != EPS]
    # rank task-matched by same distance
    tm_dist = {i: float(dist[ids.index(i)]) for i in task_matched}
    tm_sorted = sorted(task_matched, key=lambda i: tm_dist[i])

    # ---- describe 708 + cohort ----
    desc = {}
    for i in [EPS] + cohort:
        s0, e0 = spans[i]
        o = np.argsort(fi[s0:e0])
        desc[i] = describe(i, st[s0:e0][o], ac[s0:e0][o],
                           fi[s0:e0][o], tasks.get(i))

    # ---- dataset-wide right-gripper context (action-selected only
    # for cohort; state stats reported for pattern assessment) ----
    n_const_state = 0
    offsets = []
    state_unique_counts = []
    for i in ids:
        s0, e0 = spans[i]
        s = st[s0:e0, RG_STATE]
        a = ac[s0:e0, RG_ACT]
        if len(np.unique(s)) == 1:
            n_const_state += 1
        state_unique_counts.append(int(len(np.unique(s))))
        offsets.append(float(np.mean(np.abs(s - a))))
    offsets = np.array(offsets)
    state_unique_counts = np.array(state_unique_counts)

    result = {
        "parquet_sha256": actual,
        "episode_708_task": task708,
        "cohort_selection": {
            "rule": "z-score(action mean,min,max,std,range,n_unique,"
                    "length) Euclidean NN; action-only features",
            "n_episodes": len(ids), "top_k": TOP_K,
            "cohort_ids": cohort,
            "cohort_distances": [float(dist[ids.index(i)])
                                 for i in cohort],
            "task708": task708,
            "n_task_matched_episodes": len(task_matched),
            "task_matched_ids_by_distance": tm_sorted[:10],
        },
        "episode_descriptions": {str(k): v for k, v in desc.items()},
        "dataset_context": {
            "n_episodes": len(ids),
            "episodes_with_constant_right_gripper_state": n_const_state,
            "right_gripper_state_n_unique_min":
                int(state_unique_counts.min()),
            "right_gripper_state_n_unique_median":
                float(np.median(state_unique_counts)),
            "mean_abs_state_minus_action_offset": {
                "min": float(offsets.min()),
                "median": float(np.median(offsets)),
                "p90": float(np.percentile(offsets, 90)),
                "max": float(offsets.max()),
                "ep708": float(np.mean(np.abs(
                    st[spans[EPS][0]:spans[EPS][1], RG_STATE] -
                    ac[spans[EPS][0]:spans[EPS][1], RG_ACT]))),
                "ep708_percentile":
                    float(np.mean(offsets <= offsets[i708]) * 100),
            },
        },
    }
    (OUT / "episode_708_comparison.json").write_text(
        json.dumps(result, indent=2))
    print(json.dumps(result["cohort_selection"], indent=2))
    print(json.dumps(result["dataset_context"], indent=2))
    e = desc[EPS]
    print("EP708 action", e["action"])
    print("EP708 state", e["state"])
    print("EP708 track", e["tracking_err_lags_1_5"],
          "ext", e["exploratory_err_lags_10_20_50"])


if __name__ == "__main__":
    main()
