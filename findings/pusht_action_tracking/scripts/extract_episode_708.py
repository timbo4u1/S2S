#!/usr/bin/env python3
"""Milestone 8.2.7.8 section B6: extract ALOHA episode 708 rows.

Operates ONLY on a locally acquired parquet file — never downloads
or uploads data. Usage:

    python extract_episode_708.py <path-to-file-000.parquet> \
        [--out episode_708_gripper.csv]

Requires: numpy, pyarrow. The dataset is third-party (Apache-2.0,
s-choi/static_aloha_3_cams_lerobot_3.0 @ 31be4729…); this script does
not bundle or redistribute any rows — it extracts them on the user's
own machine from their own copy.
"""
import argparse
import csv
import hashlib
import json

import numpy as np
import pyarrow.parquet as pq

EXPECTED_SHA256 = ("07837875cbfc560b45ddb981b5a00fd21d2202b0b8068b8221d8cf5"
                   "e4f4477bc")
EPISODE = 708
FPS = 50.0
# feature mapping (verified against meta/info.json channel names):
#   action[13]      = right_gripper command
#   state[13]       = right_gripper observed position
#   action[6]       = left_gripper command
#   state[6]        = left_gripper observed position
#   action[14:16]   = base_v, base_w (constant zero; no state pair)
COLS = ["frame_index", "action_right_gripper", "state_right_gripper",
        "action_left_gripper", "state_left_gripper",
        "action_base_v", "action_base_w"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet", help="local path to data/chunk-000/"
                    "file-000.parquet of the pinned ALOHA dataset")
    ap.add_argument("--out", default="episode_708_gripper.csv")
    ap.add_argument("--summary", default=None,
                    help="optional path for aggregate JSON summary")
    args = ap.parse_args()

    actual = sha256(args.parquet)
    if actual != EXPECTED_SHA256:
        raise SystemExit(f"SHA-256 mismatch: {actual} != pinned "
                         f"{EXPECTED_SHA256} — refusing to extract "
                         f"from an unverified file")

    t = pq.read_table(args.parquet, columns=[
        "observation.state", "action", "episode_index", "frame_index"])
    d = t.to_pydict()
    st = np.asarray(d["observation.state"], np.float64)
    ac = np.asarray(d["action"], np.float64)
    ep = np.asarray(d["episode_index"])
    fi = np.asarray(d["frame_index"])
    m = ep == EPISODE
    order = np.argsort(fi[m])
    s_ep, a_ep, fi_ep = st[m][order], ac[m][order], fi[m][order]
    n = len(fi_ep)

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            w.writerow([int(fi_ep[i]), round(fi_ep[i] / FPS, 4),
                        float(a_ep[i, 13]), float(s_ep[i, 13]),
                        float(a_ep[i, 6]), float(s_ep[i, 6]),
                        float(a_ep[i, 14]), float(a_ep[i, 15])])

    summary = {"episode": EPISODE, "n_rows": int(n),
               "parquet_sha256": actual, "channels": {}}
    for label, x in (("action_right_gripper", a_ep[:, 13]),
                     ("state_right_gripper", s_ep[:, 13]),
                     ("action_left_gripper", a_ep[:, 6]),
                     ("state_left_gripper", s_ep[:, 6])):
        summary["channels"][label] = {
            "min": float(x.min()), "max": float(x.max()),
            "mean": float(x.mean()), "std": float(x.std()),
            "n_unique": int(len(np.unique(x))),
            "n_transitions": int(np.sum(x[1:] != x[:-1])),
            "is_constant": bool(len(np.unique(x)) == 1)}
    if args.summary:
        with open(args.summary, "w") as f:
            json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
