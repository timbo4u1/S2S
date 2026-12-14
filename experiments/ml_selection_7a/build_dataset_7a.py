#!/usr/bin/env python3
"""7A dataset builder — PAMAP2 temporal windows joined to frozen
3G.4.6 passport verdicts (selection policy 3g.2.selection.v3.2.2).

Training-example definition (pre-registered in
ML_SELECTION_PREREGISTRATION_7A.md):

  * temporal window = (subject, window_index): 256 consecutive
    parsed rows, non-overlapping, chronological, shared across the
    three IMU device streams (hand/chest/ankle). The three device
    records are NEVER counted as independent examples.
  * label rule (same as v180 experiment): mid-window activityID in
    ACTIVITY_MAP and >=80% of valid activity IDs in the window match
    the mid label. Raw activityID always preserved.
  * validity: all 54-col numeric rows; finite acc16g+gyro on all
    three devices; monotonic timestamps (guaranteed by construction
    of parsed rows, verified per window).
  * S2S verdict: worst-of the three device passports'
    human_activity_learning verdict under v3.2.2 (recomputed from
    passports; verified equal to corpus_views_v3_2_2 buckets).

Outputs (experiments/ml_selection_7a/):
  windows_index.jsonl  — one record per label-valid temporal window
  features_<subj>.npz — X (n,54) float32 + y + window keys
"""
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PKG = (REPO / "experiments/cross_embodiment/milestone_3g/"
       "milestone_3g4/s2s_foundation_package_3g4_6")
OUT = Path(__file__).resolve().parent
DATA = Path("/Users/timbo/S2S_data/pamap2")

WIN = 256
ACTIVITY_MAP = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 12: 7}
ACT_IDS = set(ACTIVITY_MAP)
VERDICT_RANK = {"ADMISSIBLE": 0, "CONDITIONAL": 1,
                "BLOCKED_NOT_ESTABLISHED": 2, "INADMISSIBLE": 3}
UC = "human_activity_learning"

# 0-based cols: acc16g+gyro per device block (spec.py)
DEV_COLS = {
    "hand":  {"acc": [4, 5, 6],   "gyro": [10, 11, 12]},
    "chest": {"acc": [21, 22, 23], "gyro": [27, 28, 29]},
    "ankle": {"acc": [38, 39, 40], "gyro": [44, 45, 46]},
}
DEVICES = ["hand", "chest", "ankle"]


def load_subject(path):
    """Parse .dat -> (ts, activity, feats[n,54]) using the same
    row-acceptance rule as the passport builder (54 numeric cols)."""
    ts, act, rows = [], [], []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 54:
                continue
            try:
                r = [float(x) for x in parts]
            except ValueError:
                continue
            ts.append(r[0])
            act.append(r[1])
            rows.append(r)
    return np.asarray(ts), np.asarray(act), np.asarray(rows)


def window_label(act_win):
    """v180 rule: mid label mapped + >=80% purity."""
    mid = int(act_win[WIN // 2])
    if mid not in ACT_IDS:
        return None, None
    valid = act_win[~np.isnan(act_win)]
    mapped = [int(l) for l in valid if int(l) in ACT_IDS]
    if not mapped:
        return None, None
    tgt = ACTIVITY_MAP[mid]
    purity = sum(1 for l in mapped if ACTIVITY_MAP[l] == tgt) / len(mapped)
    if purity < 0.8:
        return None, None
    return tgt, round(purity, 4)


def featurize(rows_win):
    """18 feats per device (acc mean/std/range, gyro mean/std/range
    per axis) -> 54 dims, device order hand,chest,ankle."""
    feats = []
    for dev in DEVICES:
        for kind in ("acc", "gyro"):
            for ax in DEV_COLS[dev][kind]:
                col = rows_win[:, ax]
                feats.extend([col.mean(), col.std(),
                              col.max() - col.min()])
    return np.asarray(feats, dtype=np.float32)


def load_passport_meta():
    """segment_id -> (verdict_HAL, record_key, passport_ordinal,
    content_hash) plus temporal worst-of per (subj,widx)."""
    seg_meta = {}
    with gzip.open(PKG / "passports/passports_v2.jsonl.gz", "rt") as f:
        for i, line in enumerate(f):
            p = json.loads(line)
            v = p["use_case_verdicts"][UC]["verdict"]
            seg_meta[p["segment_id"]] = {
                "verdict": v, "ordinal": i,
                "content_hash": p.get("content_hash"),
                "dimensions": {d: p["dimensions"][d]["status"]
                               for d in p["dimensions"]},
            }
    # record keys + exported hashes from the v2 record index
    keys = {}
    with gzip.open(PKG / "passports/passport_record_index_v2.jsonl.gz",
                   "rt") as f:
        for line in f:
            e = json.loads(line)
            keys[e["segment_id"]] = {
                "record_key": e["record_key"],
                "exported_record_sha256": e["exported_record_sha256"],
                "content_hash": e["content_hash"],
            }
    # temporal worst-of
    tw = {}
    for sid, m in seg_meta.items():
        parts = sid.split(":")
        subj, dev, w = parts[1], parts[2], parts[3]
        key = (subj, w)
        cur = tw.get(key)
        if cur is None:
            tw[key] = {"worst": m["verdict"], "devices": {}}
        elif VERDICT_RANK[m["verdict"]] > VERDICT_RANK[cur["worst"]]:
            cur["worst"] = m["verdict"]
        tw[key]["devices"][dev] = {
            "segment_id": sid, "verdict": m["verdict"],
            "ordinal": m["ordinal"],
            **keys.get(sid, {})}
    return seg_meta, tw


def main():
    seg_meta, tw = load_passport_meta()
    print(f"passports: {len(seg_meta)}  temporal groups: {len(tw)}")

    index_f = open(OUT / "windows_index.jsonl", "w")
    summary = {}
    for dat in sorted(DATA.glob("subject*.dat")):
        subj = dat.stem
        ts, act, rows = load_subject(dat)
        n_parsed = len(rows)
        feats, labels, metas = [], [], []
        n_win_total = 0
        for st in range(0, n_parsed - WIN + 1, WIN):
            widx = st // WIN
            en = st + WIN
            a_win = rows[st:en]
            # finite check on all engine channels (acc16g+gyro x3 dev)
            chans = []
            for dev in DEVICES:
                chans += DEV_COLS[dev]["acc"] + DEV_COLS[dev]["gyro"]
            if not np.isfinite(a_win[:, chans]).all():
                continue
            if not np.all(np.diff(ts[st:en]) > 0):
                continue
            n_win_total += 1
            act_win = act[st:en]
            lab, purity = window_label(act_win)
            if lab is None:
                continue
            # conventional (non-S2S) quality flags — prereg §7 Arm C1
            conv = {}
            conv["flatline"] = bool(
                (a_win[:, [4, 5, 6, 21, 22, 23, 38, 39, 40]].std(0)
                 < 1e-6).any())
            acc_cols = [4, 5, 6, 21, 22, 23, 38, 39, 40]
            gyr_cols = [10, 11, 12, 27, 28, 29, 44, 45, 46]
            conv["range"] = bool(
                (np.abs(a_win[:, acc_cols]) > 120.0).any() or
                (np.abs(a_win[:, gyr_cols]) > 50.0).any())
            dts = np.diff(ts[st:en])
            conv["gap"] = bool(
                (dts > 3.0 * np.median(dts)).any())
            conv["pass"] = not any(
                conv[k] for k in ("flatline", "range", "gap"))
            # passport join
            wkey = f"w{widx:05d}"
            grp = tw.get((subj, wkey))
            if grp is None:
                verdict, devs = "NO_PASSPORT", {}
            else:
                verdict, devs = grp["worst"], grp["devices"]
            feats.append(featurize(a_win))
            labels.append(lab)
            metas.append({
                "subject": subj, "window_index": widx,
                "row_start": st, "row_end_exclusive": en,
                "t_start_s": float(ts[st]), "t_end_s": float(ts[en - 1]),
                "label": lab, "label_purity": purity,
                "mid_activity_id": int(act_win[WIN // 2]),
                "hal_verdict": verdict,
                "conventional": conv,
                "devices": devs,
            })
        X = np.stack(feats) if feats else np.zeros((0, 54), np.float32)
        y = np.asarray(labels, dtype=np.int64)
        np.savez_compressed(OUT / f"features_{subj}.npz",
                            X=X, y=y)
        for m in metas:
            index_f.write(json.dumps(m) + "\n")
        summary[subj] = {
            "n_parsed_rows": int(n_parsed),
            "n_temporal_windows": int(n_win_total),
            "n_label_valid": int(len(metas)),
            "hal_verdicts": {v: sum(1 for m in metas
                                    if m["hal_verdict"] == v)
                             for v in VERDICT_RANK},
        }
        print(subj, summary[subj], flush=True)
    index_f.close()
    (OUT / "dataset_summary.json").write_text(
        json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
