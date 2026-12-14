#!/usr/bin/env python3
"""7A.3 dataset builder — RealWorld HAR temporal windows joined to
frozen v3.2.2 passport verdicts.

Training-example definition (pre-registered in
ML_SELECTION_PREREGISTRATION_7A3.md):

  * temporal window = (subject, session, ordinal): 128 consecutive
    parsed rows of the merged acc+gyro CSV, non-overlapping,
    chronological, shared across the three position streams
    (chest/forearm/shin). window_index in passports is the
    per-subject running counter across sessions; the dataset key
    is (subject, window_index) exactly as in 7A.
  * A temporal window is kept only when ALL THREE position
    streams have that ordinal (devices never counted as
    independent examples; partial windows excluded).
  * label = session activity (8 classes); every session is
    activity-dedicated so purity is 1.0 by construction.
  * S2S verdict: worst-of the three device passports'
    human_activity_learning verdict under v3.2.2.

Outputs (experiments/ml_selection_7a3/):
  windows_index.jsonl  — one record per temporal window
  features_<subj>.npz — X (n,54) float32 + y
"""
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RW = (REPO / "experiments/cross_embodiment/milestone_realworld")
PKG_V2 = RW / "outputs" / "v2" / "passports_v2.jsonl.gz"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(RW.parent.parent))
sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_realworld import (
    realworld, spec_rw as spec)  # noqa: E402

WIN = spec.WINDOW_SAMPLES           # 128
DEVICES = list(spec.DEVICES)       # chest, forearm, shin
UC = "human_activity_learning"
VERDICT_RANK = {"ADMISSIBLE": 0, "CONDITIONAL": 1,
                "BLOCKED_NOT_ESTABLISHED": 2, "INADMISSIBLE": 3}
ACTIVITY_MAP = {i + 1: i for i in range(len(spec.ACTIVITIES))}


def featurize(acc_w, gyr_w):
    """18 feats per device -> 54 dims; device order = spec.DEVICES.
    acc_w/gyr_w: dict dev -> (128,3) arrays."""
    feats = []
    for dev in DEVICES:
        for arr in (acc_w[dev], gyr_w[dev]):
            for ax in range(3):
                col = arr[:, ax]
                feats.extend([col.mean(), col.std(),
                              col.max() - col.min()])
    return np.asarray(feats, dtype=np.float32)


def load_passport_verdicts():
    """segment_id -> HAL verdict (worst-of handled per window)."""
    seg = {}
    with gzip.open(PKG_V2, "rt") as f:
        for line in f:
            p = json.loads(line)
            seg[p["segment_id"]] = \
                p["use_case_verdicts"][UC]["verdict"]
    return seg


def main():
    verdicts = load_passport_verdicts()
    print(f"passports: {len(verdicts)}", flush=True)
    index_f = open(OUT / "windows_index.jsonl", "w")
    summary = {}
    subjects = realworld.subjects()
    for si, subj_int in enumerate(subjects):
        subj = f"s{subj_int}"
        feats, labels, metas = [], [], []
        n_win_total = 0
        widx_base = 0   # per-subject running counter; must match
                        # runner_rw's block=max(n_win over devices)
        for act in spec.ACTIVITIES:
            streams = {}
            try:
                for dev in DEVICES:
                    streams[dev] = realworld.load_merged_stream(
                        subj_int, act, dev)
            except (FileNotFoundError, KeyError, ValueError) as e:
                print(f"  {subj} {act}: {e}", flush=True)
                widx_base += 0
                continue
            n_win = {d: sum(1 for _ in realworld.iter_windows(
                streams[d].n_rows_valid)) for d in DEVICES}
            block = max(n_win.values())
            n_common = min(n_win.values())
            if n_common == 0:
                widx_base += block
                continue
            base = widx_base
            lab = ACTIVITY_MAP[realworld.session_activity_id(act)]
            for i in range(n_common):
                widx = base + i
                # gather window arrays per device
                acc_w, gyr_w, ts0, ts1 = {}, {}, None, None
                ok = True
                dts_all = []
                for dev in DEVICES:
                    sd = streams[dev]
                    s, e = i * WIN, i * WIN + WIN
                    a = sd.accel[s:e]
                    g = sd.gyro[s:e]
                    if not (np.isfinite(a).all()
                            and np.isfinite(g).all()):
                        ok = False
                        break
                    dts = np.diff(sd.timestamps_s[s:e])
                    if not np.all(dts > 0):
                        ok = False
                        break
                    dts_all.append(dts)
                    acc_w[dev] = a
                    gyr_w[dev] = g
                    if ts0 is None:
                        ts0 = float(sd.timestamps_s[s])
                    ts1 = float(sd.timestamps_s[e - 1])
                if not ok:
                    continue
                n_win_total += 1
                # conventional quality flags (same rule as 7A)
                conv = {}
                conv["flatline"] = bool(any(
                    (acc_w[d].std(0) < 1e-6).any() for d in DEVICES))
                conv["range"] = bool(any(
                    (np.abs(acc_w[d]) > 120.0).any()
                    or (np.abs(gyr_w[d]) > 50.0).any()
                    for d in DEVICES))
                conv["gap"] = bool(any(
                    (dt > 3.0 * np.median(dt)).any()
                    for dt in dts_all))
                conv["pass"] = not any(
                    conv[k] for k in ("flatline", "range", "gap"))
                # S2S verdict: worst-of device passports
                vs = []
                devs_meta = {}
                for dev in DEVICES:
                    sid = (f"{spec.DATASET_ID}:{subj}:{dev}:"
                           f"w{widx:05d}")
                    v = verdicts.get(sid)
                    vs.append(v if v in VERDICT_RANK else "INADMISSIBLE")
                    devs_meta[dev] = {"segment_id": sid,
                                      "verdict": v}
                verdict = max(vs, key=lambda v: VERDICT_RANK[v])
                feats.append(featurize(acc_w, gyr_w))
                labels.append(lab)
                metas.append({
                    "subject": subj, "session": act,
                    "window_index": widx, "ordinal": i,
                    "row_start": i * WIN,
                    "row_end_exclusive": i * WIN + WIN,
                    "t_start_s": ts0, "t_end_s": ts1,
                    "label": lab, "label_purity": 1.0,
                    "hal_verdict": verdict,
                    "conventional": conv,
                    "devices": devs_meta,
                })
            widx_base += block
        X = np.stack(feats) if feats else np.zeros((0, 54),
                                                   np.float32)
        y = np.asarray(labels, dtype=np.int64)
        np.savez_compressed(OUT / f"features_{subj}.npz",
                            X=X, y=y)
        for m in metas:
            index_f.write(json.dumps(m) + "\n")
        summary[subj] = {
            "n_label_valid": int(len(metas)),
            "n_common_windows": int(n_win_total),
            "hal_verdicts": {
                v: sum(1 for m in metas if m["hal_verdict"] == v)
                for v in VERDICT_RANK},
        }
        print(subj, summary[subj], flush=True)
    index_f.close()
    (OUT / "dataset_summary.json").write_text(
        json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
