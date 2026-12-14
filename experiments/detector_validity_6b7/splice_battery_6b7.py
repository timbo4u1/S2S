#!/usr/bin/env python3
"""6B.7 splice-detector battery (development/synthetic only).

Exercises check_intra_window_splice_v4 (frozen 6b.4) vs v5 (6b.5)
across sampling rates, durations AND splice positions — the 6B.6
audit showed the sample-grid regime stage was structurally dead at
n=105 and that mid-window-only testing hid blind regions.

All signals synthetic; no holdout data touched.

Grid: fs in {20,25,30,50,100} Hz x dur in {4.2, 8.0} s.
Splice positions: 30%, 50%, 70% of window for injected cases.

Output: splice_battery_6b7.json
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from s2s_standard_v1_3.s2s_physics_v1_4_3 import (
    PhysicsEngineV143, check_intra_window_splice_v4)
from s2s_standard_v1_3.s2s_physics_v1_4_4 import (
    PhysicsEngineV144, check_intra_window_splice_v5)

OUT = Path(__file__).resolve().parent / "splice_battery_6b7.json"
FS_LIST = [20.0, 25.0, 30.0, 50.0, 100.0]
DUR_LIST = [4.2, 8.0]
POS_LIST = [0.3, 0.5, 0.7]
RNG = np.random.default_rng(20260716)


def base_signals(t, seed):
    rng = np.random.default_rng(seed)
    acc = np.stack([
        0.8 * np.sin(2 * np.pi * 0.7 * t) + 0.3 * np.sin(2 * np.pi * 2.3 * t),
        0.6 * np.cos(2 * np.pi * 0.9 * t + 0.4),
        9.81 + 0.4 * np.sin(2 * np.pi * 1.1 * t + 1.0),
    ], axis=1)
    gyr = np.stack([
        0.15 * np.sin(2 * np.pi * 0.8 * t),
        0.10 * np.cos(2 * np.pi * 1.3 * t),
        0.05 * np.sin(2 * np.pi * 0.5 * t),
    ], axis=1)
    acc += rng.normal(0, 0.01, acc.shape) * np.sqrt(len(t) / 100.0)
    gyr += rng.normal(0, 0.002, gyr.shape) * np.sqrt(len(t) / 100.0)
    return acc, gyr


def build_case(kind, pos_frac, fs, dur):
    n = int(round(dur * fs))
    t = np.arange(n) / fs
    acc, gyr = base_signals(t, seed=7)
    cut = int(round(n * pos_frac))
    if kind == "stillness":
        acc = 9.81 * np.tile([0.0, 0.0, 1.0], (n, 1)) \
            + RNG.normal(0, 0.02, (n, 3))
        gyr = RNG.normal(0, 0.005, (n, 3))
    elif kind == "ramp_transition":
        ramp = np.clip((t - t[cut]) / 0.2, 0, 1)
        acc[:, 0] += 3.0 * ramp
        acc[:, 2] += 1.5 * ramp
    elif kind == "impact":
        dt_ = t - t[cut]
        m = t >= t[cut]
        acc[m, 0] += 14.0 * np.exp(-18.0 * dt_[m]) \
            * np.sin(2 * np.pi * 9.0 * dt_[m])
    elif kind == "regime_splice":
        seg = acc[cut:]
        acc[cut:] = seg * 0.3 + RNG.normal(0, 0.15, seg.shape) \
            + np.array([2.0, -1.0, 0.5])
        gyr[cut:] = RNG.normal(0, 0.05, gyr[cut:].shape)
    elif kind == "donor_splice":
        t2 = np.arange(n - cut) / fs
        acc[cut:] = np.stack([
            1.2 * np.sin(2 * np.pi * 1.9 * t2 + 1.0),
            1.1 * np.cos(2 * np.pi * 2.3 * t2),
            9.81 + 0.6 * np.sin(2 * np.pi * 0.4 * t2),
        ], axis=1) + RNG.normal(0, 0.03, (n - cut, 3))
        gyr[cut:] = np.stack([
            0.5 * np.sin(2 * np.pi * 2.1 * t2),
            0.4 * np.cos(2 * np.pi * 1.7 * t2),
            np.zeros(n - cut)], axis=1)
    return acc, gyr, t


def imu(acc, gyr, t):
    return {
        "timestamps_ns": [int(round(x * 1e9)) for x in t],
        "accel": acc.tolist(),
        "gyro": gyr.tolist(),
    }


def law_view(fn, acc, gyr, t):
    ok, conf, d = fn(imu(acc, gyr, t))
    return {"ok": ok, "conf": conf,
            "result": d.get("result"),
            "skip": (d.get("skip") or "")[:80],
            "grid": d.get("grid"),
            "n_blocks": d.get("n_regime_blocks")}


def engine_view(engine_cls, acc, gyr, t):
    r = engine_cls().certify(
        imu(acc, gyr, t), segment="torso", device_id="batt",
        session_id="b", source_type="HIL_BIOLOGICAL")
    return {"tier": r.get("tier"),
            "splice": r.get("law_statuses", {}).get("intra_window_splice")}


CASES_NAT = ["stillness", "smooth_motion", "ramp_transition", "impact"]
CASES_SPLICE = ["regime_splice", "donor_splice"]


def main():
    rows = []
    for dur in DUR_LIST:
        for fs in FS_LIST:
            for kind in CASES_NAT:
                acc, gyr, t = build_case(kind, 0.5, fs, dur)
                rows.append({
                    "dur_s": dur, "fs": fs, "case": kind, "pos": 0.5,
                    "n": len(t),
                    "splice_v4": law_view(check_intra_window_splice_v4,
                                          acc, gyr, t),
                    "splice_v5": law_view(check_intra_window_splice_v5,
                                          acc, gyr, t),
                    "engine_v144": engine_view(PhysicsEngineV144,
                                               acc, gyr, t)})
            for kind in CASES_SPLICE:
                for pos in POS_LIST:
                    acc, gyr, t = build_case(kind, pos, fs, dur)
                    rows.append({
                        "dur_s": dur, "fs": fs, "case": kind,
                        "pos": pos, "n": len(t),
                        "splice_v4": law_view(check_intra_window_splice_v4,
                                              acc, gyr, t),
                        "splice_v5": law_view(check_intra_window_splice_v5,
                                              acc, gyr, t),
                        "engine_v144": engine_view(PhysicsEngineV144,
                                                   acc, gyr, t)})
            print(f"fs={fs} dur={dur} done", flush=True)
    OUT.write_text(json.dumps({"rows": rows}, indent=1, default=str))
    # summary
    from collections import Counter
    for tag in ("splice_v4", "splice_v5"):
        c = Counter()
        for r in rows:
            if r["case"] in CASES_SPLICE:
                ok = r[tag]["ok"]
                c["FAIL" if ok is False else
                  "NA" if ok is None else "PASS"] += 1
        print(tag, dict(c))
    nat = Counter()
    for r in rows:
        if r["case"] in CASES_NAT:
            ok = r["splice_v5"]["ok"]
            nat["FAIL" if ok is False else
                "NA" if ok is None else "PASS"] += 1
    print("v5 natural cases:", dict(nat))


if __name__ == "__main__":
    main()
