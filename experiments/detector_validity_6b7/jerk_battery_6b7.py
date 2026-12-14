#!/usr/bin/env python3
"""6B.7 pointwise_jerk battery (synthetic only, no holdout data).

Exercises check_pointwise_spike_v3 (frozen 6b.3) vs v4 (6b.5) across
sampling rates and excursion-density regimes:

  quiet_spike      — smooth motion + isolated +50 m/s^2 sample
  quiet_spike20    — same, +20 m/s^2 (above the 15 floor, smaller)
  dense_spike      — jerk-rich signal + isolated spike (FP probe:
                     is the spike still isolated in time?)
  dense_only       — jerk-rich signal, no injection (natural FP
                     probe — the DSADS failure class)
  burst_spike      — motion + dense 0.3 s excursion burst + spike
                     inside the burst neighbourhood

Output: jerk_battery_6b7.json
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from s2s_standard_v1_3.s2s_physics_v1_4_2 import check_pointwise_spike_v3
from s2s_standard_v1_3.s2s_physics_v1_4_4 import check_pointwise_spike_v4

OUT = Path(__file__).resolve().parent / "jerk_battery_6b7.json"
FS_LIST = [20.0, 25.0, 30.0, 50.0, 100.0]
RNG = np.random.default_rng(20260716)


def smooth(n, fs, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    acc = np.stack([
        0.8 * np.sin(2 * np.pi * 0.7 * t) + 0.3 * np.sin(2 * np.pi * 2.3 * t),
        0.6 * np.cos(2 * np.pi * 0.9 * t + 0.4),
        9.81 + 0.4 * np.sin(2 * np.pi * 1.1 * t + 1.0),
    ], axis=1)
    return acc + rng.normal(0, 0.01, (n, 3))


def dense(n, fs, seed=5):
    """Jerk-rich: integrated noise gives dense excursion field."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    acc = np.stack([
        np.cumsum(rng.normal(0, 0.55, n)) * 0.25
        + 0.6 * np.sin(2 * np.pi * 2.9 * t),
        np.cumsum(rng.normal(0, 0.55, n)) * 0.25
        + 0.6 * np.cos(2 * np.pi * 2.6 * t),
        9.81 + np.cumsum(rng.normal(0, 0.2, n)) * 0.08,
    ], axis=1)
    return acc


def imu(acc, fs):
    n = len(acc)
    dt = int(round(1e9 / fs))
    return {"timestamps_ns": [i * dt for i in range(n)],
            "accel": np.asarray(acc, float).tolist()}


def view(fn, acc, fs):
    ok, conf, d = fn(imu(acc, fs))
    return {"ok": ok, "conf": conf,
            "result": d.get("result"),
            "skip": (d.get("skip") or "")[:90],
            "spike_count": d.get("spike_count"),
            "coverage": d.get("excursion_coverage"),
            "runs_per_s": d.get("max_excursions_per_s"),
            "n_exc": d.get("n_excursions"),
            "n_iso": d.get("n_isolated_excursions"),
            "n_unassess": d.get("n_unassessable_runs")}


def main():
    rows = []
    for fs in FS_LIST:
        n = int(round(6.0 * fs))          # 6 s windows
        mid = n // 2
        # quiet + spike50 / spike20
        for kind, amp in (("quiet_spike", 50.0), ("quiet_spike20", 20.0)):
            acc = smooth(n, fs)
            acc[mid, 0] += amp
            rows.append({"fs": fs, "case": kind, "n": n,
                         "v3": view(check_pointwise_spike_v3, acc, fs),
                         "v4": view(check_pointwise_spike_v4, acc, fs)})
        # dense only (natural FP probe)
        acc = dense(n, fs)
        rows.append({"fs": fs, "case": "dense_only", "n": n,
                     "v3": view(check_pointwise_spike_v3, acc, fs),
                     "v4": view(check_pointwise_spike_v4, acc, fs)})
        # dense + spike at centre
        acc2 = acc.copy()
        acc2[mid, 0] += 50.0
        rows.append({"fs": fs, "case": "dense_spike", "n": n,
                     "v3": view(check_pointwise_spike_v3, acc2, fs),
                     "v4": view(check_pointwise_spike_v4, acc2, fs)})
        # burst + spike inside burst neighbourhood
        acc3 = smooth(n, fs)
        b0 = int(0.40 * n)
        acc3[b0:b0 + int(0.3 * fs), 0] += np.linspace(0, 25, int(0.3 * fs))
        acc3[b0 + int(0.15 * fs), 0] += 50.0
        rows.append({"fs": fs, "case": "burst_spike", "n": n,
                     "v3": view(check_pointwise_spike_v3, acc3, fs),
                     "v4": view(check_pointwise_spike_v4, acc3, fs)})
        print(f"fs={fs} done", flush=True)
    OUT.write_text(json.dumps({"rows": rows}, indent=1, default=str))
    for r in rows:
        print(r["fs"], r["case"],
              "v3:", r["v3"]["ok"], r["v3"].get("spike_count"),
              "| v4:", r["v4"]["ok"], r["v4"].get("spike_count"),
              r["v4"].get("result"), (r["v4"].get("skip") or "")[:40])


if __name__ == "__main__":
    main()
