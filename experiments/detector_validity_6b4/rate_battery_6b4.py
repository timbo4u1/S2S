#!/usr/bin/env python3
"""6B.4 sampling-rate test battery for detector revision 6b.3.

Builds physically equivalent observations of the SAME continuous-time
signals at 20/25/30/50/100/200 Hz. The continuous-time definition is
a sum of sinusoids plus documented transient/fault events; each rate
samples that definition directly (equivalent to ideal anti-aliased
resampling for band-limited content below Nyquist).

Cases per rate (fresh PhysicsEngineV142 per certification):
  valid_smooth      — band-limited motion, no faults
  valid_impact      — motion + damped 150 ms impact transient
                      (real-event control: must not FAIL pointwise)
  spike20/spike50   — single-sample +20/+50 m/s^2 accel offset (C1)
  step5             — sustained +5 m/s^2 level shift at mid-window
  freeze16          — 16 consecutive identical accel samples mid-window
  splice            — second-half variance/mean regime change

Output: experiments/detector_validity_6b4/rate_battery_6b4.json
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from s2s_standard_v1_3.s2s_physics_v1_4_2 import PhysicsEngineV142

OUT = Path(__file__).resolve().parent / "rate_battery_6b4.json"
FS_LIST = [20.0, 25.0, 30.0, 50.0, 100.0, 200.0]
DUR_S = 8.0
RNG = np.random.default_rng(20260715)


def continuous_signals(t):
    """Shared continuous-time accel/gyro definitions (m/s^2, rad/s)."""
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
    return acc, gyr


def impact_event(t, t0=4.0, amp=14.0, decay=18.0, freq=9.0):
    """Damped oscillatory impact transient (~150 ms visible), axis x."""
    e = np.zeros(len(t))
    m = t >= t0
    dt_ = t[m] - t0
    e[m] = amp * np.exp(-decay * dt_) * np.sin(2 * np.pi * freq * dt_)
    return e


def build_case(kind, fs):
    n = int(round(DUR_S * fs))
    t = np.arange(n) / fs
    acc, gyr = continuous_signals(t)
    acc = acc + RNG.normal(0, 0.01, acc.shape) * np.sqrt(fs / 100.0)
    gyr = gyr + RNG.normal(0, 0.002, gyr.shape) * np.sqrt(fs / 100.0)

    if kind == "valid_impact":
        acc[:, 0] += impact_event(t)
    elif kind in ("spike20", "spike50"):
        off = 20.0 if kind == "spike20" else 50.0
        i = n // 2
        acc[i, 0] += off
    elif kind == "step5":
        acc[n // 2:, 0] += 5.0
    elif kind == "freeze16":
        i = n // 2
        acc[i:i + 16] = acc[i - 1]
    elif kind == "splice":
        acc[n // 2:] = acc[n // 2:] * 0.2 + acc[n // 2:].mean(axis=0) * 0.8 \
            + RNG.normal(0, 0.05, acc[n // 2:].shape)

    ts = (np.arange(n) * (1e9 / fs)).astype(np.int64)
    return {"timestamps_ns": ts.tolist(),
            "accel": acc.tolist(), "gyro": gyr.tolist()}


TARGET_LAWS = {
    "valid_smooth": [], "valid_impact": [],
    "spike20": ["pointwise_jerk"], "spike50": ["pointwise_jerk"],
    "step5": ["step_discontinuity"], "freeze16": ["sensor_freeze"],
    "splice": ["intra_window_splice"],
}


def main():
    results = {}
    for fs in FS_LIST:
        for kind in TARGET_LAWS:
            imu = build_case(kind, fs)
            r = PhysicsEngineV142().certify(
                imu_raw=imu, segment="waist", device_id="rate_battery",
                session_id=f"fs{fs:g}_{kind}", source_type="HIL_BIOLOGICAL")
            st = r.get("law_statuses", {})
            det = all(st.get(l) == "FAIL" for l in TARGET_LAWS[kind]) \
                if TARGET_LAWS[kind] else ("pointwise_jerk" not in
                                           r.get("laws_failed", []))
            results[f"{fs:g}Hz/{kind}"] = {
                "tier": r.get("tier"),
                "failed": sorted(r.get("laws_failed", [])),
                "target_law_status": {l: st.get(l)
                                      for l in TARGET_LAWS[kind]},
                "pointwise_jerk_status": st.get("pointwise_jerk"),
                "detected": bool(det),
            }
        print(f"fs={fs:g} done", flush=True)
    OUT.write_text(json.dumps({"battery": "6b.4 rate matrix",
                               "detector": "6b.3/v1.4.2",
                               "fs_hz": FS_LIST, "results": results},
                              indent=2))
    # compact print
    for fs in FS_LIST:
        row = {k.split("/")[1]: v["detected"] for k, v in results.items()
               if k.startswith(f"{fs:g}Hz/")}
        print(fs, row)


if __name__ == "__main__":
    main()
