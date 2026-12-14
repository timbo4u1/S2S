#!/usr/bin/env python3
"""6B.5 splice-detector sensitivity battery (development data only).

Exercises check_intra_window_splice_v3 (frozen 6b.3) vs v4 (6b.4)
across sampling rates and signal durations, on the SAME
continuous-time definitions. All signals are synthetic — no
holdout data is touched.

Grid: fs in {20,25,30,50,100,200} Hz x duration in {4.2, 8.0} s.

Cases:
  stillness        — near-rest noise floor
  smooth_motion    — band-limited oscillation, no transition
  ramp_transition  — posture change via 200 ms smooth ramp (valid)
  fast_transition  — posture change via 50 ms ramp (valid, brisk)
  impact           — motion + damped 150 ms impact transient
  regime_splice    — second-half mean/variance replacement (injected)
  donor_splice     — second half from independent motion realisation
  step_discontinuity — instantaneous +3 m/s^2 offset (adversarial:
                       physically implausible as human motion, kept
                       as a boundary probe — outcome reported, not
                       assumed)

Output: splice_battery_6b5.json
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from s2s_standard_v1_3.s2s_physics_v1_4_2 import (
    PhysicsEngineV142, check_intra_window_splice_v3)
from s2s_standard_v1_3.s2s_physics_v1_4_3 import (
    PhysicsEngineV143, check_intra_window_splice_v4)

OUT = Path(__file__).resolve().parent / "splice_battery_6b5.json"
FS_LIST = [20.0, 25.0, 30.0, 50.0, 100.0, 200.0]
DUR_LIST = [4.2, 8.0]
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


def build_case(kind, fs, dur):
    n = int(round(dur * fs))
    t = np.arange(n) / fs
    acc, gyr = base_signals(t, seed=7)
    mid = n // 2
    if kind == "stillness":
        acc = 9.81 * np.tile([0.0, 0.0, 1.0], (n, 1)) \
            + RNG.normal(0, 0.02, (n, 3))
        acc[:, 0] += RNG.normal(0, 0.02, n)
        acc[:, 1] += RNG.normal(0, 0.02, n)
        gyr = RNG.normal(0, 0.005, (n, 3))
    elif kind == "ramp_transition":
        ramp = np.clip((t - t[mid]) / 0.2, 0, 1)  # 200 ms
        acc[:, 0] += 3.0 * ramp
        acc[:, 2] += 1.5 * ramp
    elif kind == "fast_transition":
        ramp = np.clip((t - t[mid]) / 0.05, 0, 1)  # 50 ms
        acc[:, 0] += 3.0 * ramp
        acc[:, 2] += 1.5 * ramp
    elif kind == "impact":
        dt_ = t - t[mid]
        m = t >= t[mid]
        acc[m, 0] += 14.0 * np.exp(-18.0 * dt_[m]) \
            * np.sin(2 * np.pi * 9.0 * dt_[m])
    elif kind == "regime_splice":
        seg = acc[mid:]
        acc[mid:] = seg * 0.3 + RNG.normal(0, 0.15, seg.shape) \
            + np.array([2.0, -1.0, 0.5])
        gyr[mid:] = RNG.normal(0, 0.05, gyr[mid:].shape)
    elif kind == "donor_splice":
        # independent realisation of different dynamics
        t2 = np.arange(n - mid) / fs
        acc[mid:] = np.stack([
            1.2 * np.sin(2 * np.pi * 1.9 * t2 + 1.0),
            1.1 * np.cos(2 * np.pi * 2.3 * t2),
            9.81 + 0.6 * np.sin(2 * np.pi * 0.4 * t2),
        ], axis=1) + RNG.normal(0, 0.03, (n - mid, 3))
        gyr[mid:] = np.stack([
            0.5 * np.sin(2 * np.pi * 2.1 * t2),
            0.4 * np.cos(2 * np.pi * 1.7 * t2),
            np.zeros(n - mid)], axis=1)
    elif kind == "step_discontinuity":
        acc[mid:, 0] += 3.0  # instantaneous offset, all axes intact
    return acc, gyr, t


def imu(acc, gyr, t):
    return {
        "timestamps_ns": [int(round(x * 1e9)) for x in t],
        "accel": acc.tolist(),
        "gyro": gyr.tolist(),
    }


def certify(engine_cls, acc, gyr, t):
    return engine_cls().certify(
        imu(acc, gyr, t), segment="torso", device_id="batt",
        session_id="b", source_type="HIL_BIOLOGICAL")


def view(r):
    return {
        "tier": r.get("tier"),
        "failed": sorted(r.get("laws_failed", [])),
        "statuses": r.get("law_statuses", {}),
    }


CASES = ["stillness", "smooth_motion", "ramp_transition",
         "fast_transition", "impact", "regime_splice",
         "donor_splice", "step_discontinuity"]


def main():
    rows = []
    for dur in DUR_LIST:
        for fs in FS_LIST:
            for kind in CASES:
                acc, gyr, t = build_case(kind, fs, dur)
                raw = imu(acc, gyr, t)
                o3 = check_intra_window_splice_v3(raw)
                o4 = check_intra_window_splice_v4(raw)
                r3 = view(certify(PhysicsEngineV142, acc, gyr, t))
                r4 = view(certify(PhysicsEngineV143, acc, gyr, t))
                rows.append({
                    "dur_s": dur, "fs": fs, "case": kind,
                    "splice_v3": {"ok": o3[0], "conf": o3[1]},
                    "splice_v4": {"ok": o4[0], "conf": o4[1],
                                  "detail": {k: v for k, v in
                                             o4[2].items()
                                             if k in ("score",
                                                      "half_score",
                                                      "best_rel_jump",
                                                      "jump_local_score",
                                                      "skip",
                                                      "result")}},
                    "engine_v142": {"tier": r3["tier"],
                                    "splice": r3["statuses"].get(
                                        "intra_window_splice")},
                    "engine_v143": {"tier": r4["tier"],
                                    "splice": r4["statuses"].get(
                                        "intra_window_splice")},
                })
                print(f"dur={dur} fs={fs:5.0f} {kind:20s} "
                      f"v3={str(o3[0]):5s} v4={str(o4[0]):5s}",
                      flush=True)
    OUT.write_text(json.dumps({"rows": rows}, indent=1, default=str))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
