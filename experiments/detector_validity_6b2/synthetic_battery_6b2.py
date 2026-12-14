#!/usr/bin/env python3
"""Milestone 6B.2 — synthetic battery for detector revision 6b.2.

Same deterministic cases as 6B.1 (experiments/detector_baseline_6a.py
builders) certified with v1.3 / 6b.1 / 6b.2 for comparison.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

spec = importlib.util.spec_from_file_location(
    "db6a", REPO / "experiments" / "detector_baseline_6a.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine
from s2s_standard_v1_3.s2s_physics_v1_4 import PhysicsEngineV14
from s2s_standard_v1_3.s2s_physics_v1_4_1 import PhysicsEngineV141

OUT = REPO / "experiments" / "detector_validity_6b2" / \
    "synthetic_battery_6b2.json"


def build_cases():
    rng = np.random.default_rng(m.SEED)
    N, FS = m.N, m.FS
    acc, gyr = m._base_motion(rng)
    cases = []

    def add(name, kind, imu):
        cases.append({"case": name, "kind": kind, "imu": imu})

    add("valid_motion_base", "valid_control", m._imu(acc, gyr))

    still_acc = np.tile([0.0, 0.0, 9.81], (N, 1))
    still_acc += rng.normal(0, 0.005, still_acc.shape)
    still_gyr = rng.normal(0, 0.001, (N, 3))
    add("valid_true_stillness_noisy", "valid_control",
        m._imu(still_acc, still_gyr))

    still_exact = np.tile([0.0, 0.0, 9.81], (N, 1))
    add("valid_true_stillness_exact", "valid_control",
        m._imu(still_exact, np.zeros((N, 3))))

    t = np.arange(N) / FS
    per_acc = np.stack([
        1.5 * np.sin(2 * np.pi * 0.6 * t),
        1.5 * np.cos(2 * np.pi * 0.6 * t),
        9.81 + 0.5 * np.sin(2 * np.pi * 1.2 * t)], axis=1)
    per_gyr = np.stack([
        0.3 * np.sin(2 * np.pi * 0.6 * t),
        np.zeros(N), np.zeros(N)], axis=1)
    add("valid_periodic_motion", "valid_control", m._imu(per_acc, per_gyr))

    acc2, gyr2 = m._base_motion(np.random.default_rng(m.SEED + 1))
    w = np.clip((np.arange(N) - N // 2) / (FS * 1.0), 0, 1)
    add("valid_smooth_transition", "valid_control",
        m._imu(acc * (1 - w[:, None]) + acc2 * w[:, None],
               gyr * (1 - w[:, None]) + gyr2 * w[:, None]))

    ht = np.arange(N) / FS
    hi_acc = np.stack([
        12.0 * np.sin(2 * np.pi * 3.0 * ht),
        8.0 * np.cos(2 * np.pi * 2.0 * ht),
        9.81 + 6.0 * np.sin(2 * np.pi * 2.5 * ht)], axis=1)
    hi_gyr = np.stack([
        1.2 * np.sin(2 * np.pi * 3.0 * ht),
        0.8 * np.cos(2 * np.pi * 2.0 * ht),
        np.zeros(N)], axis=1)
    add("valid_high_plausible_accel", "valid_control",
        m._imu(hi_acc, hi_gyr))

    th = np.linspace(0, np.pi / 2, N)
    ori_acc = np.stack([
        9.81 * np.sin(th), np.zeros(N), 9.81 * np.cos(th)], axis=1)
    ori_acc += rng.normal(0, 0.01, ori_acc.shape)
    ori_gyr = np.stack([
        np.full(N, np.pi / 2 / (N / FS)),
        np.zeros(N), np.zeros(N)], axis=1)
    add("valid_orientation_change", "valid_control",
        m._imu(ori_acc, ori_gyr))

    pt = np.arange(N) / FS
    ps_acc = np.stack([
        2.0 * np.sin(2 * np.pi * 0.5 * pt),
        2.0 * np.cos(2 * np.pi * 0.5 * pt),
        np.full(N, 9.81)], axis=1)
    ps_gyr = np.zeros((N, 3))
    add("fault_pure_sine_with_gravity", "synthetic_signal",
        m._imu(ps_acc, ps_gyr))
    ps2_acc = np.stack([
        2.0 * np.sin(2 * np.pi * 0.5 * pt),
        2.0 * np.cos(2 * np.pi * 0.5 * pt),
        2.0 * np.sin(2 * np.pi * 1.1 * pt)], axis=1)
    add("fault_pure_sine_no_gravity", "synthetic_signal",
        m._imu(ps2_acc, ps_gyr))

    def faulted(mutator, name):
        a = acc.copy()
        g = gyr.copy()
        ts = m._ts(N, FS)
        mutator(a, g, ts)
        add(name, "fault", m._imu(a, g, ts=ts))

    def m_spike1(a, g, ts):
        a[N // 2, 0] += 20.0
    faulted(m_spike1, "fault_spike_1sample_20ms2")

    def m_spike1_5(a, g, ts):
        a[N // 2, 0] += 5.0
    faulted(m_spike1_5, "fault_spike_1sample_5ms2")

    def m_spike3(a, g, ts):
        a[N // 2 - 1:N // 2 + 2, 0] += 20.0
    faulted(m_spike3, "fault_spike_3sample_20ms2")

    def m_step2(a, g, ts):
        a[N // 2:, 2] += 2.0
    faulted(m_step2, "fault_step_p2_z")

    def m_step5(a, g, ts):
        a[N // 2:, 2] += 5.0
    faulted(m_step5, "fault_step_p5_z")

    def m_step5vec(a, g, ts):
        a[N // 2:] += np.array([3.0, -4.0, 0.0])
    faulted(m_step5vec, "fault_step_vec5")

    def m_splice(a, g, ts):
        tt = np.arange(N) / FS
        alt_acc = np.stack([
            3.0 * np.sin(2 * np.pi * 1.5 * tt + 0.7),
            2.0 * np.cos(2 * np.pi * 1.1 * tt),
            9.81 + 1.5 * np.sin(2 * np.pi * 2.0 * tt)], axis=1)
        alt_acc += np.random.default_rng(m.SEED + 11).normal(
            0, 0.02, alt_acc.shape)
        alt_gyr = np.stack([
            0.8 * np.sin(2 * np.pi * 1.5 * tt),
            0.5 * np.cos(2 * np.pi * 1.1 * tt),
            np.zeros(N)], axis=1)
        a[N // 2:] = alt_acc[N // 2:]
        g[N // 2:] = alt_gyr[N // 2:]
    faulted(m_splice, "fault_splice_second_half")

    for k in (8, 16, 24, 32):
        def m_frz(a, g, ts, k=k):
            a[N - k:] = a[N - k - 1]
        faulted(m_frz, f"fault_freeze_{k}")

    def m_gap(a, g, ts):
        keep = [i for i in range(N) if not (100 <= i < 105)]
        a[:] = a[keep]
        g[:] = g[keep]
        ts[:] = [ts[i] for i in keep]

    def m_jitter(a, g, ts):
        jr = np.random.default_rng(m.SEED + 3)
        for i in range(1, N):
            ts[i] = ts[i - 1] + int(round(1e9 / FS)) + int(
                jr.normal(0, 3e6))
    faulted(m_jitter, "fault_jitter_3ms")

    def m_fs50(a, g, ts):
        for i in range(N):
            ts[i] = i * 20_000_000
    faulted(m_fs50, "fault_fs_mismatch_50hz")
    cases[-1]["imu"]["declared_hz"] = 100.0

    def m_dup(a, g, ts):
        # 5% duplicate clock ticks (ms-quantization artifact)
        for i in range(1, N, 20):
            ts[i] = ts[i - 1]
    faulted(m_dup, "fault_duplicate_ticks_5pct")

    def m_dupheavy(a, g, ts):
        # ~50% duplicate ticks — clock too coarse to verify
        for i in range(1, N):
            if i % 2 == 0:
                ts[i] = ts[i - 1]
    faulted(m_dupheavy, "fault_duplicate_ticks_50pct")

    def m_g_units(a, g, ts):
        a /= 9.80665
    faulted(m_g_units, "fault_accel_g_as_ms2")

    def m_gyro_deg(a, g, ts):
        g *= 180.0 / np.pi
    faulted(m_gyro_deg, "fault_gyro_deg_as_rad")

    return cases


def _view(r):
    return {
        "tier": r.get("tier"),
        "score": r.get("physical_law_score"),
        "laws_failed": r.get("laws_failed"),
        "laws_not_assessed": r.get("laws_not_assessed"),
        "law_statuses": r.get("law_statuses"),
        "detector_revision": r.get("detector_revision",
                                   r.get("tool")),
        "coverage": r.get("evidence_coverage"),
    }


def main():
    cases = build_cases()
    out = []
    for c in cases:
        imu = c["imu"]
        ro = PhysicsEngine().certify(
            imu_raw=imu, segment="waist", device_id="6b2",
            session_id="syn", source_type="HIL_BIOLOGICAL")
        r1 = PhysicsEngineV14().certify(
            imu_raw=imu, segment="waist", device_id="6b2",
            session_id="syn", source_type="HIL_BIOLOGICAL")
        r2 = PhysicsEngineV141().certify(
            imu_raw=imu, segment="waist", device_id="6b2",
            session_id="syn", source_type="HIL_BIOLOGICAL")
        out.append({
            "case": c["case"], "kind": c["kind"],
            "old": _view(ro), "6b1": _view(r1), "6b2": _view(r2),
        })
        print(f"{c['case']:34s} old={ro['tier']:9s} "
              f"6b1={r1['tier']:9s} 6b2={r2['tier']:9s} "
              f"6b2_failed={r2['laws_failed']}")

    doc = {
        "seed": m.SEED, "n_samples": m.N, "fs_hz": m.FS,
        "engines": ["s2s_physics_v1_3", "s2s_physics_v1_4 (6b.1)",
                    "s2s_physics_v1_4_1 (6b.2)"],
        "cases": out,
    }
    OUT.write_text(json.dumps(doc, indent=1, default=str))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
