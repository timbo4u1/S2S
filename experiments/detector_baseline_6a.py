#!/usr/bin/env python3
"""Milestone 6A — detector baseline reproduction (read-only).

Reproduces the previously reported Part-B-style detector observations
against the CURRENT PhysicsEngine (scoring_version 2) WITHOUT modifying
detector source code. Two evidence classes:

  A. Synthetic-signal battery — deterministic fixtures for the claims
     that cannot be read off the C-MHAD pair table (pure sine, true
     stillness, freeze@32, unit errors, timestamp gaps/jitter, steps,
     splices, high-but-plausible acceleration, orientation change).

  B. C-MHAD real-window subset — paired original/faulted
     re-certification under the CURRENT engine on a deterministic
     subset of the 5,299 non-gap stride-128 windows, reusing the
     frozen fault-injection code from experiments/cmhad_part_b.py.
     The historical full-run artifacts
     (experiments/results_cmhad_part_b_*.json/csv) were produced under
     the pre-v2 scoring engine (frozen commit 25453b3c); this run
     quantifies what changed under scoring v2 and checks whether the
     previously reported patterns persist.

Usage:
  python3 experiments/detector_baseline_6a.py --synthetic
  python3 experiments/detector_baseline_6a.py --cmhad-subset 600
  python3 experiments/detector_baseline_6a.py --all

Outputs JSON to experiments/results_detector_baseline_6a.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine  # noqa: E402

FS = 100.0
N = 256
SEED = 20261207
OUT = REPO / "experiments" / "results_detector_baseline_6a.json"


def _sha(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]


def _engine_fingerprint() -> Dict[str, Any]:
    import subprocess
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO,
        stdout=subprocess.PIPE, text=True).stdout.strip()
    f = REPO / "s2s_standard_v1_3" / "s2s_physics_v1_3.py"
    return {
        "repo_head": head,
        "engine_file_sha256": hashlib.sha256(
            f.read_bytes()).hexdigest(),
        "scoring_version": 2,
        "frozen_partb_engine_commit":
            "25453b3c47780ea502a12d23abaeaff9400e9c64",
        "note": ("Part B pair artifacts were produced under the "
                 "pre-v2 scoring engine; this baseline runs the "
                 "current engine (failed laws score 0, GOLD "
                 "requires zero fails)."),
    }


# ---------------- synthetic signal builders -------------------------

def _ts(n=N, fs=FS, jitter_ns=0, gap_after=None, gap_samples=0):
    """Regular timestamps; optional single gap (missing samples are
    removed from the stream by the caller — here we only stretch dt)."""
    dt = int(round(1e9 / fs))
    ts = []
    t = 0
    for i in range(n):
        ts.append(t)
        t += dt
        if gap_after is not None and i == gap_after:
            t += gap_samples * dt
    return ts


def _base_motion(rng, n=N):
    """Plausible waist-like motion: gravity on z + band-limited
    acceleration + modest gyro."""
    t = np.arange(n) / FS
    accel = np.stack([
        0.8 * np.sin(2 * np.pi * 0.7 * t) + 0.3 * np.sin(2 * np.pi * 2.3 * t),
        0.6 * np.cos(2 * np.pi * 0.9 * t + 0.4),
        9.81 + 0.4 * np.sin(2 * np.pi * 1.1 * t + 1.0),
    ], axis=1)
    accel += rng.normal(0, 0.01, accel.shape)
    gyro = np.stack([
        0.15 * np.sin(2 * np.pi * 0.8 * t),
        0.10 * np.cos(2 * np.pi * 1.3 * t),
        0.05 * np.sin(2 * np.pi * 0.5 * t),
    ], axis=1)
    gyro += rng.normal(0, 0.002, gyro.shape)
    return accel, gyro


def _imu(accel, gyro, ts=None, fs=FS):
    n = len(accel)
    return {
        "timestamps_ns": ts if ts is not None else _ts(n, fs),
        "accel": np.asarray(accel, dtype=float).tolist(),
        "gyro": np.asarray(gyro, dtype=float).tolist(),
    }


def _certify(engine, imu, segment="waist", session="syn"):
    return engine.certify(
        imu_raw=imu, segment=segment, device_id="baseline_6a",
        session_id=session, source_type="HIL_BIOLOGICAL")


def _view(result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "tier": result.get("tier"),
        "physics_tier": result.get("physics_tier"),
        "score": result.get("physical_law_score",
                            result.get("physics_score")),
        "assessment_status": result.get("assessment_status"),
        "laws_failed": result.get("laws_failed"),
        "laws_not_assessed": result.get("laws_not_assessed"),
        "law_statuses": result.get("law_statuses"),
        "n_laws_assessed": result.get("n_laws_assessed"),
        "scoring_version": result.get("scoring_version"),
    }


def synthetic_battery() -> Dict[str, Any]:
    rng = np.random.default_rng(SEED)
    engine = PhysicsEngine()
    cases: List[Dict[str, Any]] = []

    def add(name, kind, expected, imu, note="", fault=None):
        r = _certify(engine, imu)
        cases.append({
            "case": name, "kind": kind, "expected": expected,
            "fault": fault, "note": note,
            "seed": SEED, "n_samples": len(imu["accel"]),
            "fs_hz": FS, "source": "synthetic",
            "input_sha256": _sha(imu),
            "result": _view(r),
        })

    acc, gyr = _base_motion(rng)

    # ---- genuine valid signals (must NOT be rejected) ----
    add("valid_motion_base", "valid_control",
        "not REJECTED; freeze law PASS",
        _imu(acc, gyr), note="band-limited motion + sensor noise")

    still_acc = np.tile([0.0, 0.0, 9.81], (N, 1))
    still_acc += rng.normal(0, 0.005, still_acc.shape)
    still_gyr = rng.normal(0, 0.001, (N, 3))
    add("valid_true_stillness_noisy", "valid_control",
        "not REJECTED; sensor_freeze must NOT fire on noisy rest",
        _imu(still_acc, still_gyr),
        note="true rest with realistic ADC noise floor")

    still_exact = np.tile([0.0, 0.0, 9.81], (N, 1))
    add("valid_true_stillness_exact", "valid_control",
        "DOCUMENTED LIMITATION CHECK: exact-constant rest",
        _imu(still_exact, np.zeros((N, 3))),
        note="bit-exact stillness — indistinguishable from freeze "
             "without external evidence")

    t = np.arange(N) / FS
    per_acc = np.stack([
        1.5 * np.sin(2 * np.pi * 0.6 * t),
        1.5 * np.cos(2 * np.pi * 0.6 * t),
        9.81 + 0.5 * np.sin(2 * np.pi * 1.2 * t),
    ], axis=1)
    per_gyr = np.stack([
        0.3 * np.sin(2 * np.pi * 0.6 * t),
        np.zeros(N), np.zeros(N)], axis=1)
    add("valid_periodic_motion", "valid_control",
        "not REJECTED", _imu(per_acc, per_gyr))

    # smooth transition: blend two motion regimes over 1 s
    acc2, gyr2 = _base_motion(np.random.default_rng(SEED + 1))
    w = np.clip((np.arange(N) - N // 2) / (FS * 1.0), 0, 1)
    tr_acc = acc * (1 - w[:, None]) + acc2 * w[:, None]
    tr_gyr = gyr * (1 - w[:, None]) + gyr2 * w[:, None]
    add("valid_smooth_transition", "valid_control",
        "not REJECTED", _imu(tr_acc, tr_gyr),
        note="linear crossfade between two motion patterns")

    hi_t = np.arange(N) / FS
    hi_acc = np.stack([
        12.0 * np.sin(2 * np.pi * 3.0 * hi_t),
        8.0 * np.cos(2 * np.pi * 2.0 * hi_t),
        9.81 + 6.0 * np.sin(2 * np.pi * 2.5 * hi_t),
    ], axis=1)
    hi_gyr = np.stack([
        1.2 * np.sin(2 * np.pi * 3.0 * hi_t),
        0.8 * np.cos(2 * np.pi * 2.0 * hi_t),
        np.zeros(N)], axis=1)
    add("valid_high_plausible_accel", "valid_control",
        "not REJECTED (high but within human-plausible bounds)",
        _imu(hi_acc, hi_gyr))

    # legitimate orientation change: gravity vector rotates ~90 deg
    th = np.linspace(0, math.pi / 2, N)
    ori_acc = np.stack([
        9.81 * np.sin(th), np.zeros(N), 9.81 * np.cos(th)],
        axis=1)
    ori_acc += rng.normal(0, 0.01, ori_acc.shape)
    ori_gyr = np.stack([
        np.full(N, math.pi / 2 / (N / FS)),
        np.zeros(N), np.zeros(N)], axis=1)
    add("valid_orientation_change", "valid_control",
        "not REJECTED (gravity vector rotates smoothly)",
        _imu(ori_acc, ori_gyr),
        note="device reorientation ~90 deg over 2.56 s")

    # pure sine variants — the GOLD-assignment investigation
    ps_t = np.arange(N) / FS
    ps_acc = np.stack([
        2.0 * np.sin(2 * np.pi * 0.5 * ps_t),
        2.0 * np.cos(2 * np.pi * 0.5 * ps_t),
        np.full(N, 9.81)], axis=1)
    ps_gyr = np.zeros((N, 3))
    add("fault_pure_sine_with_gravity", "synthetic_signal",
        "INVESTIGATE: pure sinusoid + static gravity offset",
        _imu(ps_acc, ps_gyr), fault="pure_sine")

    ps2_acc = np.stack([
        2.0 * np.sin(2 * np.pi * 0.5 * ps_t),
        2.0 * np.cos(2 * np.pi * 0.5 * ps_t),
        2.0 * np.sin(2 * np.pi * 1.1 * ps_t)], axis=1)
    add("fault_pure_sine_no_gravity", "synthetic_signal",
        "INVESTIGATE: pure sinusoid, no gravity offset",
        _imu(ps2_acc, ps_gyr), fault="pure_sine_no_gravity")

    # ---- injected faults on the valid base window ----
    def faulted(mutator, name, kind, expected, note="", **kw):
        a = acc.copy(); g = gyr.copy()
        ts = _ts(N, FS, **{k: v for k, v in kw.items()
                           if k in ("gap_after", "gap_samples")})
        mutator(a, g, ts)
        add(name, kind, expected, _imu(a, g, ts=ts),
            note=note, fault=name)

    def m_spike1(a, g, ts):
        a[N // 2, 0] += 20.0
    faulted(m_spike1, "fault_spike_1sample_20ms2", "fault",
            "REJECT/FAIL expected (pointwise_jerk/jerk_bounds)",
            "isolated 1-sample +20 m/s^2 accel-x spike")

    def m_spike3(a, g, ts):
        a[N // 2 - 1:N // 2 + 2, 0] += 20.0
    faulted(m_spike3, "fault_spike_3sample_20ms2", "fault",
            "REJECT/FAIL expected (multi-sample spike)",
            "3-sample +20 m/s^2 accel-x burst")

    def m_step(a, g, ts):
        a[N // 2:, :] += np.array([2.0, -1.0, 0.5])
    faulted(m_step, "fault_step_bias_half", "fault",
            "FAIL expected (bias/offset step)",
            "+2/-1/+0.5 m/s^2 bias from midpoint onward")

    def m_splice(a, g, ts):
        a2, g2 = _base_motion(np.random.default_rng(SEED + 7))
        a[N // 2:], g[N // 2:] = a2[N // 2:], g2[N // 2:]
    faulted(m_splice, "fault_splice_second_half", "fault",
            "FAIL expected (intra_window_splice / discontinuity)",
            "second half replaced by independent motion")

    def m_freeze(k):
        def m(a, g, ts):
            s = N // 3
            a[s:s + k] = a[s]
            g[s:s + k] = g[s]
        return m
    for k in (8, 16, 32):
        faulted(m_freeze(k), f"fault_freeze_{k}samples", "fault",
                "FAIL expected for k>=10 in motion "
                "(sensor_freeze documented thresholds)",
                f"{k} consecutive identical samples, all channels")

    def m_gap(a, g, ts):
        # remove 5 samples' worth of time: timestamps jump
        pass
    # timestamp gap: keep 256 samples, stretch one dt interval
    a_gap = acc.copy(); g_gap = gyr.copy()
    ts_gap = _ts(N, FS)
    for i in range(N - 1, N // 2, -1):
        ts_gap[i] += 5 * int(1e9 / FS)
    add("fault_timestamp_gap_5samples", "fault",
        "FAIL/flag expected (sampling integrity)",
        _imu(a_gap, g_gap, ts=ts_gap),
        note="one inter-sample interval stretched by 5 missing "
             "samples; n stays 256", fault="timestamp_gap")

    # timestamp jitter sigma=3 ms
    rngj = np.random.default_rng(SEED + 3)
    jit = rngj.normal(0, 3e6, N).astype(np.int64)
    ts_jit = [int(t + j) for t, j in zip(_ts(N, FS), jit)]
    ts_jit = np.maximum.accumulate(ts_jit).tolist()
    add("fault_timestamp_jitter_3ms", "fault",
        "DOCUMENTED: jitter may be undetectable single-window",
        _imu(acc, gyr, ts=ts_jit),
        note="gaussian timestamp jitter sigma=3 ms, monotonic",
        fault="timestamp_jitter")

    # inconsistent sampling frequency: timestamps claim 50 Hz
    ts_half = [int(i * 1e9 / 50) for i in range(N)]
    add("fault_fs_mismatch_50hz", "fault",
        "FAIL expected (sample-rate inconsistency)",
        _imu(acc, gyr, ts=ts_half),
        note="sensor data unchanged; timestamps imply 50 Hz",
        fault="fs_mismatch")

    # unit errors
    add("fault_accel_g_as_ms2", "fault",
        "FAIL expected (accel ~1 g-scale values, missing 9.81)",
        _imu(acc / 9.81, gyr),
        note="accel expressed in g but passed as m/s^2",
        fault="unit_g_vs_ms2")

    add("fault_gyro_deg_as_rad", "fault",
        "FAIL expected (gyro ~57x too large)",
        _imu(acc, gyr * (180.0 / math.pi)),
        note="gyro deg/s values passed as rad/s",
        fault="unit_deg_vs_rad")

    return {"cases": cases, "engine": _engine_fingerprint(),
            "seed": SEED, "n_samples": N, "fs_hz": FS}


# ---------------- C-MHAD subset reproduction ------------------------

def cmhad_subset(n_windows: int, conditions: Optional[List[str]] = None
                 ) -> Dict[str, Any]:
    """Deterministic subset of the Part B non-gap candidate windows,
    re-certified under the CURRENT engine. Reuses the frozen fault
    builders from cmhad_part_b (injection code unchanged)."""
    import random
    import cmhad_part_b as pb
    from cmhad_adapter import PART_B_STRIDE

    candidates, info = pb.load_candidates(smoke=False)
    # deterministic subset: every k-th candidate, fixed order
    step = max(1, len(candidates) // n_windows)
    selected = candidates[::step][:n_windows]

    conds = pb.build_conditions()
    if conditions:
        wanted = set(conditions)
        conds = [c for c in conds if c["name"] in wanted]

    rng = random.Random(pb.RNG_SEED if hasattr(pb, "RNG_SEED")
                        else 20261101)
    engine = PhysicsEngine()
    out_conditions = []
    for cond in conds:
        kind = cond["fault_type"]
        extra = int(cond["extra_samples"])
        if kind == "gap":
            pool = pb.gap_candidates(selected, extra)
        else:
            pool = list(selected)
        pairs = []
        for cand in pool:
            cid = pb._candidate_id(cand)
            try:
                src = pb.get_source(cand, extra_samples=extra)
                fault_raw, meta, donor = pb.apply_fault(
                    cond, src, rng, cand, candidates)
                orig = pb.result_view(pb.certify_raw(src, cand))
                fault = pb.result_view(
                    pb.certify_raw(fault_raw, cand))
                pair = pb.evaluate_pair(
                    orig, fault, cond.get("target_laws", []))
                pairs.append({
                    "id": cid,
                    "subject": cand["subject"],
                    "trial": cand["trial"],
                    "window_index": cand["window_index"],
                    "original_tier": orig["tier"],
                    "faulted_tier": fault["tier"],
                    "primary_eligible": pair["primary_eligible"],
                    "primary_detected": pair["primary_detected"],
                    "targeted_eligible": pair["targeted_eligible"],
                    "targeted_detected": pair["targeted_detected"],
                    "tier_eligible": pair["tier_eligible"],
                    "tier_deteriorated": pair["tier_deteriorated"],
                    "new_failures": pair["new_failures"],
                    "injection": meta,
                })
            except Exception as e:  # record, do not hide
                pairs.append({"id": cid, "subject": cand["subject"],
                              "trial": cand["trial"],
                              "window_index": cand["window_index"],
                              "error": f"{type(e).__name__}: {e}"})
        n = len(pairs)
        errs = sum(1 for p in pairs if "error" in p)
        prim_el = sum(1 for p in pairs if p.get("primary_eligible"))
        prim_det = sum(1 for p in pairs
                       if p.get("primary_detected"))
        targ_el = sum(1 for p in pairs if p.get("targeted_eligible"))
        targ_det = sum(1 for p in pairs
                       if p.get("targeted_detected"))
        tier_el = sum(1 for p in pairs if p.get("tier_eligible"))
        tier_det = sum(1 for p in pairs
                       if p.get("tier_deteriorated"))
        out_conditions.append({
            "condition": cond["name"],
            "fault_type": kind,
            "severity": cond["severity"],
            "role": cond["role"],
            "target_laws": cond.get("target_laws", []),
            "pairs": n, "errors": errs,
            "primary": {"eligible": prim_el, "detected": prim_det,
                        "rate": (prim_det / prim_el)
                        if prim_el else None},
            "targeted": {"eligible": targ_el, "detected": targ_det,
                         "rate": (targ_det / targ_el)
                         if targ_el else None},
            "tier_deterioration": {"eligible": tier_el,
                                   "detected": tier_det,
                                   "rate": (tier_det / tier_el)
                                   if tier_el else None},
            "faulted_tier_distribution": _dist(
                p.get("faulted_tier") for p in pairs),
            "original_tier_distribution": _dist(
                p.get("original_tier") for p in pairs),
        })
        print(f"  {cond['name']}: primary {prim_det}/{prim_el}, "
              f"targeted {targ_det}/{targ_el}, "
              f"tier-det {tier_det}/{tier_el}", flush=True)

    return {"subset": {
                "requested": n_windows,
                "stride": PART_B_STRIDE,
                "candidate_pool": info["non_gap_candidates_before_smoke_limit"],
                "selected": len(selected),
                "selection_rule":
                    "deterministic every-k-th of the frozen "
                    "non-gap candidate order",
            },
            "conditions": out_conditions,
            "engine": _engine_fingerprint(),
            "note": ("Subset reproduction under scoring v2; the "
                     "authoritative historical numbers remain in "
                     "results_cmhad_part_b_summary.json (pre-v2 "
                     "engine). Compare per-condition rates, not "
                     "exact counts.")}


def _dist(vals) -> Dict[str, int]:
    d: Dict[str, int] = {}
    for v in vals:
        d[str(v)] = d.get(str(v), 0) + 1
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--cmhad-subset", type=int, default=0,
                    metavar="N")
    ap.add_argument("--conditions", type=str, default="",
                    help="comma-separated condition names")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    doc: Dict[str, Any] = {"engine": _engine_fingerprint(),
                           "generated_by":
                               "experiments/detector_baseline_6a.py"}
    if args.synthetic or args.all or not (
            args.cmhad_subset or args.conditions):
        print("[6a] synthetic battery ...", flush=True)
        doc["synthetic"] = synthetic_battery()
    if args.cmhad_subset or args.all:
        conds = args.conditions.split(",") if args.conditions else None
        print(f"[6a] C-MHAD subset n={args.cmhad_subset} ...",
              flush=True)
        doc["cmhad_subset"] = cmhad_subset(
            args.cmhad_subset or 300, conds)

    args.out.write_text(json.dumps(doc, indent=1, default=str))
    print(f"[6a] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
