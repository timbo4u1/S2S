#!/usr/bin/env python3
"""Milestone 6A — warmed, repeated PhysicsEngine latency benchmark.

Replaces the single-shot `test_latency_budget` measurement style with
a benchmark that reports warm-up count, measured iterations, median,
P95, environment and Python version. The intended performance budget
(5 ms/window) is RETAINED as the assertion threshold; this script only
improves measurement quality. It does not modify PhysicsEngine.

Usage:
  python3 benchmarks/latency_benchmark.py [--iters 200] [--warmup 20]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine  # noqa: E402

BUDGET_MS = 5.0


def _fixture(n=256, fs=100.0):
    acc = [[math.sin(i * 0.1) * 2, math.cos(i * 0.1) * 1.5, 9.81]
           for i in range(n)]
    gyro = [[0.05 * math.sin(i * 0.1), 0.0, 0.0] for i in range(n)]
    ts = [int(i * 1e9 / fs) for i in range(n)]
    return {"timestamps_ns": ts, "accel": acc, "gyro": gyro}


def run(iters: int, warmup: int) -> dict:
    engine = PhysicsEngine()
    imu = _fixture()
    for _ in range(warmup):
        engine.certify(imu_raw=imu, segment="forearm")
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        engine.certify(imu_raw=imu, segment="forearm")
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    p50 = statistics.median(samples)
    p95 = samples[int(math.ceil(0.95 * len(samples))) - 1]
    return {
        "warmup_iterations": warmup,
        "measured_iterations": iters,
        "median_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "mean_ms": round(statistics.mean(samples), 4),
        "min_ms": round(samples[0], 4),
        "max_ms": round(samples[-1], 4),
        "budget_ms": BUDGET_MS,
        "budget_pass_median": p50 < BUDGET_MS,
        "budget_pass_p95": p95 < BUDGET_MS,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "engine_file_sha256": hashlib.sha256(
            (REPO / "s2s_standard_v1_3" / "s2s_physics_v1_3.py")
            .read_bytes()).hexdigest(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--reps", type=int, default=1,
                    help="repeat the whole benchmark N times")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    runs = [run(args.iters, args.warmup) for _ in range(args.reps)]
    doc = {"benchmark": "physics_engine_certify_latency",
           "budget_ms": BUDGET_MS,
           "note": ("Warmed repeated benchmark; median and P95 "
                    "reported. Budget retained at 5 ms/window — "
                    "measurement only, PhysicsEngine unchanged."),
           "runs": runs}
    text = json.dumps(doc, indent=1)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
        print(f"[latency] wrote {args.out}", file=sys.stderr)
    return 0 if all(r["budget_pass_median"] for r in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
