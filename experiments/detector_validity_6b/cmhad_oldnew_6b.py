#!/usr/bin/env python3
"""
cmhad_oldnew_6b.py — C-MHAD exposed old-vs-new detector comparison (6B).

Reuses the FROZEN Part B candidate loading and fault injection
(experiments/cmhad_part_b.py) so faulted windows are bit-identical to
the 6A baseline run. Every window is certified TWICE: once with the
frozen v1.3 engine (old) and once with the v1.4 detector revision
(new). C-MHAD is an EXPOSED comparison dataset — results here are
development evidence, not blind-holdout certification.

Metrics per engine, per condition:
  - primary_new_failure / targeted_detection / tier_deterioration
    (same definitions as Part B evaluate_pair)
  - valid-control stats on ORIGINAL windows: tier distribution and
    per-law FAIL rates = false-rejection proxy (criterion C8)

The v1.4-only laws (step_discontinuity, timestamp_integrity) are not
in the Part B target_laws; their firings are captured via
new_failures and reported separately per fault family.

Usage:
  python3 experiments/detector_validity_6b/cmhad_oldnew_6b.py \
      --windows 400 --out experiments/detector_validity_6b/cmhad_oldnew_6b.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine          # noqa: E402
from s2s_standard_v1_3.s2s_physics_v1_4 import PhysicsEngineV14      # noqa: E402
import cmhad_part_b as pb                                            # noqa: E402

OUT = REPO / "experiments" / "detector_validity_6b" / "cmhad_oldnew_6b.json"

# v1.4-only laws worth reporting per fault family (not Part B targets)
V14_EXTRA_TARGETS = {
    "freeze": ["sensor_freeze"],
    "spike": ["pointwise_jerk"],
    "splice": ["intra_window_splice"],
    "jitter": ["timestamp_integrity"],
}


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def certify(raw: Dict[str, np.ndarray], candidate: Dict[str, Any],
            engine) -> Dict[str, Any]:
    """Same contract as pb.certify_raw but with an injectable engine."""
    imu_raw = {
        "timestamps_ns": [int(x) for x in raw["timestamps_ns"]],
        "accel": raw["accel"].tolist(),
        "gyro": raw["gyro"].tolist(),
    }
    return engine.certify(
        imu_raw=imu_raw,
        segment=pb.SEGMENT,
        device_id="C-MHAD-Shimmer3-waist",
        session_id=f"S{candidate['subject']:02d}_T{candidate['trial']:02d}",
    )


def _rates(pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _m(key_el, key_det):
        el = sum(1 for p in pairs if p.get(key_el))
        det = sum(1 for p in pairs if p.get(key_det))
        return {"eligible": el, "detected": det,
                "rate": (det / el) if el else None}
    return {
        "pairs": len(pairs),
        "errors": sum(1 for p in pairs if "error" in p),
        "primary": _m("primary_eligible", "primary_detected"),
        "targeted": _m("targeted_eligible", "targeted_detected"),
        "tier_deterioration": _m("tier_eligible", "tier_deteriorated"),
        "new_law_fired": sum(
            1 for p in pairs
            if p.get("new_failures") and any(
                f in ("step_discontinuity", "timestamp_integrity",
                      "intra_window_splice", "pointwise_jerk",
                      "sensor_freeze") for f in p["new_failures"])),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=400)
    ap.add_argument("--conditions", type=str, default="")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    candidates, info = pb.load_candidates(smoke=False)
    step = max(1, len(candidates) // args.windows)
    selected = candidates[::step][: args.windows]

    conds = pb.build_conditions()
    if args.conditions:
        wanted = set(args.conditions.split(","))
        conds = [c for c in conds if c["name"] in wanted]

    engines = {"v1.3_old": PhysicsEngine(), "v1.4_new": PhysicsEngineV14()}
    # NOTE: fresh engine per certification is required for
    # inter_window_continuity state; certify() is called on per-window
    # raws, but the engine object accumulates _last_terminal_state.
    # pb.certify_raw uses a FRESH engine per window; replicate that.

    rng = random.Random(pb.RNG_SEED)
    results: Dict[str, Any] = {"subset": {
        "requested": args.windows, "selected": len(selected),
        "candidate_pool": info["non_gap_candidates_before_smoke_limit"],
        "selection_rule": "deterministic every-k-th (same as 6A)",
    }, "conditions": [], "valid_controls": {}}

    # ---- valid-control pass: ORIGINAL windows only, both engines ----
    print("== valid controls (original windows) ==", flush=True)
    vc = {"v1.3_old": {"tiers": {}, "law_fails": {}},
          "v1.4_new": {"tiers": {}, "law_fails": {}}}
    n_valid = 0
    for cand in selected[:: max(1, len(selected) // 120)][:120]:
        try:
            src = pb.get_source(cand, extra_samples=0)
        except Exception:
            continue
        n_valid += 1
        for ename, ecls in (("v1.3_old", PhysicsEngine),
                            ("v1.4_new", PhysicsEngineV14)):
            res = certify(src, cand, ecls())
            view = pb.result_view(res)
            vc[ename]["tiers"][view["tier"]] = \
                vc[ename]["tiers"].get(view["tier"], 0) + 1
            for law in view["failed"]:
                vc[ename]["law_fails"][law] = \
                    vc[ename]["law_fails"].get(law, 0) + 1
    results["valid_controls"] = {"n_windows": n_valid, **vc}
    for ename in vc:
        print(f"  {ename}: tiers={vc[ename]['tiers']}", flush=True)

    # ---- fault conditions ----
    for cond in conds:
        kind = cond["fault_type"]
        extra = int(cond["extra_samples"])
        pool = (pb.gap_candidates(selected, extra) if kind == "gap"
                else list(selected))
        per_engine = {"v1.3_old": [], "v1.4_new": []}
        for cand in pool:
            cid = pb._candidate_id(cand)
            try:
                src = pb.get_source(cand, extra_samples=extra)
                fault_raw, meta, donor = pb.apply_fault(
                    cond, src, rng, cand, candidates)
                orig_new = certify(src, cand, PhysicsEngineV14())
                orig_old = certify(src, cand, PhysicsEngine())
                fault_new = certify(fault_raw, cand, PhysicsEngineV14())
                fault_old = certify(fault_raw, cand, PhysicsEngine())
                ov_n, fv_n = pb.result_view(orig_new), pb.result_view(fault_new)
                ov_o, fv_o = pb.result_view(orig_old), pb.result_view(fault_old)
                pn = pb.evaluate_pair(ov_n, fv_n, cond.get("target_laws", []))
                po = pb.evaluate_pair(ov_o, fv_o, cond.get("target_laws", []))
                for tag, pair in (("v1.4_new", pn), ("v1.3_old", po)):
                    per_engine[tag].append({
                        "id": cid, "subject": cand["subject"],
                        "trial": cand["trial"],
                        "window_index": cand["window_index"],
                        "primary_eligible": pair["primary_eligible"],
                        "primary_detected": pair["primary_detected"],
                        "targeted_eligible": pair["targeted_eligible"],
                        "targeted_detected": pair["targeted_detected"],
                        "tier_eligible": pair["tier_eligible"],
                        "tier_deteriorated": pair["tier_deteriorated"],
                        "new_failures": pair["new_failures"],
                        "original_tier": pair["original_view"]["tier"],
                        "faulted_tier": pair["faulted_view"]["tier"],
                        "injection": meta,
                    })
            except Exception as e:
                for tag in per_engine:
                    per_engine[tag].append({
                        "id": cid, "subject": cand["subject"],
                        "trial": cand["trial"],
                        "window_index": cand["window_index"],
                        "error": f"{type(e).__name__}: {e}"})
        row = {"condition": cond["name"], "fault_type": kind,
               "severity": cond["severity"], "role": cond["role"],
               "target_laws": cond.get("target_laws", []),
               "v14_extra_targets": V14_EXTRA_TARGETS.get(kind, []),
               "engines": {}}
        for ename, pairs in per_engine.items():
            row["engines"][ename] = _rates(pairs)
            r = row["engines"][ename]
            print(f"  {cond['name']:28s} {ename}: primary "
                  f"{r['primary']['detected']}/{r['primary']['eligible']} "
                  f"targeted {r['targeted']['detected']}/"
                  f"{r['targeted']['eligible']} "
                  f"tier-det {r['tier_deterioration']['detected']}/"
                  f"{r['tier_deterioration']['eligible']} "
                  f"newlaw {r['new_law_fired']}", flush=True)
        results["conditions"].append(row)

    results["engine_sources"] = {
        "v1.3_old": {"file": "s2s_standard_v1_3/s2s_physics_v1_3.py",
                     "sha256": _sha_file(
                         REPO / "s2s_standard_v1_3/s2s_physics_v1_3.py")},
        "v1.4_new": {"file": "s2s_standard_v1_3/s2s_physics_v1_4.py",
                     "sha256": _sha_file(
                         REPO / "s2s_standard_v1_3/s2s_physics_v1_4.py")},
        "harness": {"file": str(Path(__file__).relative_to(REPO)),
                    "sha256": _sha_file(Path(__file__))},
        "part_b": {"file": "experiments/cmhad_part_b.py",
                   "sha256": _sha_file(REPO / "experiments/cmhad_part_b.py")},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, default=str))
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
