#!/usr/bin/env python3
"""Compare reproduction results.json files against the recorded
historical outcomes. Does not retrain; reads existing results.

Usage:
  python summarize_results.py --exp74 <dir-with-results/results.json> \
      --exp75 <dir-with-results/results.json>
"""
import argparse
import json
import sys

# Historical recorded means (success rate over paired seeds)
EXPECTED_74 = {
    "clean_full": 0.144, "corrupted_none": 0.0,
    "s2s_diagnostic": 0.004, "random_matched": 0.0,
    "oracle_all": 0.144,
}
EXPECTED_75 = {
    "clean_full": 0.088, "corrupted_none": 0.0,
    "s2s_constant_only": 0.008, "random_matched_constant": 0.0,
    "s2s_combined": 0.124, "random_matched_combined": 0.0,
    "synthetic_oracle_all": 0.124,
}
TOL = 0.005


def arm_means(path):
    d = json.loads(open(path).read())
    arms = d.get("arms", {})
    out = {}
    for name, a in arms.items():
        if name == "untrained_floor":
            out[name] = a["summary"]["success_rate"]
            continue
        seeds = a.get("seeds", {})
        if seeds:
            out[name] = sum(v["summary"]["success_rate"]
                            for v in seeds.values()) / len(seeds)
    return out, d.get("config", {})


def check(tag, got, exp):
    print(f"\n== {tag} ==")
    ok = True
    for arm, e in exp.items():
        if e is None:
            continue
        g = got.get(arm)
        match = g is not None and abs(g - e) <= TOL
        ok &= match
        print(f"  {arm:26s} got={g} expected~{e} "
              f"{'OK' if match else 'MISMATCH'}")
    extra = [a for a in got if a not in exp]
    for a in extra:
        print(f"  {a:26s} got={got[a]:.3f} (not in expected table)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp74")
    ap.add_argument("--exp75")
    args = ap.parse_args()
    ok = True
    if args.exp74:
        got, cfg = arm_means(args.exp74)
        print("8.2.7.4 config:", json.dumps(
            {k: cfg[k] for k in ("train_steps", "batch", "lr", "horizon",
                                 "train_seeds", "eval_seeds",
                                 "corruption_seed") if k in cfg}))
        ok &= check("8.2.7.4", got, EXPECTED_74)
    if args.exp75:
        got, cfg = arm_means(args.exp75)
        print("8.2.7.5 config:", json.dumps(
            {k: cfg[k] for k in ("train_steps", "batch", "lr", "horizon",
                                 "train_seeds", "eval_seeds",
                                 "corruption_seed") if k in cfg}))
        ok &= check("8.2.7.5", got, EXPECTED_75)
    print(f"\nSUMMARY {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
