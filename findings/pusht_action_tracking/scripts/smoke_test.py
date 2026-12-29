#!/usr/bin/env python3
"""Reduced smoke test for the preserved PushT harnesses.

Imports the ACTUAL harness module (no reimplementation) and runs:
  - dataset load + episode spans + window construction (real code)
  - _train with a reduced step count (default 200 vs 20000)
  - _evaluate on a few rollout seeds (default 2 vs 50)

This verifies the code path executes end-to-end; it does NOT
reproduce the historical results — use the full `train` stage for
that (see REPRODUCIBILITY.md).

Usage:
  python smoke_test.py --harness <path-to-harness-dir> \
      [--steps 200] [--eval-seeds 200000,200001]

<harness> is a directory containing the experiment layout expected
by the harness: data/pusht_v3[/corrupted...], src/ with the harness
script, results/.
"""
import argparse
import importlib.util
import sys
from pathlib import Path


def load_module(harness_dir, script_name):
    src = Path(harness_dir) / "src" / script_name
    spec = importlib.util.spec_from_file_location(
        script_name.replace(".py", ""), src)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(src.parent))
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", required=True)
    ap.add_argument("--script", default=None,
                    help="harness script filename (auto-detected)")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--eval-seeds", default="200000,200001")
    args = ap.parse_args()

    hd = Path(args.harness)
    script = args.script
    if script is None:
        for cand in ("s2s_vs_random.py", "phase_b.py"):
            if (hd / "src" / cand).exists():
                script = cand
                break
    if not script:
        raise SystemExit("no harness script found under "
                         f"{hd}/src")

    mod = load_module(hd, script)
    seeds = [int(s) for s in args.eval_seeds.split(",")]

    # clean_full arm windows via the harness's own functions
    cols = mod.load_rows(mod.DATA)
    spans = mod.episode_spans(cols)
    retain = sorted(spans)
    X, Y = mod._windows(cols, spans, retain)
    print(f"harness={script} dataset={mod.DATA}")
    print(f"windows: {X.shape}, retain {len(retain)} episodes")

    model = mod._train(X, Y, seed=mod.TRAIN_SEEDS[0],
                       steps=args.steps)
    recs = mod._evaluate(model, seeds=seeds)
    summ = mod._summarize(recs)
    print(f"smoke train steps={args.steps} seeds={seeds}")
    print(f"smoke eval: {summ}")
    print("SMOKE PASS (code path executed; not a result reproduction)")


if __name__ == "__main__":
    main()
