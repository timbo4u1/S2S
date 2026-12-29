#!/usr/bin/env python3
"""Verify pinned inputs for PushT reproduction (8.2.7.4/8.2.7.5).

Checks, without modifying anything:
  - PushT LeRobot v3 parquet SHA-256
  - meta/info.json: codebase_version v3.0, 206 episodes, feature shapes
  - s2s-admission wheel SHA-256 (if wheel path provided)
  - installed s2s-admission version + module path (no dev checkout)

Usage:
  python verify_inputs.py --dataset <dir-with-data/chunk-000/...> \
      [--wheel <path-to-whl>] [--expect-installed]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

PUSHT_PARQUET_SHA256 = ("8b4d978eeeb99254ddead01e79ee70d95a0416e27438ca"
                        "9438c89a1682598ae0")
WHEEL_SHA256 = ("eea52ac32d0814917ddf116c1e7baab809e095d4944eb7d1761b"
                "024e3eb3f4f3")
HF_COMMIT = "ace8c161a68bc025c21a5f29f85b86a9a2c5e64b"
DATASET_URL = ("https://huggingface.co/datasets/lerobot/pusht_keypoints"
               "/resolve/" + HF_COMMIT + "/")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    help="dataset root containing data/chunk-000/"
                         "file-000.parquet and meta/info.json")
    ap.add_argument("--wheel", default=None)
    ap.add_argument("--expect-installed", action="store_true",
                    help="also verify the installed s2s-admission "
                         "distribution is 0.2.0rc1 and resolves to site-"
                         "packages, not a source checkout")
    args = ap.parse_args()

    ok = True
    root = Path(args.dataset)
    parq = root / "data" / "chunk-000" / "file-000.parquet"
    h = sha256(parq)
    print(f"dataset parquet: {parq}")
    print(f"sha256: {h}")
    print(f"match pinned 8b4d978e…: {h == PUSHT_PARQUET_SHA256}")
    ok &= h == PUSHT_PARQUET_SHA256

    info = json.loads((root / "meta" / "info.json").read_text())
    feats = info["features"]
    checks = {
        "codebase_version == v3.0":
            info["codebase_version"] == "v3.0",
        "total_episodes == 206": info["total_episodes"] == 206,
        "state shape [2]": feats["observation.state"]["shape"] == [2],
        "env_state shape [16]":
            feats["observation.environment_state"]["shape"] == [16],
        "action shape [2]": feats["action"]["shape"] == [2],
    }
    for k, v in checks.items():
        print(f"  {k}: {v}")
        ok &= v

    if args.wheel:
        wh = Path(args.wheel)
        hw = sha256(wh)
        print(f"wheel: {wh}\nsha256: {hw}")
        print(f"match eea52ac3…: {hw == WHEEL_SHA256}")
        ok &= hw == WHEEL_SHA256

    if args.expect_installed:
        import importlib.metadata as im
        import s2s_admission.lerobot_v3 as lv
        ver = im.version("s2s-admission")
        print(f"installed s2s-admission: {ver}")
        print(f"module path: {lv.__file__}")
        good = (ver == "0.2.0rc1"
                and "site-packages" in lv.__file__)
        print(f"installed-version-and-location ok: {good}")
        ok &= good

    print(f"dataset source: {DATASET_URL}")
    print(f"VERIFY {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
