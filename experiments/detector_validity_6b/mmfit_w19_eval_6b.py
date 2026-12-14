"""MM-Fit w19 ONE-TIME detector evaluation (Milestone 6B, prereg A5).

Runs the frozen PhysicsEngineV14 (detector_revision 6b.1) exactly ONCE
over the bounded w19 IMU subset and writes aggregate results. This
script MUST NOT be used for tuning: thresholds and detector code are
frozen before execution, and the output is reported as a
single-subject external test, not population generalization.

Gate compliance (preregistration Amendment A5):
- Units: author-documented m/s^2 (accel) and rad/s (gyro) per
  KDMStromback/mm-fit plotting.py — recorded in
  docs/research/MMFIT_W19_UNIT_VERIFICATION_6A1.md. No magnitude
  inference is used anywhere in this script.
- Axis mapping: .npy columns are X,Y,Z as recorded by the acquisition
  format; every PhysicsEngine law is invariant under axis
  permutation (magnitude- and symmetric-statistic based — verified
  in s2s_physics_v1_3/v1_4 source), so axis-label identity cannot
  change any law outcome.
- Timestamps: column 1 is Unix epoch MILLISECONDS (verified against
  nominal rates and 2020 acquisition date); converted to ns here.
- No EMG/raw PPG/magnetometer/depth modalities are certified —
  outside the PhysicsEngine input contract.

Usage (run exactly once, after detector freeze):
    HF_HUB_OFFLINE=1 python3 experiments/detector_validity_6b/\\
        mmfit_w19_eval_6b.py --out experiments/detector_validity_6b/\\
        mmfit_w19_eval_6b.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from s2s_standard_v1_3.s2s_physics_v1_4 import (  # noqa: E402
    PhysicsEngineV14, DETECTOR_REVISION, DETECTOR_VERSION,
    SCORING_VERSION,
)

DEFAULT_ROOT = Path.home() / "S2S_data" / "mmfit_3f2" / "mm-fit" / "w19"
DEVICES = ["sw_l", "sw_r", "sp_r", "eb_l"]
WIN = 256
NOMINAL_HZ = {"sw": 100.0, "sp": 210.0, "eb": 90.0}
# Nearest calibrated segment per device placement (documented
# assumption; resonance_frequency is not a core evidence law).
SEGMENT = {"sw_l": "hand", "sw_r": "hand", "eb_l": "hand",
           "sp_r": "walking"}


def _rate_key(dev: str) -> str:
    return "sw" if dev.startswith("sw") else ("sp" if dev.startswith("sp") else "eb")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_pair(root: Path, dev: str):
    acc = np.load(root / f"w19_{dev}_acc.npy")
    gyr = np.load(root / f"w19_{dev}_gyr.npy")
    assert acc.shape == gyr.shape and acc.shape[1] == 5
    ts_ms = acc[:, 1]
    assert np.allclose(ts_ms, gyr[:, 1]), "accel/gyro timestamps differ"
    return acc, gyr, ts_ms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-windows-per-device", type=int, default=0,
                    help="0 = all non-overlapping windows (one-time "
                         "full evaluation)")
    args = ap.parse_args()

    engine_src = (REPO / "s2s_standard_v1_3" / "s2s_physics_v1_4.py")
    report: Dict[str, Any] = {
        "evaluation": "MM-Fit w19 one-time detector evaluation",
        "milestone": "6B",
        "detector_revision": DETECTOR_REVISION,
        "detector_version": DETECTOR_VERSION,
        "scoring_version": SCORING_VERSION,
        "detector_source_sha256": _sha256(engine_src),
        "data_root": str(args.root),
        "unit_basis": ("author-documented m/s^2, rad/s per "
                       "KDMStromback/mm-fit plotting.py; see "
                       "MMFIT_W19_UNIT_VERIFICATION_6A1.md"),
        "axis_mapping_basis": ("X,Y,Z columns as recorded; engine "
                               "laws are axis-permutation invariant"),
        "timestamp_basis": "column 1 = Unix epoch ms -> ns",
        "devices": {},
    }

    for dev in DEVICES:
        acc, gyr, ts_ms = _load_pair(args.root, dev)
        n_win = len(acc) // WIN
        if args.max_windows_per_device:
            n_win = min(n_win, args.max_windows_per_device)
        tiers: Dict[str, int] = {}
        law_fails: Dict[str, int] = {}
        law_na: Dict[str, int] = {}
        statuses: List[str] = []
        per_window = []
        declared_hz = NOMINAL_HZ[_rate_key(dev)]
        for w in range(n_win):
            s, e = w * WIN, (w + 1) * WIN
            imu_raw = {
                "timestamps_ns": [int(round(t * 1e6))
                                  for t in ts_ms[s:e]],
                "accel": acc[s:e, 2:5].tolist(),
                "gyro": gyr[s:e, 2:5].tolist(),
                "declared_hz": declared_hz,
            }
            # Fresh engine per window (matches per-window contract;
            # inter_window_continuity is session-scoped and will be
            # NOT_ASSESSED — reported, not hidden).
            res = PhysicsEngineV14().certify(
                imu_raw=imu_raw, segment=SEGMENT[dev],
                device_id=f"mmfit_{dev}", session_id="w19")
            tier = res.get("tier", "UNVERIFIED")
            tiers[tier] = tiers.get(tier, 0) + 1
            statuses.append(res.get("assessment_status", ""))
            for law in res.get("laws_failed", []):
                law_fails[law] = law_fails.get(law, 0) + 1
            for law in res.get("laws_not_assessed", []):
                law_na[law] = law_na.get(law, 0) + 1
            if len(per_window) < 5:
                per_window.append({
                    "window": w, "tier": tier,
                    "score": res.get("physical_law_score"),
                    "failed": res.get("laws_failed"),
                    "not_assessed": res.get("laws_not_assessed"),
                })
        report["devices"][dev] = {
            "n_windows": n_win,
            "nominal_hz": declared_hz,
            "source_sha256": {
                "accel": _sha256(args.root / f"w19_{dev}_acc.npy"),
                "gyro": _sha256(args.root / f"w19_{dev}_gyr.npy"),
            },
            "tiers": tiers,
            "law_fail_counts": law_fails,
            "law_not_assessed_counts": law_na,
            "assessment_statuses": {s: statuses.count(s)
                                    for s in set(statuses)},
            "sample_windows": per_window,
        }
        print(f"{dev}: n={n_win} tiers={tiers}", flush=True)

    report["note"] = (
        "Single-subject (w19) external test. NOT population-level "
        "generalization. Results must not be used to retune "
        "thresholds (preregistration A5)."
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
