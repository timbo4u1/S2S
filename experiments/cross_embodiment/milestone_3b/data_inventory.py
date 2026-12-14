"""Milestone 3B data inventory: reconcile RLDS/HDF5 population from local sources."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import h5py

REPO = Path(__file__).resolve().parents[3]
M3A = REPO / "experiments" / "cross_embodiment"
M3B = Path(__file__).resolve().parent
OUT = M3B / "outputs"

RLDS_ROOT = Path("/Users/timbo/droid_data/droid_100/1.0.0")
H5_ROOT = Path("/Users/timbo/droid_raw_pilot")
POP_RAW = Path("/tmp/s2s_droid_robot_profile_v04_independent_audit/population_raw.csv")
V042_DIR = Path("/tmp/s2s_droid_robot_profile_v042")


def sha256_file(path: Path, limit: Optional[int] = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        remaining = limit
        while True:
            n = 1 << 20 if remaining is None else min(1 << 20, remaining)
            if n <= 0:
                break
            chunk = f.read(n)
            if not chunk:
                break
            h.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return h.hexdigest()


def rlds_episode_count(dataset_info_path: Path = RLDS_ROOT / "dataset_info.json") -> int:
    info = json.loads(dataset_info_path.read_text())
    return sum(int(x) for x in info["splits"][0]["shardLengths"])


def h5_path_for_episode(episode_id: int) -> Path:
    if episode_id == 0:
        return H5_ROOT / "trajectory.h5"
    return H5_ROOT / f"episode_{episode_id:03d}" / "trajectory.h5"


def h5_signature(path: Path, nbytes: int = 16) -> str:
    try:
        with open(path, "rb") as f:
            return f.read(nbytes).hex()
    except Exception:
        return ""


def valid_h5(path: Path) -> bool:
    try:
        with h5py.File(path, "r") as f:
            return "observation" in f and "action" in f
    except Exception:
        return False


def scan_h5_population() -> List[Dict[str, Any]]:
    rows = []
    for ep in range(100):
        p = h5_path_for_episode(ep)
        exists = p.exists()
        sig = h5_signature(p) if exists else ""
        ok = bool(exists and sig.startswith("89484446")) and valid_h5(p)
        rows.append({
            "episode_id": ep,
            "h5_path": str(p),
            "exists": exists,
            "signature": sig,
            "h5_status": "VALID_HDF5" if ok else ("MISSING" if not exists else "INVALID_CONTAINER"),
        })
    return rows


def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_v042_episode_table() -> Dict[int, Dict[str, str]]:
    return {int(r["episode_id"]): r for r in read_csv(V042_DIR / "episode_quality_distribution.csv")}


def load_population_raw() -> Dict[int, Dict[str, str]]:
    return {int(r["episode_id"]): r for r in read_csv(POP_RAW)}


def build_inventory() -> Dict[str, Any]:
    h5_rows = scan_h5_population()
    v042 = load_v042_episode_table()
    pop = load_population_raw()
    trailing = read_csv(V042_DIR / "trailing_sample_reconciliation.csv")
    trailing_by_ep = {}
    for r in trailing:
        trailing_by_ep.setdefault(int(r["episode_id"]), []).append(r)

    episodes = []
    totals = {"rlds_steps": 0, "h5_steps": 0, "delta": 0}
    for row in h5_rows:
        ep = row["episode_id"]
        v = v042.get(ep, {})
        p = pop.get(ep, {})
        valid_pair = row["h5_status"] == "VALID_HDF5" and v.get("rlds_status") == "OK"
        rlds_steps = int(v.get("rlds_steps") or 0) if valid_pair else None
        h5_steps = int(v.get("h5_steps") or 0) if row["h5_status"] == "VALID_HDF5" else None
        delta = (h5_steps - rlds_steps) if (rlds_steps is not None and h5_steps is not None) else None
        if valid_pair:
            totals["rlds_steps"] += rlds_steps
            totals["h5_steps"] += h5_steps
            totals["delta"] += delta
        episodes.append({
            **row,
            "sha256": p.get("h5_sha256") or (sha256_file(Path(row["h5_path"])) if row["exists"] else ""),
            "acq_rlds_file_path": p.get("acq_rlds_file_path", ""),
            "rlds_status": v.get("rlds_status", ""),
            "episode_status_v042": v.get("episode_status", ""),
            "verified_pair": valid_pair,
            "rlds_steps": rlds_steps,
            "h5_steps": h5_steps,
            "h5_minus_rlds_steps": delta,
            "trailing_rows": trailing_by_ep.get(ep, []),
        })

    status_counts = {}
    for r in episodes:
        status_counts[r["episode_status_v042"] or "UNMAPPED"] = status_counts.get(r["episode_status_v042"] or "UNMAPPED", 0) + 1
    delta_counts = {}
    for r in episodes:
        if r["h5_minus_rlds_steps"] is not None:
            delta_counts[r["h5_minus_rlds_steps"]] = delta_counts.get(r["h5_minus_rlds_steps"], 0) + 1

    return {
        "rlds_episode_count": rlds_episode_count(),
        "h5_files": len(episodes),
        "valid_h5": sum(1 for r in episodes if r["h5_status"] == "VALID_HDF5"),
        "raw_unavailable": sum(1 for r in episodes if r["h5_status"] != "VALID_HDF5"),
        "verified_pairs": sum(1 for r in episodes if r["verified_pair"]),
        "unresolved_correspondence": sum(1 for r in episodes if not r["verified_pair"]),
        "totals_valid_pairs": totals,
        "delta_counts": {str(k): v for k, v in sorted(delta_counts.items())},
        "v042_status_counts": status_counts,
        "episodes": episodes,
    }


def write_inventory_outputs(inventory: Dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "population_inventory.json", "w") as f:
        json.dump({k: v for k, v in inventory.items() if k != "episodes"}, f, indent=2)
        f.write("\n")
    fields = ["episode_id", "h5_path", "h5_status", "sha256", "verified_pair", "rlds_steps", "h5_steps", "h5_minus_rlds_steps", "episode_status_v042", "acq_rlds_file_path"]
    with open(OUT / "episode_inventory.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in inventory["episodes"]:
            w.writerow({k: r.get(k) for k in fields})


if __name__ == "__main__":
    inv = build_inventory()
    write_inventory_outputs(inv)
    print(json.dumps({k: v for k, v in inv.items() if k != "episodes"}, indent=2))
