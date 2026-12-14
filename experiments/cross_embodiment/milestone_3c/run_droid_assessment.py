"""Milestone 3C real-data reproduction over the local DROID pilot population."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
M3B = ROOT / "milestone_3b"
for p in (str(ROOT), str(M3B), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import data_inventory as di
import robot_assessment as ra
import robot_evidence

OUT = HERE / "outputs"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    inventory = di.build_inventory()
    episodes = inventory["episodes"]
    results: List[Dict[str, Any]] = []
    warning_details: List[Dict[str, Any]] = []
    status_counts: Dict[str, int] = {}
    reports_dir = OUT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    for row in episodes:
        ep = int(row["episode_id"])
        ev = robot_evidence.load_episode_evidence(row["h5_path"], expected_rlds_steps=row.get("rlds_steps"), episode_id=ep)
        report = ra.assess_episode(ev, episode_id=ep, h5_path=row["h5_path"], sha256=row.get("sha256") or "",
                                   expected_rlds_steps=row.get("rlds_steps"), dataset_id="droid_raw_pilot",
                                   rlds_available=(row.get("rlds_status") == "OK"),
                                   rlds_correspondence_verified=bool(row.get("verified_pair")))
        status = ra.episode_report_status(report)
        status_counts[status] = status_counts.get(status, 0) + 1
        report_path = reports_dir / f"ep_{ep:03d}.json"
        report_path.write_text(report.to_json() + "\n")
        rec = {"episode_id": ep, "status": status, "acquisition": report.acquisition_availability,
               "n_checks": len(report.checks), "summary": report.compute_summary(),
               "report_path": str(report_path.relative_to(HERE.parent.parent))}
        results.append(rec)
        if status in {"WARNING", "FAIL"}:
            for c in report.checks:
                if c.status in {"WARNING", "FAIL"}:
                    warning_details.append({"episode_id": ep, "status": c.status, "check_id": c.check_id,
                                            "scope": c.scope, "segment_id": c.subject.get("segment_id"),
                                            "clock_domain": c.clock_domain, "explanation": c.explanation})
    summary = {
        "population": {
            "total_rlds_episodes": len(episodes),
            "valid_hdf5_containers": sum(1 for r in episodes if r["h5_status"] == "VALID_HDF5"),
            "hdf5_raw_unavailable": sum(1 for r in episodes if r["h5_status"] != "VALID_HDF5"),
            "verified_rlds_hdf5_pairs": sum(1 for r in episodes if r["verified_pair"]),
            "unresolved_correspondence": sum(1 for r in episodes if not r["verified_pair"]),
            "valid_hdf5_without_verified_rlds": sum(1 for r in episodes if r["h5_status"] == "VALID_HDF5" and not r["verified_pair"]),
        },
        "episode_status_counts": status_counts,
        "warning_or_fail_findings": warning_details,
        "results": results,
    }
    with open(OUT / "robot_assessment_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
        f.write("\n")
    print(json.dumps({"status_counts": status_counts, "warning_or_fail_findings": warning_details}, indent=2))


if __name__ == "__main__":
    main()
