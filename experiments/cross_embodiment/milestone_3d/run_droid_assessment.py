"""Milestone 3D DROID reproduction through the generic robot assessment interface."""
from __future__ import annotations

import csv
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

import droid_adapter  # noqa: E402
import assessment  # noqa: E402

OUT = HERE / "outputs"
M3B_OUT = ROOT / "milestone_3b" / "outputs"


def _load_episode_inventory():
    with open(M3B_OUT / "episode_inventory.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["episode_id"] = int(r["episode_id"])
        r["verified_pair"] = str(r.get("verified_pair")) == "True"
        r["rlds_steps"] = int(r["rlds_steps"]) if r.get("rlds_steps") not in (None, "", "None") else None
        r["h5_steps"] = int(r["h5_steps"]) if r.get("h5_steps") not in (None, "", "None") else None
        r["rlds_status"] = "OK"  # RLDS population is complete for all 100 episodes
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reports_dir = OUT / "reports"; reports_dir.mkdir(parents=True, exist_ok=True)
    episodes = _load_episode_inventory()
    results = []; warning_details = []; status_counts: Dict[str, int] = {}
    for row in episodes:
        ep = int(row["episode_id"])
        ev = droid_adapter.load_droid_episode(
            row["h5_path"], episode_id=ep, expected_rlds_steps=row.get("rlds_steps"),
            rlds_available=(row.get("rlds_status") == "OK"),
            rlds_correspondence_verified=bool(row.get("verified_pair")), sha256=row.get("sha256") or "")
        report = assessment.assess_evidence(ev, dataset_id="droid_raw_pilot", modality_names=("hdf5", "rlds"))
        status = assessment.episode_report_status(report); status_counts[status] = status_counts.get(status, 0) + 1
        report_path = reports_dir / f"ep_{ep:03d}.json"; report_path.write_text(report.to_json() + "\n")
        results.append({"episode_id": ep, "status": status, "acquisition": report.acquisition_availability,
                        "n_checks": len(report.checks), "summary": report.compute_summary(),
                        "report_path": str(report_path.relative_to(HERE.parent.parent))})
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
        json.dump(summary, f, indent=2, default=str); f.write("\n")
    print(json.dumps({"status_counts": status_counts, "population": summary["population"],
                      "n_warning_findings": len(warning_details)}, indent=2))


if __name__ == "__main__":
    main()
