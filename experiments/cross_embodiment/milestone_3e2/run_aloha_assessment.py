"""Milestone 3E.2 ALOHA reproduction through the generic robot assessment interface."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
CE = HERE.parent
M3D = CE / "milestone_3d"
M3E1 = CE / "milestone_3e1"
for p in (str(CE), str(M3D), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import aloha_adapter  # noqa: E402
import assessment  # noqa: E402

OUT = HERE / "outputs"
DOWNLOADS = M3E1 / "downloads"
DATA_PARQUET = "data/chunk-000/file-000.parquet"
EPISODES_PARQUET = "meta/episodes/chunk-000/file-000.parquet"
INFO_JSON = "meta/info.json"
PARQUET_URI = ("https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet/resolve/"
               f"{aloha_adapter.HF_REVISION}/{DATA_PARQUET}")


def _episode_metadata() -> Dict[int, Dict[str, Any]]:
    import pandas as pd
    ep = pd.read_parquet(DOWNLOADS / EPISODES_PARQUET)
    out = {}
    for _, row in ep.iterrows():
        eid = int(row["episode_index"])
        out[eid] = {
            "dataset_from_index": int(row["dataset_from_index"]),
            "dataset_to_index": int(row["dataset_to_index"]),
            "episode_length_frames": int(row["length"]),
            "video_timestamp_ranges": {
                c: {"from": float(row[f"videos/{c}/from_timestamp"]),
                    "to": float(row[f"videos/{c}/to_timestamp"])}
                for c in aloha_adapter.CAMERA_STREAMS},
        }
    return out


def _population_checks(ep_meta: Dict[int, Dict[str, Any]], n_episodes: int,
                       rows_per_episode: Dict[int, int]) -> Dict[str, Any]:
    lengths = {m["episode_length_frames"] for m in ep_meta.values()}
    return {
        "total_episodes_metadata": len(ep_meta),
        "episodes_processed": n_episodes,
        "episode_length_frames_declared": sorted(lengths),
        "rows_per_episode_min": min(rows_per_episode.values()) if rows_per_episode else None,
        "rows_per_episode_max": max(rows_per_episode.values()) if rows_per_episode else None,
        "total_data_rows": sum(rows_per_episode.values()),
        "state_dim": aloha_adapter.STATE_DIM,
        "action_dim": aloha_adapter.STATE_DIM,
        "effort_dim": aloha_adapter.STATE_DIM,
        "camera_streams_declared": list(aloha_adapter.CAMERA_STREAMS),
        "camera_modality_availability": "RAW_UNAVAILABLE",
        "camera_timestamp_findings": "NOT_ASSESSED_NO_EPISODE_MAPPED_TIMESTAMPS",
        "camera_robot_sync": "NOT_ASSESSED_NONE_VERIFIED",
        "field_units": "UNKNOWN",
        "unresolved_semantics": ["observation.state units/measurement status",
                                 "observation.effort physical meaning",
                                 "action controller semantics"],
        "status_qualification": ("PASS means supported checks that actually ran passed; "
                                 "camera timestamp diagnostics, camera-to-robot synchronization, "
                                 "and physical units/action-effort semantics remain NOT_ASSESSED/UNKNOWN. "
                                 "This is not ALOHA data-quality certification."),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reports_dir = OUT / "reports"; reports_dir.mkdir(parents=True, exist_ok=True)
    hashes = aloha_adapter.verify_input_hashes(
        DOWNLOADS, [DATA_PARQUET, EPISODES_PARQUET, INFO_JSON])
    data_sha = hashes[DATA_PARQUET]
    ep_meta = _episode_metadata()
    import pandas as pd
    df = pd.read_parquet(DOWNLOADS / DATA_PARQUET, columns=["episode_index"])
    episode_ids = sorted(int(e) for e in df["episode_index"].unique())
    rows_per_episode = {int(e): int((df["episode_index"] == e).sum()) for e in episode_ids}

    results = []; warning_details = []; status_counts: Dict[str, int] = {}
    modality_counts: Dict[str, int] = {}
    for eid in episode_ids:
        meta = ep_meta.get(eid, {})
        ev = aloha_adapter.load_aloha_episode(
            DOWNLOADS / DATA_PARQUET, episode_id=eid, episode_meta=meta,
            parquet_sha256=data_sha, parquet_uri=PARQUET_URI)
        report = assessment.assess_evidence(ev, dataset_id=aloha_adapter.DATASET_ID,
                                            modality_names=tuple(sorted(ev["modality_availability"])),
                                            report_id=f"aloha_ep{eid:03d}")
        report = aloha_adapter.with_camera_timestamp_finding(report)
        status = assessment.episode_report_status(report)
        status_counts[status] = status_counts.get(status, 0) + 1
        for k, v in (report.modality_availability or {}).items():
            modality_counts[k] = modality_counts.get(k, 0) + 1
        report_path = reports_dir / f"ep_{eid:03d}.json"
        report_path.write_text(report.to_json() + "\n")
        results.append({"episode_id": eid, "status": status,
                        "acquisition": report.acquisition_availability,
                        "n_steps": int(ev.get("n_steps") or 0),
                        "n_checks": len(report.checks),
                        "summary": report.compute_summary(),
                        "report_path": str(report_path.relative_to(HERE.parent.parent))})
        for c in report.checks:
            if c.status in {"WARNING", "FAIL"}:
                warning_details.append({"episode_id": eid, "status": c.status,
                                        "check_id": c.check_id, "scope": c.scope,
                                        "segment_id": c.subject.get("segment_id"),
                                        "clock_domain": c.clock_domain,
                                        "explanation": c.explanation})
    summary = {
        "dataset": {"repository": "lerobot/aloha_mobile_cabinet",
                    "revision": aloha_adapter.HF_REVISION,
                    "adapter": "aloha_lerobot_parquet",
                    "adapter_version": aloha_adapter.ALOHA_ADAPTER_VERSION},
        "population": _population_checks(ep_meta, len(episode_ids), rows_per_episode),
        "episode_status_counts": status_counts,
        "modality_availability_episode_counts": modality_counts,
        "warning_or_fail_findings": warning_details,
        "input_sha256": hashes,
        "results": results,
    }
    with open(OUT / "aloha_assessment_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str); f.write("\n")
    print(json.dumps({"status_counts": status_counts,
                      "population": {k: v for k, v in summary["population"].items()
                                     if k != "camera_streams_declared"},
                      "n_warning_findings": len(warning_details),
                      "modality_counts": modality_counts}, indent=2))


if __name__ == "__main__":
    main()
