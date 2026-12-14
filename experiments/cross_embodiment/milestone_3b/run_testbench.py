"""Milestone 3B testbench runner. Research-only; does not run in production tests."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import corruptions
import data_inventory as di
import evaluation as evl
import robot_probes as rp

OUT = HERE / "outputs"
V042 = di.V042_DIR
SEED = 20261119


def normalize_episode_id(value):
    try:
        return int(value)
    except Exception:
        return value


def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
        f.write("\n")


def write_csv(path: Path, rows: List[Dict[str, Any]], fields: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def control_stats(ev: Dict[str, Any]) -> Dict[str, Any]:
    ds = ev.get("datasets", {})
    jp = ds.get("observation/robot_state/joint_positions")
    cp = ds.get("observation/robot_state/cartesian_position")
    gp = ds.get("observation/robot_state/gripper_position")
    ag = ds.get("action/joint_position")
    if ag is None:
        ag = ds.get("action/joint_velocity")
    if ag is None:
        ag = ds.get("action/cartesian_position")
    def max_delta(a):
        if a is None or len(a) < 2:
            return None
        d = np.diff(np.asarray(a, dtype=float), axis=0)
        return float(np.max(np.linalg.norm(d, axis=1))) if d.ndim == 2 else float(np.max(np.abs(d)))
    return {
        "max_joint_l2_delta": max_delta(jp),
        "max_cartesian_l2_delta": max_delta(cp),
        "gripper_range": [float(np.min(gp)), float(np.max(gp))] if gp is not None and len(gp) else None,
        "obs_joint_constant": bool(jp is not None and len(jp) >= 2 and np.all(np.diff(jp, axis=0) == 0)),
        "command_changes": bool(ag is not None and len(ag) >= 2 and np.any(np.diff(ag, axis=0) != 0)),
    }


def probe_episode(ep: int, h5_path: str, expected_rlds_steps: int) -> Dict[str, Any]:
    ev = rp.load_h5_episode(h5_path)
    ev["episode_id"] = ep
    ev["expected_rlds_steps"] = expected_rlds_steps
    ev["control_stats"] = control_stats(ev)
    findings = rp.run_h5_probes(ev)
    return {"episode_id": ep, "h5_path": h5_path, "evidence": {k: v for k, v in ev.items() if k not in {"datasets", "timestamp_domains", "camera_timestamp_domains"}}, "findings": findings}


def flatten_findings(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for r in results:
        for f in r["findings"]:
            rows.append({"episode_id": r["episode_id"], **{k: f.get(k) for k in ["check_id", "status", "scope", "clock_domain", "units", "threshold_source"]}, "evidence": json.dumps(f.get("evidence", {}), default=str), "limitations": "; ".join(f.get("limitations", []))})
    return rows


def build_controls(inventory: Dict[str, Any], probe_results: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    controls = []
    seg_rows = read_csv(V042 / "segment_quality_findings.csv")
    anomaly_eps = {int(r["episode_id"]) for r in seg_rows}
    for ep, res in probe_results.items():
        stats = (res.get("evidence") or {}).get("control_stats") or {}
        by_id = evl.probe_map(res["findings"])
        jd = stats.get("max_joint_l2_delta")
        cd = stats.get("max_cartesian_l2_delta")
        gr = stats.get("gripper_range")
        obs_const = bool(stats.get("obs_joint_constant"))
        cmd_changes = bool(stats.get("command_changes"))
        gripper_span = (gr[1] - gr[0]) if isinstance(gr, list) and len(gr) == 2 else None
        near_stationary = jd is not None and jd < 0.001
        limited_arm = jd is not None and cd is not None and jd < 0.08 and cd < 0.06
        small_arm = jd is not None and cd is not None and jd < 0.02 and cd < 0.01
        label = None; reason = ""
        if ep in anomaly_eps:
            label = "KNOWN_TIMESTAMP_ANOMALY"
            reason = "v0.4.2 segment_quality_findings reproduced WARNING timestamp finding; payload evidence continued changing"
        elif near_stationary and cmd_changes:
            label = "CANDIDATE_PLAUSIBLE_COMMAND_CHANGE_STATIONARY"
            reason = "algorithmically selected candidate: observed joint delta very small while command fields change; not independent ground truth"
        elif obs_const:
            label = "INCONCLUSIVE"
            reason = "joint state constant with no detected command change; stationary behavior is legitimate and freeze is not established"
        elif limited_arm and gripper_span is not None and gripper_span > 0.5:
            label = "CANDIDATE_PLAUSIBLE_GRIPPER_LIMITED_ARM"
            reason = "algorithmically selected candidate: gripper range moves while arm joint/Cartesian deltas are limited; not independent ground truth"
        elif small_arm:
            label = "CANDIDATE_PLAUSIBLE_STATIONARY_OR_LOW_MOTION"
            reason = "algorithmically selected candidate: small joint/Cartesian deltas; thresholds are descriptive, not robot limits"
        if label:
            controls.append({"episode_id": ep, "label": label, "reason": reason, "control_stats": stats, "status_map": by_id})
    raw = [r for r in inventory["episodes"] if not r["verified_pair"]]
    for r in raw[:5]:
        controls.append({"episode_id": r["episode_id"], "label": "RAW_UNAVAILABLE_ACQUISITION", "reason": "HDF5 container invalid/XML acquisition error; not a quality rejection", "h5_status": r["h5_status"]})
    return controls


def select_corruption_episodes(valid_ids: List[int], anomaly_ids: set, limit: int = 0) -> List[int]:
    eligible = [ep for ep in valid_ids if ep not in anomaly_ids]
    if limit and limit < len(eligible):
        # Deterministic evenly spaced subset over the eligible population.
        step = len(eligible) / float(limit)
        return [eligible[int(i * step)] for i in range(limit)]
    return eligible


def run_corruptions(sample: List[Dict[str, Any]], clean_cache: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for item in sample:
        ep = item["episode_id"]; ev = item["evidence_obj"]
        clean_findings = clean_cache[ep]["findings"]
        for fault in corruptions.FAULT_TYPES:
            for sev in corruptions.SEVERITIES:
                cev, meta = corruptions.corrupt(ev, fault, sev, seed=SEED + ep * 1000 + corruptions.FAULT_TYPES.index(fault) * 10 + corruptions.SEVERITIES.index(sev))
                base = {"episode_id": ep, "fault": fault, "severity": sev, "seed": meta.get("seed"), "expected_check": corruptions.expected_probe_for_fault(fault)}
                if meta.get("skipped"):
                    rows.append({**base, "scorable": False, "corrupted_outcome": "UNSCORABLE", "clean_outcome": "UNSCORABLE", "skipped": meta["skipped"]})
                    continue
                findings = rp.run_h5_probes(cev)
                det = evl.evaluate_fault_run(clean_findings, findings, corruptions.expected_probe_for_fault(fault))
                rows.append({**base, "scorable": det.get("scorable", False), "corrupted_outcome": det.get("corrupted_outcome", "UNSCORABLE"), "clean_outcome": det.get("clean_outcome", "UNSCORABLE"),
                             "triggering_domains": ";".join(det.get("triggering_domains", [])), "clean_triggering_domains": ";".join(det.get("clean_triggering_domains", [])),
                             "corrupted_details": json.dumps(det.get("corrupted_details", []), default=str), "clean_details": json.dumps(det.get("clean_details", []), default=str),
                             "modified_fields": ";".join(meta.get("modified_fields", [])), "indices": json.dumps(meta.get("indices", []))})
    return rows


def aggregate_corruption(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {}
    for r in rows:
        key = (r["fault"], r["severity"])
        out.setdefault(key, []).append(r)
    summary = {}
    for (fault, sev), rs in sorted(out.items()):
        scorable_rows = [r for r in rs if r.get("scorable")]
        unscorable = len(rs) - len(scorable_rows)
        if not scorable_rows:
            summary[f"{fault}|{sev}"] = {"episodes": len(rs), "scorable": 0, "unscorable": unscorable, "result": "UNSCORABLE", "reason": "no supported detector or expected check NOT_ASSESSED"}
            continue
        tp = sum(1 for r in scorable_rows if r["corrupted_outcome"] == "TP")
        fn = sum(1 for r in scorable_rows if r["corrupted_outcome"] == "FN")
        fp = sum(1 for r in scorable_rows if r["clean_outcome"] == "FP")
        tn = sum(1 for r in scorable_rows if r["clean_outcome"] == "TN")
        c = evl.confusion(tp, fp, tn, fn)
        summary[f"{fault}|{sev}"] = {**c, "episodes": len(rs), "scorable": len(scorable_rows), "unscorable": unscorable,
            "precision": c["precision"], "recall": c["recall"], "specificity": c["specificity"],
            "precision_wilson": c["precision_wilson"], "recall_wilson": c["recall_wilson"], "specificity_wilson": c["specificity_wilson"],
            "corrupted_outcomes": dict(Counter(r["corrupted_outcome"] for r in scorable_rows)),
            "clean_outcomes": dict(Counter(r["clean_outcome"] for r in scorable_rows))}
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corruption-episodes", type=int, default=0, help="0 = all eligible verified non-anomalous episodes")
    ap.add_argument("--skip-corruptions", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    inventory = di.build_inventory()
    di.write_inventory_outputs(inventory)
    valid = [r for r in inventory["episodes"] if r["verified_pair"]]
    anomaly_ids = {int(r["episode_id"]) for r in read_csv(V042 / "segment_quality_findings.csv")}

    probe_results = {}
    for r in valid:
        probe_results[r["episode_id"]] = probe_episode(r["episode_id"], r["h5_path"], r["rlds_steps"])
    write_json(OUT / "h5_probe_results.json", probe_results)
    write_csv(OUT / "h5_probe_findings.csv", flatten_findings(list(probe_results.values())), ["episode_id", "check_id", "status", "scope", "clock_domain", "units", "threshold_source", "evidence", "limitations"])

    quality = []
    acquisition = []
    descriptive = []
    inconclusive = []
    for r in read_csv(V042 / "segment_quality_findings.csv"):
        quality.append({"level": "segment", "kind": "v042_segment_finding", **r})
    for ep, res in probe_results.items():
        for f in res["findings"]:
            if f["status"] in {"WARNING", "FAIL"}:
                quality.append({"level": f.get("scope") or "episode", "scope": f.get("scope"), "kind": "fresh_h5_probe", "episode_id": ep, "check_id": f["check_id"], "status": f["status"], "evidence": f.get("evidence"), "clock_domain": f.get("clock_domain")})
            elif f["status"] == "INCONCLUSIVE":
                inconclusive.append({"level": "episode", "kind": "fresh_h5_probe", "episode_id": ep, "check_id": f["check_id"], "status": f["status"], "evidence": f.get("evidence")})
    for r in inventory["episodes"]:
        if not r["verified_pair"]:
            acquisition.append({"kind": "raw_unavailable", "episode_id": r["episode_id"], "h5_status": r["h5_status"], "note": "acquisition unavailable; not quality rejection"})
        elif r["h5_minus_rlds_steps"] not in (None, 0, 1):
            descriptive.append({"kind": "sequence_delta", "episode_id": r["episode_id"], "h5_minus_rlds_steps": r["h5_minus_rlds_steps"]})
    natural = {"quality_anomalies": quality, "acquisition_unavailable": acquisition, "descriptive_observations": descriptive, "inconclusive_findings": inconclusive}
    write_json(OUT / "natural_anomalies.json", natural)

    controls = build_controls(inventory, probe_results)
    write_json(OUT / "adjudicated_controls.json", controls)

    corruption_rows = []
    selected_ids = []
    if not args.skip_corruptions:
        valid_ids = [r["episode_id"] for r in valid]
        selected_ids = select_corruption_episodes(valid_ids, anomaly_ids, args.corruption_episodes)
        sample = []
        for ep in selected_ids:
            inv = next(r for r in valid if r["episode_id"] == ep)
            ev = rp.load_h5_episode(inv["h5_path"]); ev["episode_id"] = ep; ev["expected_rlds_steps"] = inv["rlds_steps"]
            sample.append({"episode_id": ep, "evidence_obj": ev})
        clean_cache = {ep: {"findings": rp.run_h5_probes(next(s["evidence_obj"] for s in sample if s["episode_id"] == ep))} for ep in selected_ids}
        corruption_rows = run_corruptions(sample, clean_cache)
        write_csv(OUT / "corruption_results.csv", corruption_rows, ["episode_id", "fault", "severity", "seed", "expected_check", "scorable", "corrupted_outcome", "clean_outcome", "triggering_domains", "clean_triggering_domains", "corrupted_details", "clean_details", "modified_fields", "indices"])
        write_json(OUT / "corruption_summary.json", aggregate_corruption(corruption_rows))

    summary = {
        "population": {k: v for k, v in inventory.items() if k != "episodes"},
        "probe_findings_counts": dict(Counter(f["status"] for r in probe_results.values() for f in r["findings"])),
        "evidence_counts": {"quality_anomaly_records": len(quality), "quality_anomaly_episodes": len({normalize_episode_id(x.get("episode_id")) for x in quality if x.get("episode_id") is not None}), "acquisition_unavailable_records": len(acquisition), "descriptive_observation_records": len(descriptive), "inconclusive_finding_records": len(inconclusive)},
        "control_count": len(controls),
        "control_label_counts": dict(Counter(c["label"] for c in controls)),
        "corruption_rows": len(corruption_rows),
        "selected_episode_ids": selected_ids,
        "selection_algorithm": "all_verified_non_anomalous" if not args.corruption_episodes else "evenly_spaced_deterministic",
        "seed": SEED,
        "episodes_per_fault_severity": len(selected_ids),
        "generalization_limit": "controlled injections on DROID pilot population; not natural-defect sensitivity/specificity"
    }
    write_json(OUT / "testbench_summary.json", summary)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
