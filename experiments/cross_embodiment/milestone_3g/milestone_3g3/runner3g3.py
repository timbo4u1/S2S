"""Milestone 3G.3 runner — build G_obs, candidate registry and G_act
from the 3G.2 v2 passports. No engine runs; passports read-only.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g import passport
from experiments.cross_embodiment.milestone_3g.milestone_3g3 import \
    action_graph, obs_graph, spec3g3

M3G_DIR = Path(__file__).resolve().parents[1]
OUT_V2 = M3G_DIR / "outputs" / "v2"
OUT_V3 = M3G_DIR / "outputs" / "v3"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_passports(path: Path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl_gz(path: Path, records) -> None:
    tmp = path.with_name(path.name[:-3])  # strip ".gz"
    assert tmp.suffix == ".jsonl"
    with open(tmp, "w") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True,
                               separators=(",", ":")) + "\n")
    with open(tmp, "rb") as fi, gzip.open(str(tmp) + ".gz", "wb") as fo:
        import shutil
        shutil.copyfileobj(fi, fo, 1 << 20)
    tmp.unlink()


def run() -> dict:
    OUT_V3.mkdir(parents=True, exist_ok=True)
    v2_gz = OUT_V2 / "passports_v2.jsonl.gz"
    v2_manifest = json.loads(
        (OUT_V2 / "reproducibility_manifest_v2.json").read_text())

    passports = _load_passports(v2_gz)

    # --- G_obs ---
    g_obs = obs_graph.build_g_obs(passports)
    obs_summary = obs_graph.graph_summary(g_obs)

    # Serialize nodes/edges as JSONL streams (graphs are large).
    _write_jsonl_gz(OUT_V3 / "observed_sequence_nodes_v1.jsonl.gz",
                    g_obs["nodes"])
    _write_jsonl_gz(OUT_V3 / "observed_sequence_edges_v1.jsonl.gz",
                    g_obs["edges"])
    (OUT_V3 / "observed_sequence_graph_v1.json").write_text(json.dumps(
        {k: v for k, v in g_obs.items()
         if k not in ("nodes", "edges")}, indent=1))

    # --- candidate registry ---
    candidates = action_graph.build_candidates(
        g_obs, spec3g3.PAMAP2_CONDITION_EVIDENCE)
    _write_jsonl_gz(
        OUT_V3 / "action_transition_candidates_v1.jsonl.gz",
        candidates)

    # --- G_act ---
    g_act = action_graph.build_g_act(candidates)
    (OUT_V3 / "action_transition_graph_v1.json").write_text(
        json.dumps(g_act, indent=1))

    # --- reports ---
    from collections import Counter
    cand_verdicts = Counter(c["verdict"] for c in candidates)
    cand_reasons = Counter(
        r for c in candidates for r in c["reason_codes"])
    gap_report = {
        "n_gap_nodes": g_obs["n_gap_nodes"],
        "gap_class_counts": obs_summary["gap_class_counts"],
        "adjacency_class_counts":
            obs_summary["adjacency_class_counts"],
        "max_observed_gap_note": (
            "largest elapsed_timestamp_gap_s across edges is reported "
            "in edge records; 120.33 s / 47-window run observed in 3G.2"),
    }
    (OUT_V3 / "gap_discontinuity_report_v1.json").write_text(
        json.dumps(gap_report, indent=1))
    (OUT_V3 / "transition_status_report_v1.json").write_text(json.dumps({
        "candidate_verdict_counts": dict(cand_verdicts),
        "reason_code_counts": dict(cand_reasons.most_common()),
        "n_candidates": len(candidates),
        "g_act_n_edges": g_act["n_edges"],
        "condition_evidence_profile":
            spec3g3.PAMAP2_CONDITION_EVIDENCE,
    }, indent=1))

    manifest = {
        "milestone": "3G.3",
        "graph_spec_version": spec3g3.GRAPH_SPEC_VERSION,
        "engine": {"modification": "none; no engine re-run"},
        "inputs": {
            "v2_passports": "outputs/v2/passports_v2.jsonl.gz",
            "v2_passports_sha256": _sha256_file(v2_gz),
            "v2_manifest": "outputs/v2/reproducibility_manifest_v2.json",
            "v2_manifest_sha256": _sha256_file(
                OUT_V2 / "reproducibility_manifest_v2.json"),
            "v1_source_manifest": v2_manifest.get("inputs", {}),
        },
        "outputs": {
            "g_obs_nodes": "observed_sequence_nodes_v1.jsonl.gz",
            "g_obs_edges": "observed_sequence_edges_v1.jsonl.gz",
            "g_obs_meta": "observed_sequence_graph_v1.json",
            "candidates": "action_transition_candidates_v1.jsonl.gz",
            "g_act": "action_transition_graph_v1.json",
            "gap_report": "gap_discontinuity_report_v1.json",
            "transition_report": "transition_status_report_v1.json",
        },
        "totals": {
            "n_g_obs_nodes": g_obs["n_nodes"],
            "n_g_obs_edges": g_obs["n_edges"],
            "n_gap_nodes": g_obs["n_gap_nodes"],
            "n_candidates": len(candidates),
            "g_act_edges": g_act["n_edges"],
        },
        "scope": ("observed chronology + candidate assessment only; "
                  "zero supported action transitions expected and "
                  "required for PAMAP2"),
    }
    for k, fn in list(manifest["outputs"].items()):
        manifest["outputs"][k + "_sha256"] = _sha256_file(OUT_V3 / fn)
    (OUT_V3 / "reproducibility_manifest_v3.json").write_text(
        json.dumps(manifest, indent=1))

    print(f"[3g.3] G_obs: {g_obs['n_nodes']} nodes, "
          f"{g_obs['n_edges']} edges, {g_obs['n_gap_nodes']} gap nodes")
    print(f"[3g.3] candidates: {len(candidates)} "
          f"{dict(cand_verdicts)}; G_act edges: {g_act['n_edges']}")
    return {"g_obs": obs_summary, "candidates": dict(cand_verdicts),
            "g_act_edges": g_act["n_edges"]}


if __name__ == "__main__":
    run()
