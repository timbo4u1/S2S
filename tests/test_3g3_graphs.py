"""Milestone 3G.3 tests — G_obs, candidate registry, G_act."""

import gzip
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g import spec as g2spec
from experiments.cross_embodiment.milestone_3g.milestone_3g3 import \
    action_graph, obs_graph, spec3g3

M3G = REPO / "experiments" / "cross_embodiment" / "milestone_3g"
V3 = M3G / "outputs" / "v3"
V2_GZ = M3G / "outputs" / "v2" / "passports_v2.jsonl.gz"


def _load_jsonl_gz(path, limit=None):
    out = []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
                if limit and len(out) >= limit:
                    break
    return out


@pytest.fixture(scope="module")
def v2_passports():
    return _load_jsonl_gz(V2_GZ)


@pytest.fixture(scope="module")
def g_obs(v2_passports):
    return obs_graph.build_g_obs(v2_passports)


@pytest.fixture(scope="module")
def candidates(g_obs):
    return action_graph.build_candidates(
        g_obs, spec3g3.PAMAP2_CONDITION_EVIDENCE)


@pytest.fixture(scope="module")
def g_act(candidates):
    return action_graph.build_g_act(candidates)


# ---------- G_obs structure ----------

def test_g_obs_counts_reconcile(g_obs):
    # segment nodes = assessed passports; gap nodes = skip runs
    seg = [n for n in g_obs["nodes"]
           if n["node_kind"] == "evidence_segment"]
    gaps = [n for n in g_obs["nodes"] if n["node_kind"] == "gap_node"]
    assert len(seg) == 25602
    assert g_obs["n_gap_nodes"] == len(gaps) == 2755
    assert g_obs["n_edges"] == 25575
    assert g_obs["n_streams"] == 27


def test_every_edge_resolves_to_passports(g_obs):
    seg_ids = {n["passport_ref"] for n in g_obs["nodes"]
               if n["node_kind"] == "evidence_segment"}
    for e in g_obs["edges"]:
        assert e["src"] in seg_ids and e["dst"] in seg_ids
        assert e["edge_kind"] == "observed_sequence"
        assert "NOT" in e["semantics"] or "only" in e["semantics"]


def test_no_edge_crosses_boundaries(g_obs):
    for e in g_obs["edges"]:
        s = e["scope"]
        # scope is homogeneous by construction; verify src/dst nodes
        # share participant+device via node lookup
    nodes = {n["passport_ref"]: n for n in g_obs["nodes"]
             if n["node_kind"] == "evidence_segment"}
    for e in g_obs["edges"]:
        a, b = nodes[e["src"]], nodes[e["dst"]]
        assert a["scope"]["participant"] == b["scope"]["participant"]
        assert a["scope"]["device"] == b["scope"]["device"]
        assert a["scope"]["session"] == b["scope"]["session"]
        assert a["temporal"]["window_index"] < \
            b["temporal"]["window_index"]


def test_gap_nodes_are_missingness_not_motion(g_obs):
    for n in g_obs["nodes"]:
        if n["node_kind"] == "gap_node":
            assert "NOT" in n["evidence_meaning"]
            assert n["gap"]["n_windows"] >= 1
            assert n["gap"]["member_passport_refs"]


def test_gap_classification_includes_long_gaps(g_obs):
    long_edges = [e for e in g_obs["edges"]
                  if e["temporal"]["gap_class"] == "LONG"]
    assert long_edges
    mx = max(e["temporal"]["elapsed_timestamp_gap_s"]
             for e in g_obs["edges"])
    assert abs(mx - 120.33) < 0.01
    for e in long_edges:
        assert e["temporal"]["bridges_gap"] is True
        assert e["temporal"]["temporal_continuity"] == "LIMITED"
        assert any("not continuously observed" in l
                   for l in e["limitations"])


def test_contiguous_edges_have_no_gap_claim(g_obs):
    for e in g_obs["edges"]:
        if e["temporal"]["adjacency_class"] == "ADJACENT_CONTIGUOUS":
            assert e["temporal"]["bridges_gap"] is False
            assert e["temporal"]["windows_skipped_between"] == 0
            assert e["temporal"]["gap_class"] is None


def test_deterministic_construction(v2_passports, g_obs):
    g2 = obs_graph.build_g_obs(v2_passports[:5000])
    g3 = obs_graph.build_g_obs(v2_passports[:5000])
    assert g2["n_edges"] == g3["n_edges"]
    assert [e["edge_id"] for e in g2["edges"]] == \
        [e["edge_id"] for e in g3["edges"]]


def test_activity_label_provenance(g_obs):
    for n in g_obs["nodes"]:
        if n["node_kind"] != "evidence_segment":
            continue
        al = n["activity_label"]
        assert al["provenance"] == "protocol_label_warning_grade"


# ---------- candidate registry ----------

def test_candidates_only_from_contiguous_labeled_edges(
        g_obs, candidates):
    node_by = {n["passport_ref"]: n for n in g_obs["nodes"]
               if n["node_kind"] == "evidence_segment"}
    edge_by_id = {f"oe:{e['src']}->{e['dst']}": e
                  for e in g_obs["edges"]}
    for c in candidates:
        e = edge_by_id[c["candidate_id"].replace("cand:", "", 1)]
        assert e["temporal"]["adjacency_class"] == \
            "ADJACENT_CONTIGUOUS"
        assert e["temporal"]["bridges_gap"] is False
        for end in ("src_passport", "dst_passport"):
            aid = node_by[c[end]]["activity_label"]["activity_id"]
            assert aid != spec3g3.UNLABELED_ACTIVITY_ID


def test_no_candidates_across_gaps(candidates):
    # no candidate may carry gap-bridging temporal metadata
    for c in candidates:
        assert c["temporal_relationship"]["bridges_gap"] is False
        assert c["temporal_relationship"]["adjacency_class"] == \
            "ADJACENT_CONTIGUOUS"


def test_all_pamap2_candidates_blocked(candidates, g_act):
    assert candidates
    assert all(c["verdict"] == "BLOCKED_NOT_ESTABLISHED"
               for c in candidates)
    assert all(c["conditions"][k] == "NOT_ASSESSED"
               for c in candidates
               for k in spec3g3.TRANSITION_CONDITIONS)
    assert g_act["n_edges"] == 0
    assert g_act["candidate_verdict_counts"] == \
        {"BLOCKED_NOT_ESTABLISHED": len(candidates)}


def test_candidate_reason_codes(candidates):
    for c in candidates:
        assert "CAND:BLOCKED_NOT_ESTABLISHED" in c["reason_codes"]
        assert "COND:ALL_NOT_ASSESSED" in c["reason_codes"]
        assert "GEN:OBSERVED_CONTIGUOUS_ADJACENCY" in c["reason_codes"]
        # label change recorded as generation reason, not evidence
        if c["label_evidence"]["src_activity_id"] != \
                c["label_evidence"]["dst_activity_id"]:
            assert "GEN:ACTIVITY_LABEL_CHANGE" in c["reason_codes"]


def test_negative_adjacency_cannot_support():
    """Chronological adjacency alone must never yield SUPPORTED."""
    # even if all conditions were somehow PASS except via evidence,
    # candidate_verdict requires all four; simulate full PASS:
    full = {c: "PASS" for c in spec3g3.TRANSITION_CONDITIONS}
    assert action_graph.candidate_verdict(full) == "SUPPORTED"
    # but with PAMAP2 profile (all NOT_ASSESSED) it cannot:
    pam = spec3g3.PAMAP2_CONDITION_EVIDENCE
    assert action_graph.candidate_verdict(pam) == \
        "BLOCKED_NOT_ESTABLISHED"
    # mixed: one REJECTED -> INADMISSIBLE
    mixed = dict(full); mixed["outcome"] = "REJECTED"
    assert action_graph.candidate_verdict(mixed) == "INADMISSIBLE"
    mixed2 = dict(full); mixed2["context"] = "NOT_ASSESSED"
    assert action_graph.candidate_verdict(mixed2) == \
        "BLOCKED_NOT_ESTABLISHED"


def test_g_act_only_contains_supported(candidates):
    g = action_graph.build_g_act(candidates)
    for e in g["edges"]:
        assert e["verdict"] == "SUPPORTED"
    # registry retains blocked candidates separately
    assert len(candidates) > g["n_edges"]


# ---------- serialized artifacts ----------

@pytest.mark.skipif(not (V3 / "reproducibility_manifest_v3.json")
                    .exists(), reason="3G.3 outputs not generated")
def test_v3_artifacts_reconcile():
    man = json.loads(
        (V3 / "reproducibility_manifest_v3.json").read_text())
    t = man["totals"]
    assert t["n_g_obs_edges"] == 25575
    assert t["g_act_edges"] == 0
    nodes = _load_jsonl_gz(V3 / "observed_sequence_nodes_v1.jsonl.gz",
                           limit=5)
    assert nodes and nodes[0]["node_kind"] in \
        ("evidence_segment", "gap_node")
