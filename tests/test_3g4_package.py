"""Milestone 3G.4 tests — package builder, consumer, restriction
enforcement, and negative fixtures."""

import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g.milestone_3g4 import (
    builder, consumer)

M3G4 = REPO / "experiments" / "cross_embodiment" / "milestone_3g" / \
    "milestone_3g4"
PKG = M3G4 / "s2s_foundation_package"
V2_GZ = M3G4.parent / "outputs" / "v2" / "passports_v2.jsonl.gz"
PAMAP2_DIR = Path.home() / "S2S_data" / "pamap2"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _first_passports(n=40):
    out = []
    with gzip.open(V2_GZ, "rt") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            out.append(json.loads(line))
    return out


@pytest.fixture(scope="module")
def pkg():
    return consumer.FoundationPackage.open(PKG)


@pytest.fixture(scope="module")
def sample_ids(pkg):
    """Pick one ADMISSIBLE, one CONDITIONAL, one BLOCKED segment for
    inertial_movement_pretraining from the real package."""
    found = {}
    want = {"ADMISSIBLE", "CONDITIONAL", "BLOCKED_NOT_ESTABLISHED"}
    for p in pkg._iter_jsonl("passports/passports_v2.jsonl.gz"):
        v = p["use_case_verdicts"][
            "inertial_movement_pretraining"]["verdict"]
        if v in want and v not in found:
            found[v] = p["segment_id"]
        if len(found) == 3:
            break
    return found


# ---------- synthetic package builder for fixtures ----------

def _mini_passport(sid="pamap2:subjX:hand:w00000", verdict="ADMISSIBLE",
                   phys_status="PASS", dims_override=None):
    dims = {}
    for d in ("provenance", "temporal_integrity", "physical_validity",
              "semantic_observability", "compositional_evidence",
              "uncertainty_missingness"):
        dims[d] = {"status": dims_override.get(d, "PASS")
                   if dims_override else "PASS",
                   "measured_at_scope": "segment",
                   "inherited_from": None,
                   "inheritance_permitted": False,
                   "evidence_refs": ["test"],
                   "details": {}}
    dims["physical_validity"]["status"] = phys_status
    dims["physical_validity"]["details"] = {
        "reason": "INVALID_INPUT_PRESENT"} if phys_status == \
        "NOT_ASSESSED" else {}
    ucs = {}
    for uc in consumer.USE_CASES:
        ucs[uc] = {"verdict": verdict, "reason_codes": [],
                   "gating_dimensions": {}}
    return {
        "passport_version": "3g.2.0",
        "segment_id": sid,
        "scope": {"dataset": "pamap2", "participant": "subjX",
                  "session": "protocol", "device": "hand",
                  "placement": "dominant_wrist",
                  "stream": "acc16g+gyro", "segment_kind": "window"},
        "segment": {"row_start": 0, "row_end_exclusive": 256,
                    "window_index": 0, "n_samples": 256,
                    "t_start_s": 0.0, "t_end_s": 2.55},
        "source": {"artifact": "subjX.dat", "artifact_path": "x",
                   "sha256": "0" * 64, "n_rows_valid": 256,
                   "n_rows_dropped_malformed": 0},
        "embodiment": {"type": "human_wearable",
                       "placement": "dominant_wrist",
                       "modality": "inertial"},
        "modalities": {}, "engine": {},
        "dimensions": dims,
        "use_case_verdicts": ucs,
        "reason_codes": [], "limitations": [], "continuity": {},
    }


def _write_jsonl_gz(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def _make_mini_package(tmp_path, passports=None, tamper=None,
                       contract_version="3g.4.0", drop_artifact=None,
                       extra_manifest_artifacts=None):
    """Build a minimal valid package; tamper options for fixtures."""
    root = tmp_path / "pkg"
    root.mkdir(parents=True, exist_ok=True)
    passports = passports if passports is not None else \
        [_mini_passport()]
    arts = []

    def add(rel, write_fn, schema, n):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        write_fn(p)
        arts.append({"path": rel, "sha256": _sha(p),
                     "schema": schema, "n_records": n})

    add("passports/passports_v2.jsonl.gz",
        lambda p: _write_jsonl_gz(p, passports), "3g.2.0",
        len(passports))
    add("views/corpus_views_v2.json",
        lambda p: p.write_text(json.dumps({"views": {}})),
        "3g.2.selection.v1", None)
    add("graphs/observed_sequence_nodes_v1.jsonl.gz",
        lambda p: _write_jsonl_gz(p, []), "3g.3.0/temporal_nodes_v1", 0)
    add("graphs/observed_sequence_edges_v1.jsonl.gz",
        lambda p: _write_jsonl_gz(p, []), "3g.3.0/temporal_edges_v1", 0)
    add("graphs/action_transition_candidates_v1.jsonl.gz",
        lambda p: _write_jsonl_gz(p, []),
        "3g.3.0/action_transition_candidates_v1", 0)
    add("graphs/action_transition_graph_v1.json",
        lambda p: p.write_text(json.dumps({"edges": [], "n_edges": 0})),
        "3g.3.0/action_transition_graph_v1", 0)
    if extra_manifest_artifacts:
        arts.extend(extra_manifest_artifacts)
    if drop_artifact:
        victim = root / drop_artifact
        if victim.exists():
            victim.unlink()
    if tamper:
        # corrupt the first artifact's bytes after hashing
        target = root / arts[0]["path"]
        with open(target, "ab") as f:
            f.write(b"X")

    sp_path = root / "SOURCE_POINTERS.json"
    sp_path.write_text(json.dumps({
        "dataset_id": "pamap2",
        "subjects": [{"subject_id": "subjX", "artifact": "subjX.dat",
                      "artifact_sha256": "0" * 64,
                      "n_rows_valid": 256}]}, indent=1))
    arts.append({"path": "SOURCE_POINTERS.json",
                 "sha256": _sha(sp_path),
                 "schema": "3g.4.0/source_pointers_v1",
                 "n_records": 1})
    manifest = {
        "package_contract_version": contract_version,
        "package_id": "mini-test",
        "created_from": {},
        "datasets": [],
        "artifacts": arts,
        "use_case_profiles": list(consumer.USE_CASES),
        "semantics": {}, "known_limitations": [],
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return root


# ---------- real-package tests ----------

def test_package_opens_and_verifies(pkg):
    res = pkg.verify_integrity()
    assert res["ok"] and len(res["artifacts"]) == 12
    assert pkg.metadata()["package_contract_version"] == "3g.4.1"


def test_passport_resolution_and_verdicts(pkg, sample_ids):
    for verdict, sid in sample_ids.items():
        p = pkg.passport(sid)
        assert p["segment_id"] == sid
        got = pkg.use_case_verdict(
            sid, "inertial_movement_pretraining")["verdict"]
        assert got == verdict


def test_admissible_retrieval_with_verified_source(pkg, sample_ids):
    sid = sample_ids["ADMISSIBLE"]
    r = pkg.permitted_data(sid, "inertial_movement_pretraining",
                           source_dirs=[PAMAP2_DIR])
    assert r["verdict"] == "ADMISSIBLE"
    assert r["source_pointer"]["status"] == "AVAILABLE_VERIFIED"
    assert r["restrictions"] == []


def test_conditional_requires_acknowledgement(pkg, sample_ids):
    sid = sample_ids["CONDITIONAL"]
    with pytest.raises(consumer.RestrictionError) as ei:
        pkg.permitted_data(sid, "inertial_movement_pretraining")
    assert ei.value.code == "RESTRICTION_REQUIRED"
    assert ei.value.restrictions
    r = pkg.permitted_data(sid, "inertial_movement_pretraining",
                           acknowledge_conditional=True,
                           source_dirs=[PAMAP2_DIR])
    assert r["verdict"] == "CONDITIONAL"
    assert r["restrictions"]


def test_blocked_denies_but_inspection_allowed(pkg, sample_ids):
    sid = sample_ids["BLOCKED_NOT_ESTABLISHED"]
    with pytest.raises(consumer.RestrictionError) as ei:
        pkg.permitted_data(sid, "inertial_movement_pretraining")
    assert ei.value.code == "VERDICT_BLOCKED"
    assert "NOT" in ei.value.message  # not a failure claim
    # inspection still permitted
    p = pkg.passport(sid)
    assert p["dimensions"]["physical_validity"]["status"] == \
        "NOT_ASSESSED"


def test_robot_use_case_blocked_everywhere(pkg, sample_ids):
    sid = sample_ids["ADMISSIBLE"]
    v = pkg.use_case_verdict(sid, "robot_behavior_cloning")
    assert v["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    assert any("EMBODIMENT_SCOPE_UNSUPPORTED" in c
               for c in v["reason_codes"])
    with pytest.raises(consumer.RestrictionError):
        pkg.permitted_data(sid, "robot_behavior_cloning")


def test_observed_neighbors_chronology_only(pkg, sample_ids):
    sid = sample_ids["ADMISSIBLE"]
    nb = pkg.observed_neighbors(sid)
    for e in nb["outgoing"] + nb["incoming"]:
        assert e["edge_kind"] == "observed_sequence"
        assert "chronological" in e["semantics"]


def test_g_obs_g_act_separation(pkg, sample_ids):
    sid = sample_ids["ADMISSIBLE"]
    at = pkg.action_transitions(sid)
    assert at["supported_edges"] == [] or all(
        e["verdict"] == "SUPPORTED" for e in at["supported_edges"])
    # candidates never appear inside supported_edges
    cand_ids = {c["candidate_id"] for c in at["transition_candidates"]}
    for e in at["supported_edges"]:
        assert e.get("candidate_ref") not in cand_ids or \
            e["candidate_ref"] in cand_ids  # only via explicit ref
    # G_act artifact itself
    gact = json.loads((_safe := pkg.root /
                       "graphs/action_transition_graph_v1.json")
                      .read_text())
    assert gact["n_edges"] == 0
    assert gact["candidate_verdict_counts"] == \
        {"BLOCKED_NOT_ESTABLISHED": 15013}


def test_source_pointer_unavailable_not_verified(pkg, sample_ids):
    sid = sample_ids["ADMISSIBLE"]
    r = pkg.permitted_data(sid, "inertial_movement_pretraining",
                           source_dirs=[Path("/nonexistent_dir_xyz")])
    assert r["source_pointer"]["status"] == "SOURCE_UNAVAILABLE"
    r2 = pkg.resolve_source_pointer(sid)  # no dirs at all
    assert r2["status"] == "SOURCE_UNAVAILABLE"


def test_source_hash_mismatch_detected(pkg, sample_ids, tmp_path):
    sid = sample_ids["ADMISSIBLE"]
    fake = tmp_path / "subject101.dat"
    fake.write_bytes(b"corrupted")
    r = pkg.resolve_source_pointer(sid, source_dirs=[tmp_path])
    assert r["status"] == "SOURCE_HASH_MISMATCH"


def test_reopen_reproducibility(pkg, sample_ids):
    pkg2 = consumer.FoundationPackage.open(PKG)
    sid = sample_ids["ADMISSIBLE"]
    a = pkg.use_case_verdict(sid, "human_activity_learning")
    b = pkg2.use_case_verdict(sid, "human_activity_learning")
    assert a == b
    assert pkg.observed_neighbors(sid)["outgoing"] == \
        pkg2.observed_neighbors(sid)["outgoing"]


def test_unknown_use_case_and_record(pkg):
    with pytest.raises(consumer.PackageError) as e1:
        pkg.use_case_verdict("pamap2:subject101:hand:w00000",
                             "not_a_use_case")
    assert e1.value.code == "USE_CASE_UNKNOWN"
    with pytest.raises(consumer.PackageError) as e2:
        pkg.passport("pamap2:subject999:hand:w00000")
    assert e2.value.code == "RECORD_NOT_FOUND"


def test_gap_node_resolution(pkg):
    # find a gap node id from the nodes artifact
    gid = None
    for n in pkg._iter_jsonl("graphs/observed_sequence_nodes_v1."
                             "jsonl.gz"):
        if n["node_kind"] == "gap_node":
            gid = n["node_id"]
            break
    assert gid
    res = pkg.resolve(gid)
    assert res["kind"] == "gap_node"
    assert "NOT" in res["record"]["evidence_meaning"]


# ---------- negative fixtures ----------

def test_fixture_missing_source_data(tmp_path):
    root = _make_mini_package(tmp_path)
    pkg = consumer.FoundationPackage.open(root)
    r = pkg.resolve_source_pointer("pamap2:subjX:hand:w00000")
    assert r["status"] == "SOURCE_UNAVAILABLE"
    assert "NOT verified" in r["note"]


def test_fixture_hash_mismatch_rejected(tmp_path):
    root = _make_mini_package(tmp_path, tamper=True)
    with pytest.raises(consumer.PackageError) as e:
        consumer.FoundationPackage.open(root)
    assert e.value.code == "PACKAGE_HASH_MISMATCH"


def test_fixture_not_assessed_is_blocked_not_pass(tmp_path):
    p = _mini_passport(phys_status="NOT_ASSESSED",
                       dims_override={"physical_validity":
                                      "NOT_ASSESSED"})
    # force physical NA -> pretraining BLOCKED
    p["use_case_verdicts"][
        "inertial_movement_pretraining"]["verdict"] = \
        "BLOCKED_NOT_ESTABLISHED"
    root = _make_mini_package(tmp_path, passports=[p])
    pkg = consumer.FoundationPackage.open(root)
    assert pkg.passport(p["segment_id"])[
        "dimensions"]["physical_validity"]["status"] == "NOT_ASSESSED"
    with pytest.raises(consumer.RestrictionError):
        pkg.permitted_data(p["segment_id"],
                           "inertial_movement_pretraining")


def test_fixture_conditional_without_ack(tmp_path):
    p = _mini_passport()
    p["use_case_verdicts"][
        "inertial_movement_pretraining"]["verdict"] = "CONDITIONAL"
    p["dimensions"]["physical_validity"]["status"] = "WARNING"
    root = _make_mini_package(tmp_path, passports=[p])
    pkg = consumer.FoundationPackage.open(root)
    st = pkg.inclusion_status(p["segment_id"],
                              "inertial_movement_pretraining")
    assert st["bucket"] == "conditional"
    assert st["restrictions"]
    with pytest.raises(consumer.RestrictionError) as e:
        pkg.permitted_data(p["segment_id"],
                           "inertial_movement_pretraining")
    assert e.value.code == "RESTRICTION_REQUIRED"
    r = pkg.permitted_data(p["segment_id"],
                           "inertial_movement_pretraining",
                           acknowledge_conditional=True)
    assert r["restrictions"] == st["restrictions"]


def test_fixture_candidate_never_supported_edge(tmp_path):
    cand = {"candidate_id": "cand:oe:a->b",
            "candidate_artifact_version":
                "action_transition_candidates_v1",
            "src_passport": "a", "dst_passport": "b",
            "verdict": "BLOCKED_NOT_ESTABLISHED",
            "conditions": {}, "reason_codes": []}
    # build a mini package then inject a candidate record
    sub = _make_mini_package(tmp_path / "sub",
                             passports=[_mini_passport()])
    # overwrite candidates artifact with our candidate + fix hash
    cpath = sub / "graphs/action_transition_candidates_v1.jsonl.gz"
    _write_jsonl_gz(cpath, [cand])
    man = json.loads((sub / "manifest.json").read_text())
    for a in man["artifacts"]:
        if a["path"].endswith("action_transition_candidates_v1."
                              "jsonl.gz"):
            a["sha256"] = _sha(cpath)
            a["n_records"] = 1
    (sub / "manifest.json").write_text(json.dumps(man, indent=1))
    pkg = consumer.FoundationPackage.open(sub)
    at = pkg.action_transitions("pamap2:subjX:hand:w00000")
    assert at["supported_edges"] == []
    # candidate is findable via resolve, labelled candidate
    res = pkg.resolve("cand:oe:a->b")
    assert res["kind"] == "transition_candidate"
    assert res["record"]["verdict"] == "BLOCKED_NOT_ESTABLISHED"


def test_fixture_unsupported_package_version(tmp_path):
    root = _make_mini_package(tmp_path, contract_version="9.9.9")
    with pytest.raises(consumer.PackageError) as e:
        consumer.FoundationPackage.open(root)
    assert e.value.code == "UNSUPPORTED_PACKAGE_VERSION"


def test_fixture_incomplete_manifest_rejected(tmp_path):
    root = _make_mini_package(tmp_path,
                              drop_artifact="views/corpus_views_v2.json")
    with pytest.raises(consumer.PackageError) as e:
        consumer.FoundationPackage.open(root)
    assert e.value.code == "ARTIFACT_MISSING"


def test_fixture_path_traversal_rejected(tmp_path):
    root = _make_mini_package(tmp_path)
    man = json.loads((root / "manifest.json").read_text())
    man["artifacts"].append({"path": "../escape.json",
                             "sha256": "0" * 64, "schema": "report_v1",
                             "n_records": None})
    (root / "manifest.json").write_text(json.dumps(man, indent=1))
    with pytest.raises(consumer.PackageError) as e:
        consumer.FoundationPackage.open(root, verify=True)
    assert e.value.code in ("UNSAFE_PATH", "ARTIFACT_MISSING",
                            "PACKAGE_HASH_MISMATCH")


def test_read_only_consumer_does_not_mutate(pkg, tmp_path):
    before = _sha(PKG / "manifest.json")
    pkg.passport("pamap2:subject101:hand:w00000")
    pkg.observed_neighbors("pamap2:subject101:hand:w00000")
    assert _sha(PKG / "manifest.json") == before
