"""Milestone 3G.5 tests — independent consumer conformance.

The client under test (milestone_3g5/client.py) must not import any
S2S-internal modules; these tests verify contract conformance on a
relocated package copy.
"""

import gzip
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g.milestone_3g5 import client

M3G4 = REPO / "experiments" / "cross_embodiment" / "milestone_3g" / \
    "milestone_3g4"
PKG_SRC = M3G4 / "s2s_foundation_package"
PAMAP2_DIR = Path.home() / "S2S_data" / "pamap2"

SEG_ADM = "pamap2:subject101:hand:w00009"
SEG_COND = "pamap2:subject101:hand:w00000"
SEG_BLK = "pamap2:subject101:hand:w00074"
UC = "inertial_movement_pretraining"


def _client():
    return client.IndependentClient.open(PKG_SRC)


def test_client_has_no_s2s_imports():
    import ast
    path = (REPO / "experiments/cross_embodiment/milestone_3g/"
            "milestone_3g5/client.py")
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert not any(bad in a.name for bad in
                               ("milestone", "s2s", "physics")), a.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not any(bad in mod for bad in
                           ("milestone", "s2s", "physics")), mod


def test_relocated_package_opens(tmp_path):
    dst = tmp_path / "relocated_pkg"
    shutil.copytree(PKG_SRC, dst)
    c = client.IndependentClient.open(dst)
    assert c.metadata()["package_contract_version"] in {"3g.4.0", "3g.4.1"}
    assert c.verify_integrity()["ok"]


def test_no_absolute_paths_in_package():
    man = json.loads((PKG_SRC / "manifest.json").read_text())
    sp = json.loads((PKG_SRC / "SOURCE_POINTERS.json").read_text())
    for a in man["artifacts"]:
        assert not Path(a["path"]).is_absolute()
        assert ".." not in Path(a["path"]).parts
    for s in sp["subjects"]:
        assert not Path(s["artifact"]).is_absolute()


def test_all_four_verdicts_enforced():
    c = _client()
    # ADMISSIBLE
    r = c.permitted_data(SEG_ADM, UC,
                         source_resolver=lambda n: PAMAP2_DIR / n)
    assert r["verdict"] == "ADMISSIBLE"
    assert r["source_pointer"]["status"] == "AVAILABLE_VERIFIED"
    # CONDITIONAL
    with pytest.raises(client.RestrictionRequired) as e:
        c.permitted_data(SEG_COND, UC)
    assert e.value.restrictions
    r = c.permitted_data(SEG_COND, UC, acknowledge_conditional=True)
    assert r["verdict"] == "CONDITIONAL" and r["restrictions"]
    # BLOCKED
    with pytest.raises(client.VerdictDenied) as e:
        c.permitted_data(SEG_BLK, UC)
    assert e.value.code == "VERDICT_BLOCKED"
    assert "NOT" in str(e.value)  # not a failure claim
    # inspection still works
    assert c.passport(SEG_BLK)["dimensions"][
        "physical_validity"]["status"] == "NOT_ASSESSED"
    # INADMISSIBLE (physical REJECTED on pretraining)
    seg_rej = None
    for p in c._load_passports().values():
        if p["use_case_verdicts"][UC]["verdict"] == "INADMISSIBLE":
            seg_rej = p["segment_id"]
            break
    assert seg_rej
    with pytest.raises(client.VerdictDenied) as e:
        c.permitted_data(seg_rej, UC)
    assert e.value.code == "VERDICT_INADMISSIBLE"


def test_semantic_safeguards():
    c = _client()
    # engine tier is not a verdict
    pe = c.physical_evidence(SEG_ADM)
    assert "engine_tier_reference" in pe
    assert "reference only" in pe["note"]
    # association stays WARNING
    te = c.temporal_evidence(SEG_ADM)
    assert te["ordering_evidence"]["timestamp_association"] == \
        "WARNING"
    # neighbors are chronology-only
    nb = c.observed_neighbors(SEG_ADM)
    for e in nb["outgoing"] + nb["incoming"]:
        assert "chronological" in e["semantics"]
    # G_act empty; candidates exist but labelled
    at = c.action_transitions(SEG_ADM)
    assert at["supported_edges"] == []
    # NOT_ASSESSED report
    rep = c.not_assessed_report()
    assert "physical_validity" in rep


def test_negative_cases(tmp_path):
    dst = tmp_path / "pkg"
    shutil.copytree(PKG_SRC, dst)
    c = client.IndependentClient.open(dst)  # verified: retrieval ops
                                           # require integrity

    with pytest.raises(client.ContractError) as e:
        c.passport("pamap2:nope:hand:w00000")
    assert e.value.code == "RECORD_NOT_FOUND"
    with pytest.raises(client.ContractError) as e:
        c.use_case_verdict(SEG_ADM, "bogus")
    assert e.value.code == "USE_CASE_UNKNOWN"

    # missing source
    r = c.source_pointer(SEG_ADM, lambda n: Path("/nope") / n)
    assert r["status"] == "SOURCE_UNAVAILABLE"
    # hash mismatch
    bad = tmp_path / "subject101.dat"
    bad.write_bytes(b"corrupt")
    r = c.source_pointer(SEG_ADM, lambda n: bad if "101" in n else None)
    assert r["status"] == "SOURCE_HASH_MISMATCH"

    # relocated subject109 fixture verifies
    fix = tmp_path / "fix"
    fix.mkdir()
    shutil.copyfile(PAMAP2_DIR / "subject109.dat", fix / "subject109.dat")
    seg109 = next(k for k in c._load_passports()
                  if ":subject109:" in k)
    r = c.source_pointer(seg109, lambda n: fix / n)
    assert r["status"] == "AVAILABLE_VERIFIED"


def test_corruption_and_version_rejection(tmp_path):
    # artifact corruption
    dst = tmp_path / "pkg1"
    shutil.copytree(PKG_SRC, dst)
    victim = dst / "reports/gap_discontinuity_report_v1.json"
    with open(victim, "ab") as f:
        f.write(b"X")
    with pytest.raises(client.ContractError) as e:
        client.IndependentClient.open(dst)
    assert e.value.code == "PACKAGE_HASH_MISMATCH"

    # bad version
    dst2 = tmp_path / "pkg2"
    shutil.copytree(PKG_SRC, dst2)
    mp = dst2 / "manifest.json"
    m = json.loads(mp.read_text())
    m["package_contract_version"] = "0.0.0"
    mp.write_text(json.dumps(m))
    with pytest.raises(client.ContractError) as e:
        client.IndependentClient.open(dst2)
    assert e.value.code == "UNSUPPORTED_PACKAGE_VERSION"

    # missing artifact
    dst3 = tmp_path / "pkg3"
    shutil.copytree(PKG_SRC, dst3)
    (dst3 / "views/corpus_views_v2.json").unlink()
    with pytest.raises(client.ContractError) as e:
        client.IndependentClient.open(dst3)
    assert e.value.code in ("ARTIFACT_MISSING", "PACKAGE_HASH_MISMATCH")

    # path traversal
    dst4 = tmp_path / "pkg4"
    shutil.copytree(PKG_SRC, dst4)
    mp4 = dst4 / "manifest.json"
    m4 = json.loads(mp4.read_text())
    m4["artifacts"].append({"path": "../x", "sha256": "0" * 64,
                            "schema": "3g.4.0"})
    mp4.write_text(json.dumps(m4))
    with pytest.raises(client.ContractError):
        client.IndependentClient.open(dst4)


def test_determinism_across_openings():
    c1 = client.IndependentClient.open(PKG_SRC)
    c2 = client.IndependentClient.open(PKG_SRC)
    v1 = c1.use_case_verdict(SEG_ADM, UC)
    v2 = c2.use_case_verdict(SEG_ADM, UC)
    assert v1 == v2
    n1 = [e["edge_id"] for e in c1.observed_neighbors(SEG_ADM)["outgoing"]]
    n2 = [e["edge_id"] for e in c2.observed_neighbors(SEG_ADM)["outgoing"]]
    assert n1 == n2
