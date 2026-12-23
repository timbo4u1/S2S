"""Public MVP tests — synthetic profile only, no external data."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "admission-dist"))

from s2s_admission import cli, core  # noqa: E402

PKG = ROOT / "admission-dist/s2s_admission/profiles/synthetic_profile"
PROFILE = PKG / "profile.json"
REQ = PKG / "requirements"
R1 = REQ / "r1_unit_agnostic.json"
R2 = REQ / "r2_synchronized_camera.json"
R3 = REQ / "r3_no_stale.json"


@pytest.fixture(scope="module")
def profile():
    return core.load_profile(str(PROFILE))


# ---------------------------------------------------------------------------
# profile + inspect + assess
# ---------------------------------------------------------------------------
def test_profile_loads_and_validates(profile):
    assert profile["profile_version"] == "s2s.profile.v1"
    assert len(profile["episodes"]) == 6
    assert profile["_profile_sha256"]


def test_profile_rejects_duplicate_index(tmp_path):
    bad = json.loads(PROFILE.read_text())
    bad["episodes"][1]["episode_index"] = 0
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="duplicate"):
        core.load_profile(str(p))


def test_inspect_summary(profile):
    ds = core.inspect_profile(profile)
    assert ds["dataset_id"] == "s2s_synthetic_demo_v1"
    assert ds["n_episodes"] == 6
    assert ds["eligibility_counts"] == {
        "ADMISSIBLE": 2, "CONDITIONAL": 2, "INADMISSIBLE": 2}


def test_assess_consistent(profile):
    res = core.assess_profile(profile)
    assert res["assess_consistent"] is True
    assert res["consistency_mismatches"] == []


# ---------------------------------------------------------------------------
# validate — verdict semantics
# ---------------------------------------------------------------------------
def test_r1_counts(profile):
    val = core.validate_dataset(profile, str(R1))
    assert val["counts"] == {"ADMISSIBLE": 2, "CONDITIONAL": 2,
                             "INADMISSIBLE": 2}


def test_r1_conditional_acknowledged(profile):
    val = core.validate_dataset(profile, str(R1))
    cond = [d for d in val["decisions"]
            if d["admission"] == "CONDITIONAL"]
    assert {d["episode_index"] for d in cond} == {1, 2}
    assert all(d["conditional_acknowledged"] for d in cond)
    assert all(d["restrictions"] for d in cond)


def test_r2_fails_closed(profile):
    """Camera/timestamp requirements must block every usable episode."""
    val = core.validate_dataset(profile, str(R2))
    assert val["counts"] == {"BLOCKED_NOT_ESTABLISHED": 4,
                             "INADMISSIBLE": 2}
    for d in val["decisions"]:
        if d["stage1_verdict"] != "INADMISSIBLE":
            assert d["admission"] == "BLOCKED_NOT_ESTABLISHED"
            assert d["reasons"]


def test_r3_forbidden_restriction(profile):
    val = core.validate_dataset(profile, str(R3))
    assert val["counts"] == {"ADMISSIBLE": 2, "CONDITIONAL": 1,
                             "INADMISSIBLE": 3}
    d1 = next(d for d in val["decisions"]
              if d["episode_index"] == 1)
    assert d1["admission"] == "INADMISSIBLE"
    assert any("forbidden_restriction" in r for r in d1["reasons"])


def test_inadmissible_cannot_be_rescued(profile):
    permissive = {"experiment_id": "x", "requires": {}}
    for e in profile["episodes"]:
        if e["eligibility"]["verdict"] == "INADMISSIBLE":
            d = core.validate_episode(e, permissive, "0" * 64)
            assert d["admission"] == "INADMISSIBLE"


def test_conditional_requires_acknowledgement(profile):
    r = {"experiment_id": "x", "requires": {},
         "acknowledge_conditional": False}
    for e in profile["episodes"]:
        if e["eligibility"]["verdict"] == "CONDITIONAL":
            d = core.validate_episode(e, r, "0" * 64)
            assert d["admission"] == "INADMISSIBLE"


def test_blocked_never_downgraded_by_ack(profile):
    """A CONDITIONAL episode blocked by R must stay BLOCKED."""
    e = next(e for e in profile["episodes"]
             if e["eligibility"]["verdict"] == "CONDITIONAL")
    r = {"requires": {"camera_sync_required": True},
         "acknowledge_conditional": True}
    d = core.validate_episode(e, r, "0" * 64)
    assert d["admission"] == "BLOCKED_NOT_ESTABLISHED"


# ---------------------------------------------------------------------------
# manifest + verify
# ---------------------------------------------------------------------------
def test_manifest_determinism(profile):
    val = core.validate_dataset(profile, str(R1))
    m1 = core.build_manifest(profile, str(R1))
    m2 = core.build_manifest(profile, str(R1))
    assert m1["manifest_sha256"] == m2["manifest_sha256"]


def test_manifest_contents(profile):
    val = core.validate_dataset(profile, str(R1))
    m = core.build_manifest(profile, str(R1))
    assert m["n_episodes"] == 6
    assert m["n_admitted"] == 4
    assert m["profile"]["sha256"] == profile["_profile_sha256"]
    for e in m["episodes"]:
        assert e["record_id"] and e["source_ref"]
        assert e["content_sha256"]


def test_verify_passes(profile, tmp_path):
    val = core.validate_dataset(profile, str(R1))
    m = core.build_manifest(profile, str(R1))
    mp = tmp_path / "man.json"
    mp.write_text(json.dumps(m))
    rep = core.verify_manifest(str(mp), profile, requirements_path=str(R1))
    assert rep["all_passed"]
    assert rep["checks"]["content_files_rehashed_ok"] == 6
    assert rep["checks"]["episode_identities_verified"] == 6


def test_verify_detects_tampering(profile, tmp_path):
    val = core.validate_dataset(profile, str(R1))
    m = core.build_manifest(profile, str(R1))
    m["episodes"][0]["content_sha256"] = "0" * 64
    mp = tmp_path / "man.json"
    mp.write_text(json.dumps(m))
    rep = core.verify_manifest(str(mp), profile, requirements_path=str(R1))
    assert not rep["all_passed"]


def test_verify_detects_missing_content(profile, tmp_path):
    val = core.validate_dataset(profile, str(R1))
    m = core.build_manifest(profile, str(R1))
    m["episodes"][0]["content_path"] = "content/does_not_exist.bin"
    # fix self-hash so only content check fails
    m["manifest_sha256"] = core.sha256_obj(
        {k: v for k, v in m.items() if k != "manifest_sha256"})
    mp = tmp_path / "man.json"
    mp.write_text(json.dumps(m))
    rep = core.verify_manifest(str(mp), profile, requirements_path=str(R1))
    assert not rep["all_passed"]
    assert rep["checks"]["content_files_rehashed_failed"]


# ---------------------------------------------------------------------------
# CLI end-to-end (subprocess, like CI)
# ---------------------------------------------------------------------------
def _cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "s2s_admission", *args],
        cwd=str(ROOT / "admission-dist"),
        capture_output=True, text=True)


def test_cli_full_workflow(tmp_path):
    prof = str(PROFILE)
    out = tmp_path
    r = _cli("inspect", "--profile", prof, "-o", str(out / "i.json"))
    assert r.returncode == 0
    r = _cli("assess", "--profile", prof, "-o", str(out / "a.json"))
    assert r.returncode == 0
    for name, req in (("r1", R1), ("r2", R2), ("r3", R3)):
        r = _cli("validate", str(req), "--profile", prof,
                 "-o", str(out / f"v_{name}.json"))
        assert r.returncode == 0
    r = _cli("manifest", str(R1), "--profile", prof,
             "-o", str(out / "man.json"))
    assert r.returncode == 0
    r = _cli("verify", str(out / "man.json"), "--profile", prof,
             "-o", str(out / "ver.json"))
    assert r.returncode == 0
    rep = json.loads((out / "ver.json").read_text())
    assert rep["all_passed"]


def test_cli_verify_failure_exit_code(tmp_path):
    prof = str(PROFILE)
    man = tmp_path / "man.json"
    _cli("manifest", str(R1), "--profile", prof, "-o", str(man))
    m = json.loads(man.read_text())
    m["episodes"][0]["record_id"] = "tampered"
    man.write_text(json.dumps(m))
    r = _cli("verify", str(man), "--profile", prof)
    assert r.returncode == 1
