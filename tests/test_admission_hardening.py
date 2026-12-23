"""0.1.1 hardening regression tests — reproduce every finding from
the s2s-admission 0.1.0 published-artifact safety audit
(Milestone 8.2.6.2.3). Synthetic fixtures only."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "admission-dist"))

from s2s_admission import cli, core  # noqa: E402
from s2s_admission.requirements import (  # noqa: E402
    RequirementsError, validate_requirements)

PKG = ROOT / "admission-dist/s2s_admission/profiles/synthetic_profile"
PROFILE = PKG / "profile.json"
REQ = PKG / "requirements"
R1 = REQ / "r1_unit_agnostic.json"
R2 = REQ / "r2_synchronized_camera.json"
R3 = REQ / "r3_no_stale.json"


@pytest.fixture(scope="module")
def profile():
    return core.load_profile(str(PROFILE))


def _write(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(json.dumps(obj))
    return p


def _inconsistent_profile(tmp_path):
    """Audit fixture: ep0 all_finite=false but declared ADMISSIBLE."""
    bad = json.loads(PROFILE.read_text())
    bad["episodes"][0]["evidence"]["action_integrity"][
        "all_finite"] = False
    p = _write(tmp_path, "inconsistent.json", bad)
    return core.load_profile(str(p))


def _req(**over):
    r = json.loads(R1.read_text())
    r.update(over)
    return r


# ---------------------------------------------------------------------------
# Part A — evidence-consistency enforcement
# ---------------------------------------------------------------------------
def test_validate_rejects_inconsistent_profile(tmp_path):
    prof = _inconsistent_profile(tmp_path)
    with pytest.raises(core.ProfileInconsistentError) as ei:
        core.validate_dataset(prof, str(R1))
    assert ei.value.affected_episode_indices == [0]
    assert ei.value.mismatches[0]["issue"] == \
        "hard_evidence_failure_but_eligible_verdict"
    assert ei.value.to_dict()["error"] == "profile_inconsistent"


def test_manifest_rejects_inconsistent_profile(tmp_path):
    prof = _inconsistent_profile(tmp_path)
    with pytest.raises(core.ProfileInconsistentError):
        core.build_manifest(prof, str(R1))


def test_direct_api_cannot_bypass_consistency(tmp_path):
    """validate_episode itself refuses an inconsistent episode."""
    prof = _inconsistent_profile(tmp_path)
    ep = prof["episodes"][0]
    r = json.loads(R1.read_text())
    with pytest.raises(core.ProfileInconsistentError):
        core.validate_episode(ep, r, "0" * 64)


def test_cli_validate_inconsistent_exit_2(tmp_path):
    bad = json.loads(PROFILE.read_text())
    bad["episodes"][0]["evidence"]["action_integrity"][
        "all_finite"] = False
    p = _write(tmp_path, "bad.json", bad)
    r = subprocess.run(
        [sys.executable, "-m", "s2s_admission", "validate", str(R1),
         "--profile", str(p)],
        cwd=str(ROOT / "admission-dist"),
        capture_output=True, text=True)
    assert r.returncode == 2
    assert "Traceback" not in r.stderr
    err = json.loads(r.stderr)
    assert err["error"] == "profile_inconsistent"
    assert err["affected_episode_indices"] == [0]


def test_cli_manifest_inconsistent_exit_2(tmp_path):
    bad = json.loads(PROFILE.read_text())
    bad["episodes"][0]["evidence"]["action_integrity"][
        "all_finite"] = False
    p = _write(tmp_path, "bad.json", bad)
    r = subprocess.run(
        [sys.executable, "-m", "s2s_admission", "manifest", str(R1),
         "--profile", str(p)],
        cwd=str(ROOT / "admission-dist"),
        capture_output=True, text=True)
    assert r.returncode == 2
    assert "Traceback" not in r.stderr


# ---------------------------------------------------------------------------
# Part B — strict requirements schema validation
# ---------------------------------------------------------------------------
def test_misspelled_requirement_key_rejected(tmp_path):
    """Audit Test B: camera_synch_required must not be silently ignored."""
    r = {"schema": "s2s.experiment_requirements.v1",
         "experiment_id": "audit_typo",
         "requires": {"verified_pair": True,
                      "camera_synch_required": True}}
    p = _write(tmp_path, "typo.json", r)
    with pytest.raises(RequirementsError) as ei:
        core.validate_dataset(core.load_profile(str(PROFILE)), str(p))
    paths = [e["path"] for e in ei.value.errors]
    assert "$.requires.camera_synch_required" in paths


def test_unknown_root_key_rejected(tmp_path):
    r = _req(totally_made_up=True)
    p = _write(tmp_path, "rootkey.json", r)
    with pytest.raises(RequirementsError) as ei:
        validate_requirements(r)
    assert any(e["path"] == "$.totally_made_up"
               for e in ei.value.errors)


def test_unknown_nested_key_rejected():
    r = _req()
    r["requires"]["made_up_nested"] = 1
    with pytest.raises(RequirementsError) as ei:
        validate_requirements(r)
    assert any("made_up_nested" in e["path"] for e in ei.value.errors)


def test_string_false_rejected_as_boolean():
    r = _req()
    r["requires"]["verified_pair"] = "false"
    with pytest.raises(RequirementsError) as ei:
        validate_requirements(r)
    assert any(e["path"] == "$.requires.verified_pair"
               and e["expected"] == "boolean"
               for e in ei.value.errors)


def test_invalid_numeric_types_rejected():
    r = _req()
    r["requires"]["min_steps"] = "fifty"
    with pytest.raises(RequirementsError):
        validate_requirements(r)
    r2 = _req()
    r2["requires"]["action_dim"] = "8"
    with pytest.raises(RequirementsError):
        validate_requirements(r2)
    r3 = _req()
    r3["requires"]["action_dim"] = True   # bool is not an integer
    with pytest.raises(RequirementsError):
        validate_requirements(r3)


def test_unsupported_conditional_policy_rejected():
    for bad in ("REJECT", "reject_all", "bogus_policy", 1, None):
        r = _req(conditional_policy=bad)
        with pytest.raises(RequirementsError):
            validate_requirements(r)


def test_unsupported_modalities_rejected():
    for bad in (["lidar"], ["STATE_ACTION"], ["state_action", 3],
                "camera"):
        r = _req()
        r["requires"]["modalities"] = bad
        with pytest.raises(RequirementsError):
            validate_requirements(r)


def test_incorrect_schema_identifier_rejected():
    for bad in ("bogus.schema.v9", "s2s.experiment_requirements.v2",
                123):
        r = _req(schema=bad)
        with pytest.raises(RequirementsError):
            validate_requirements(r)
    r = _req()
    del r["schema"]
    with pytest.raises(RequirementsError):
        validate_requirements(r)


def test_malformed_requirement_structures_clean_errors():
    for bad_doc in ("state_action_only", None, [1, 2],
                    _req(requires="state_action_only"),
                    _req(requires=None),
                    _req(forbidden_restrictions="STALE"),
                    _req(acknowledge_conditional="yes")):
        with pytest.raises(RequirementsError):
            validate_requirements(bad_doc)


def test_cli_invalid_requirements_exit_2_no_traceback(tmp_path):
    r = _req()
    r["requires"]["camera_synch_required"] = True
    p = _write(tmp_path, "typo.json", r)
    res = subprocess.run(
        [sys.executable, "-m", "s2s_admission", "validate", str(p),
         "--profile", str(PROFILE)],
        cwd=str(ROOT / "admission-dist"),
        capture_output=True, text=True)
    assert res.returncode == 2
    assert "Traceback" not in res.stderr
    err = json.loads(res.stderr)
    assert err["error"] == "requirements_invalid"
    assert err["errors"][0]["path"].startswith("$.requires.")


def test_valid_requirements_still_pass(profile):
    for req in (R1, R2, R3):
        val = core.validate_dataset(profile, str(req))
        assert val["n_episodes"] == 6


# ---------------------------------------------------------------------------
# Part C — fabricated validation data cannot produce accepted manifests
# ---------------------------------------------------------------------------
def _fabricated_manifest(profile, tmp_path):
    """Reproduce the audit fabrication: all-ADMISSIBLE decisions with a
    valid self-hash, built from a real manifest then mutated."""
    m = core.build_manifest(profile, str(R1))
    for e in m["episodes"]:
        e["admission"] = "ADMISSIBLE"
        e["conditional_acknowledged"] = False
    m["counts"] = {"ADMISSIBLE": m["n_episodes"]}
    m["n_admitted"] = m["n_episodes"]
    m["admitted_episode_indices"] = sorted(
        e["episode_index"] for e in m["episodes"])
    m["manifest_sha256"] = core.sha256_obj(
        {k: v for k, v in m.items() if k != "manifest_sha256"})
    p = tmp_path / "fabricated.json"
    p.write_text(json.dumps(m))
    return p


def test_fabricated_manifest_fails_semantic_verification(
        profile, tmp_path):
    mp = _fabricated_manifest(profile, tmp_path)
    rep = core.verify_manifest(str(mp), profile,
                               requirements_path=str(R1))
    assert rep["integrity_passed"] is True   # hashes still consistent
    assert rep["decisions_verified"] is False
    assert rep["all_passed"] is False
    assert rep["semantic"]["performed"] is True
    assert rep["semantic"]["mismatches"]


def test_verify_without_requirements_never_reports_success(
        profile, tmp_path):
    m = core.build_manifest(profile, str(R1))
    mp = _write(tmp_path, "man.json", m)
    # point the recorded requirements path at something unreadable
    m2 = dict(m)
    m2["requirements"] = dict(m["requirements"],
                              path="/nonexistent/req.json")
    m2["manifest_sha256"] = core.sha256_obj(
        {k: v for k, v in m2.items() if k != "manifest_sha256"})
    mp2 = _write(tmp_path, "man2.json", m2)
    rep = core.verify_manifest(str(mp2), profile)
    assert rep["all_passed"] is False
    assert rep["semantic"]["performed"] is False
    assert rep["decisions_verified"] is False


def test_manifest_no_validation_file_option():
    """--validation-file was removed in 0.1.1."""
    res = subprocess.run(
        [sys.executable, "-m", "s2s_admission", "manifest",
         "--profile", "synthetic", "--validation-file", "x.json"],
        cwd=str(ROOT / "admission-dist"),
        capture_output=True, text=True)
    assert res.returncode != 0
    assert "unrecognized arguments" in res.stderr


# ---------------------------------------------------------------------------
# Part D — decision correctness under verification
# ---------------------------------------------------------------------------
def test_valid_manifest_passes_full_verification(profile, tmp_path):
    m = core.build_manifest(profile, str(R1))
    mp = _write(tmp_path, "man.json", m)
    rep = core.verify_manifest(str(mp), profile,
                               requirements_path=str(R1))
    assert rep["integrity_passed"] is True
    assert rep["decisions_verified"] is True
    assert rep["all_passed"] is True
    assert rep["semantic"]["requirements_identity_match"] is True


def test_changed_decision_fails_verification(profile, tmp_path):
    m = core.build_manifest(profile, str(R1))
    m["episodes"][0]["admission"] = "INADMISSIBLE"
    m["manifest_sha256"] = core.sha256_obj(
        {k: v for k, v in m.items() if k != "manifest_sha256"})
    mp = _write(tmp_path, "man.json", m)
    rep = core.verify_manifest(str(mp), profile,
                               requirements_path=str(R1))
    assert rep["all_passed"] is False
    assert rep["semantic"]["mismatches"]


def test_changed_requirements_fails_verification(profile, tmp_path):
    m = core.build_manifest(profile, str(R1))
    mp = _write(tmp_path, "man.json", m)
    # verify against a DIFFERENT requirements document (r3)
    rep = core.verify_manifest(str(mp), profile,
                               requirements_path=str(R3))
    assert rep["all_passed"] is False
    assert rep["semantic"]["requirements_identity_match"] is False


def test_inadmissible_not_admitted_by_permissive_r(profile, tmp_path):
    permissive = _req()
    permissive["requires"] = {}
    permissive["acknowledge_conditional"] = True
    p = _write(tmp_path, "permissive.json", permissive)
    val = core.validate_dataset(profile, str(p))
    for d in val["decisions"]:
        if d["stage1_verdict"] == "INADMISSIBLE":
            assert d["admission"] == "INADMISSIBLE"


def test_conditional_restrictions_preserved(profile, tmp_path):
    m = core.build_manifest(profile, str(R1))
    cond = [e for e in m["episodes"]
            if e["admission"] == "CONDITIONAL"]
    assert cond
    for e in cond:
        assert e["restrictions"]
        assert e["conditional_acknowledged"] is True
    mp = _write(tmp_path, "man.json", m)
    rep = core.verify_manifest(str(mp), profile,
                               requirements_path=str(R1))
    assert rep["checks"]["conditional_all_have_restrictions"]
    assert rep["checks"]["conditional_all_acknowledged"]
