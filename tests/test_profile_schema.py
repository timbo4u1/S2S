"""Typed profile/evidence schema hardening tests — closes residual
findings R1/R2 from the independent 0.1.1 re-audit
(Milestone 8.2.6.2.5). Synthetic fixtures only; mutates the bundled
demo profile."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "admission-dist"))

from s2s_admission import core  # noqa: E402
from s2s_admission.profile_schema import (  # noqa: E402
    ProfileValidationError, validate_profile)

PKG = ROOT / "admission-dist/s2s_admission/profiles/synthetic_profile"
PROFILE = PKG / "profile.json"
REQ = PKG / "requirements"
R1 = REQ / "r1_unit_agnostic.json"
R2 = REQ / "r2_synchronized_camera.json"


@pytest.fixture(scope="module")
def profile():
    return core.load_profile(str(PROFILE))


def _mutated(tmp_path, name, fn):
    bad = json.loads(PROFILE.read_text())
    fn(bad)
    p = tmp_path / name
    p.write_text(json.dumps(bad))
    return p


def _ep0(bad):
    return bad["episodes"][0]


def _ev0(bad):
    return _ep0(bad)["evidence"]


def _act0(bad):
    return _ev0(bad)["action_integrity"]


def _prov0(bad):
    return _ev0(bad)["provenance"]


def _assert_profile_invalid(fn, tmp_path, name="bad.json"):
    p = _mutated(tmp_path, name, fn)
    with pytest.raises(ProfileValidationError) as ei:
        core.load_profile(str(p))
    assert ei.value.to_dict()["error"] == "profile_invalid"
    assert all({"path", "expected", "actual", "code", "message"}
               <= set(e) for e in ei.value.errors)
    return ei.value


def _cli_validate(profile_path, req=str(R1)):
    return subprocess.run(
        [sys.executable, "-m", "s2s_admission", "validate", req,
         "--profile", str(profile_path)],
        cwd=str(ROOT / "admission-dist"),
        capture_output=True, text=True)


# ---------------------------------------------------------------------------
# golden: bundled valid profile unchanged
# ---------------------------------------------------------------------------
def test_bundled_profile_golden(profile):
    val = core.validate_dataset(profile, str(R1))
    assert val["counts"] == {"ADMISSIBLE": 2, "CONDITIONAL": 2,
                             "INADMISSIBLE": 2}
    assert profile["_profile_warnings"] == []


def test_unknown_extension_fields_warn_not_reject(tmp_path):
    p = _mutated(tmp_path, "ext.json", lambda b: (
        b.update({"adapter_specific_meta": {"foo": 1}}),
        _ep0(b).update({"vendor_field": "x"}),
        _ev0(b).update({"custom_section_note": "y"}),
        _act0(b).update({"vendor_dim_note": "z"}),
    ))
    prof = core.load_profile(str(p))
    assert prof["adapter_specific_meta"] == {"foo": 1}
    paths = {w["path"] for w in prof["_profile_warnings"]}
    assert "$" in paths
    assert any("episodes[0]" in p for p in paths)
    val = core.validate_dataset(prof, str(R1))
    assert val["counts"]["ADMISSIBLE"] == 2


def test_internal_underscore_keys_not_warned(profile):
    validate_profile(profile)  # re-validation keeps warnings clean
    assert profile["_profile_warnings"] == []


# ---------------------------------------------------------------------------
# root / episode identity types
# ---------------------------------------------------------------------------
def test_profile_root_must_be_object(tmp_path):
    for name, content in (
            ("s.json", '"state_action_only"'),
            ("n.json", "null"),
            ("a.json", "[1,2]"),
            ("m.json", "{not json")):
        p = tmp_path / name
        p.write_text(content)
        r = _cli_validate(p)
        assert r.returncode == 2, name
        assert "Traceback" not in r.stderr
        err = json.loads(r.stderr)
        assert err["error"] in ("profile_invalid", "invalid_input")


def test_dataset_id_types(tmp_path):
    for bad in (5, None, "", [], {}):
        _assert_profile_invalid(lambda b, v=bad: b.update(
            dataset_id=v), tmp_path, f"ds_{type(bad).__name__}.json")


def test_episode_index_types_and_duplicates(tmp_path):
    for bad in ("0", 0.0, True, None, [0]):
        _assert_profile_invalid(
            lambda b, v=bad: _ep0(b).update(episode_index=v),
            tmp_path, f"idx_{type(bad).__name__}.json")
    # string "0" on ep1 must NOT collide-check-pass as duplicate of 0
    _assert_profile_invalid(
        lambda b: _ep0(b).update(episode_index="0"),
        tmp_path, "idx_str_zero.json")
    # genuine duplicate ints still rejected
    _assert_profile_invalid(
        lambda b: b["episodes"][1].update(episode_index=0),
        tmp_path, "idx_dup.json")


def test_episode_required_keys_and_types(tmp_path):
    for key in ("episode_index", "record_id", "source_ref",
                "evidence", "eligibility", "selection_preference"):
        _assert_profile_invalid(lambda b, k=key: _ep0(b).pop(k),
                                tmp_path, f"miss_{key}.json")
    _assert_profile_invalid(lambda b: _ep0(b).update(record_id=""),
                            tmp_path, "rid_empty.json")
    _assert_profile_invalid(lambda b: _ep0(b).update(record_id=7),
                            tmp_path, "rid_int.json")
    _assert_profile_invalid(lambda b: _ep0(b).update(n_steps="120"),
                            tmp_path, "nsteps_str.json")
    _assert_profile_invalid(lambda b: _ep0(b).update(n_steps=True),
                            tmp_path, "nsteps_bool.json")
    core.load_profile(str(_mutated(
        tmp_path, "nsteps_null.json",
        lambda b: _ep0(b).update(n_steps=None))))  # null allowed


def test_episode_must_be_object(tmp_path):
    _assert_profile_invalid(lambda b: b.update(episodes=["x"]),
                            tmp_path, "ep_str.json")
    _assert_profile_invalid(lambda b: b.update(episodes=[None]),
                            tmp_path, "ep_null.json")


def test_content_path_hash_pairing(tmp_path):
    _assert_profile_invalid(
        lambda b: _ep0(b).pop("content_sha256"), tmp_path,
        "cp_only.json")
    _assert_profile_invalid(
        lambda b: _ep0(b).pop("content_path"), tmp_path,
        "cs_only.json")
    _assert_profile_invalid(
        lambda b: _ep0(b).update(content_sha256="xyz"), tmp_path,
        "cs_bad.json")
    _assert_profile_invalid(
        lambda b: _ep0(b).update(content_sha256="0" * 63), tmp_path,
        "cs_short.json")
    _assert_profile_invalid(
        lambda b: _ep0(b).update(content_path=42), tmp_path,
        "cp_int.json")


# ---------------------------------------------------------------------------
# eligibility
# ---------------------------------------------------------------------------
def test_eligibility_contract(tmp_path):
    _assert_profile_invalid(lambda b: _ep0(b).update(eligibility="x"),
                            tmp_path, "elig_str.json")
    for bad in ("MAYBE", "admissible", None, 3):
        _assert_profile_invalid(
            lambda b, v=bad: _ep0(b)["eligibility"].update(verdict=v),
            tmp_path, f"verdict_{type(bad).__name__}.json")
    _assert_profile_invalid(
        lambda b: _ep0(b)["eligibility"].pop("verdict"),
        tmp_path, "verdict_missing.json")
    _assert_profile_invalid(
        lambda b: _ep0(b)["eligibility"].update(restrictions="STALE"),
        tmp_path, "restr_str.json")
    _assert_profile_invalid(
        lambda b: _ep0(b)["eligibility"].update(reasons=5),
        tmp_path, "reasons_int.json")
    _assert_profile_invalid(
        lambda b: _ep0(b)["eligibility"].update(
            restrictions=["OK", 3]), tmp_path, "restr_mixed.json")
    # missing reasons/restrictions is safe: treated as empty
    p = _mutated(tmp_path, "no_restr.json", lambda b: (
        _ep0(b)["eligibility"].pop("restrictions"),
        _ep0(b)["eligibility"].pop("reasons")))
    prof = core.load_profile(str(p))
    d = core.validate_episode(prof["episodes"][0],
                              {"requires": {}}, "0" * 64)
    assert d["restrictions"] == []


# ---------------------------------------------------------------------------
# evidence sections
# ---------------------------------------------------------------------------
def test_evidence_section_types(tmp_path):
    _assert_profile_invalid(lambda b: _ev0(b).update(evidence_schema=1),
                            tmp_path, "schema_int.json")
    _assert_profile_invalid(
        lambda b: _ev0(b).update(evidence_schema="bogus.v9"),
        tmp_path, "schema_bad.json")
    for s in ("provenance", "action_integrity",
              "observation_integrity", "temporal", "metadata"):
        _assert_profile_invalid(lambda b, k=s: _ev0(b).pop(k),
                                tmp_path, f"miss_{s}.json")
        _assert_profile_invalid(lambda b, k=s: _ev0(b).update({k: "x"}),
                                tmp_path, f"{s}_str.json")
    _assert_profile_invalid(lambda b: _ep0(b).update(evidence="x"),
                            tmp_path, "evidence_str.json")
    _assert_profile_invalid(lambda b: _ep0(b).pop("evidence"),
                            tmp_path, "evidence_missing.json")


def test_provenance_field_types(tmp_path):
    _assert_profile_invalid(lambda b: _prov0(b).pop("verified_pair"),
                            tmp_path, "vp_missing.json")
    for bad in ("false", "true", 0, 1, None):
        _assert_profile_invalid(
            lambda b, v=bad: _prov0(b).update(verified_pair=v),
            tmp_path, f"vp_{type(bad).__name__}.json")
    for bad in ("120", True, 1.5):
        _assert_profile_invalid(
            lambda b, v=bad: _prov0(b).update(n_steps=v),
            tmp_path, f"ns_{type(bad).__name__}.json")
    core.load_profile(str(_mutated(
        tmp_path, "ns_null.json",
        lambda b: _prov0(b).update(n_steps=None))))
    _assert_profile_invalid(
        lambda b: _prov0(b).update(n_steps_rlds="x"),
        tmp_path, "nsrlds_str.json")
    _assert_profile_invalid(
        lambda b: _prov0(b).update(dataset_record_id=9),
        tmp_path, "drid_int.json")


def test_action_integrity_field_types(tmp_path):
    _assert_profile_invalid(lambda b: _act0(b).pop("all_finite"),
                            tmp_path, "af_missing.json")
    for bad in ("false", 0, None, 1):
        _assert_profile_invalid(
            lambda b, v=bad: _act0(b).update(all_finite=v),
            tmp_path, f"af_{type(bad).__name__}.json")
    _assert_profile_invalid(lambda b: _act0(b).pop("dim"),
                            tmp_path, "dim_missing.json")
    for bad in ("8", True, 8.0, False):
        _assert_profile_invalid(
            lambda b, v=bad: _act0(b).update(dim=v),
            tmp_path, f"dim_{type(bad).__name__}.json")
    core.load_profile(str(_mutated(
        tmp_path, "dim_null.json",
        lambda b: _act0(b).update(dim=None))))
    _assert_profile_invalid(lambda b: _act0(b).update(units=8),
                            tmp_path, "units_int.json")
    _assert_profile_invalid(
        lambda b: _act0(b).update(reference_frame=["x"]),
        tmp_path, "frame_list.json")


def test_observation_temporal_metadata_types(tmp_path):
    _assert_profile_invalid(
        lambda b: _ev0(b)["observation_integrity"].update(
            all_finite="yes"), tmp_path, "obsaf_str.json")
    for bad in (5, True):
        _assert_profile_invalid(
            lambda b, v=bad: _ev0(b)["temporal"].update(camera_sync=v),
            tmp_path, f"cam_{type(bad).__name__}.json")
        _assert_profile_invalid(
            lambda b, v=bad: _ev0(b)["temporal"].update(
                images_in_bc_pipeline=v), tmp_path,
            f"img_{type(bad).__name__}.json")
    _assert_profile_invalid(
        lambda b: _ev0(b)["metadata"].update(embodiment=3),
        tmp_path, "emb_int.json")


# ---------------------------------------------------------------------------
# selection_preference — optional key, no KeyError
# ---------------------------------------------------------------------------
def test_selection_preference_contract(tmp_path):
    _assert_profile_invalid(
        lambda b: _ep0(b).update(selection_preference="x"),
        tmp_path, "sel_str.json")
    _assert_profile_invalid(
        lambda b: _ep0(b).update(selection_preference=None),
        tmp_path, "sel_null.json")
    _assert_profile_invalid(
        lambda b: _ep0(b)["selection_preference"].update(key="abc"),
        tmp_path, "sel_key_str.json")
    # key absent / null / empty all supported
    for name, mutate in (
            ("sel_nokey.json", lambda b: _ep0(b)[
                "selection_preference"].pop("key")),
            ("sel_nullkey.json", lambda b: _ep0(b)[
                "selection_preference"].update(key=None)),
            ("sel_empty.json", lambda b: _ep0(b)[
                "selection_preference"].update(key=[]))):
        p = _mutated(tmp_path, name, mutate)
        prof = core.load_profile(str(p))
        assess = core.assess_profile(prof)
        assert assess["episodes"][0]["selection_preference_key"] is None \
            or assess["episodes"][0]["selection_preference_key"] == []
        m = core.build_manifest(prof, str(R1))
        assert m["episodes"][0]["selection_preference_key"] in (
            None, [])


# ---------------------------------------------------------------------------
# R1 — consistency gate cannot be evaded by missing/typed-confused
# evidence (all cases now rejected at schema level)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("field,value", [
    ("all_finite", "MISSING"), ("all_finite", "false"),
    ("all_finite", 0), ("all_finite", None),
])
def test_r1_all_finite_gate(tmp_path, field, value):
    def mut(b):
        if value == "MISSING":
            _act0(b).pop("all_finite")
        else:
            _act0(b)[field] = value if value != "false" else "false"
    # for eligible verdict ep0 the profile must remain schema-valid
    # except for the tested defect; assert rejection either way
    p = _mutated(tmp_path, "r1af.json", mut)
    r = _cli_validate(p)
    assert r.returncode == 2
    assert "Traceback" not in r.stderr
    err = json.loads(r.stderr)
    assert err["error"] in ("profile_invalid", "profile_inconsistent")


@pytest.mark.parametrize("value", ["MISSING", "false", 0, None])
def test_r1_verified_pair_gate(tmp_path, value):
    def mut(b):
        if value == "MISSING":
            _prov0(b).pop("verified_pair")
        else:
            _prov0(b)["verified_pair"] = value
    p = _mutated(tmp_path, "r1vp.json", mut)
    r = _cli_validate(p)
    assert r.returncode == 2
    assert "Traceback" not in r.stderr


def test_r1_dim_type_confusion(tmp_path):
    for bad in ("8", True):
        p = _mutated(tmp_path, f"r1dim_{type(bad).__name__}.json",
                     lambda b, v=bad: _act0(b).update(dim=v))
        r = _cli_validate(p)
        assert r.returncode == 2
        assert "Traceback" not in r.stderr


# ---------------------------------------------------------------------------
# absent evidence must not silently satisfy explicit requirements
# ---------------------------------------------------------------------------
def _profile_without(tmp_path, name, mutate):
    return core.load_profile(str(_mutated(tmp_path, name, mutate)))


def _all_prov(b):
    return [e["evidence"]["provenance"] for e in b["episodes"]]


def _all_act(b):
    return [e["evidence"]["action_integrity"] for e in b["episodes"]]


def _all_ev(b):
    return [e["evidence"] for e in b["episodes"]]


def test_min_steps_unestablished_blocks(tmp_path):
    prof = _profile_without(tmp_path, "ns_null.json", lambda b: [
        p.update(n_steps=None) for p in _all_prov(b)])
    # n_steps null + no fallback -> min_steps cannot be established
    r = json.loads(R1.read_text())
    r["requires"] = {"min_steps": 50}
    rp = tmp_path / "req_min.json"
    rp.write_text(json.dumps(r))
    val = core.validate_dataset(prof, str(rp))
    for d in val["decisions"]:
        if d["stage1_verdict"] != "INADMISSIBLE":
            assert d["admission"] == "BLOCKED_NOT_ESTABLISHED"
            assert "min_steps_not_established" in d["reasons"]


def test_action_dim_unestablished_blocks(tmp_path):
    """dim=null is schema-valid (unknown) but an *eligible* verdict
    with unestablished dim is a consistency mismatch — refused, not
    silently admitted."""
    from s2s_admission.core import ProfileInconsistentError
    prof = _profile_without(tmp_path, "dim_null.json",
                            lambda b: [a.update(dim=None)
                                       for a in _all_act(b)])
    r = json.loads(R1.read_text())
    r["requires"] = {"action_dim": 8}
    rp = tmp_path / "req_dim.json"
    rp.write_text(json.dumps(r))
    with pytest.raises(ProfileInconsistentError):
        core.validate_dataset(prof, str(rp))


def test_optional_evidence_absent_blocks(tmp_path):
    """Deleting optional evidence fields keeps the profile valid but
    explicit requirements must yield BLOCKED, not silent PASS."""
    def strip(b):
        for a in _all_act(b):
            a.pop("units", None)
            a.pop("reference_frame", None)
        for ev in _all_ev(b):
            ev["temporal"].pop("rlds_timestamps", None)
            ev["temporal"].pop("camera_sync", None)
            ev["temporal"].pop("images_in_bc_pipeline", None)
            ev["metadata"].pop("embodiment", None)
    prof = _profile_without(tmp_path, "stripped.json", strip)
    r = json.loads(R1.read_text())
    r["requires"] = {
        "units_required": True, "frame_required": True,
        "timestamps_required": True, "camera_sync_required": True,
        "embodiment_required": True, "modalities": ["camera"]}
    rp = tmp_path / "req_all.json"
    rp.write_text(json.dumps(r))
    val = core.validate_dataset(prof, str(rp))
    for d in val["decisions"]:
        if d["stage1_verdict"] == "INADMISSIBLE":
            continue
        assert d["admission"] == "BLOCKED_NOT_ESTABLISHED"
        assert len(d["reasons"]) >= 5


def test_established_values_still_evaluate(tmp_path):
    """Golden: real UNKNOWN/ABSENT strings still produce the same
    BLOCKED reasons as before (semantics preserved)."""
    val = core.validate_dataset(core.load_profile(str(PROFILE)),
                                str(R2))
    assert val["counts"] == {"BLOCKED_NOT_ESTABLISHED": 4,
                             "INADMISSIBLE": 2}


# ---------------------------------------------------------------------------
# CLI: structured errors, no tracebacks, direct-API parity
# ---------------------------------------------------------------------------
def test_cli_profile_invalid_exit_2_structured(tmp_path):
    p = _mutated(tmp_path, "bad.json",
                 lambda b: _act0(b).update(all_finite="false"))
    r = _cli_validate(p)
    assert r.returncode == 2
    assert "Traceback" not in r.stderr
    err = json.loads(r.stderr)
    assert err["error"] == "profile_invalid"
    assert err["errors"][0]["path"].endswith("all_finite")


def test_cli_assess_and_manifest_also_validate(tmp_path):
    p = _mutated(tmp_path, "bad.json",
                 lambda b: _prov0(b).update(verified_pair="yes"))
    for cmd in (["assess"], ["manifest", str(R1)],
                ["inspect"]):
        args = [sys.executable, "-m", "s2s_admission"] + cmd + \
            ["--profile", str(p)]
        if cmd[0] in ("manifest", "inspect") and cmd[0] == "manifest":
            pass
        r = subprocess.run(args, cwd=str(ROOT / "admission-dist"),
                           capture_output=True, text=True)
        assert r.returncode == 2, cmd
        assert "Traceback" not in r.stderr


def test_direct_api_validate_dataset_rejects_malformed(tmp_path):
    """validate_dataset on a raw (non-load_profile) dict still
    validates — no bypass."""
    bad = json.loads(PROFILE.read_text())
    bad["episodes"][0]["evidence"]["provenance"]["verified_pair"] = "x"
    with pytest.raises(ProfileValidationError):
        core.validate_dataset(bad, str(R1))
    with pytest.raises(ProfileValidationError):
        core.assess_profile(bad)
    with pytest.raises(ProfileValidationError):
        core.inspect_profile(bad)
    with pytest.raises(ProfileValidationError):
        core.build_manifest(bad, str(R1))


def test_verify_manifest_with_invalid_profile(tmp_path):
    m = core.build_manifest(core.load_profile(str(PROFILE)), str(R1))
    mp = tmp_path / "man.json"
    mp.write_text(json.dumps(m))
    bad = json.loads(PROFILE.read_text())
    bad["episodes"][0]["evidence"]["provenance"]["verified_pair"] = "x"
    rep = core.verify_manifest(str(mp), bad,
                               requirements_path=str(R1))
    assert rep["all_passed"] is False
    assert rep["checks"]["profile_schema_valid"] is False
    assert rep["semantic"]["performed"] is False
