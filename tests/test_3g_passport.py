"""Tests for Milestone 3G.1 — Evidence Passport schema, verdicts, views.

Real-data tests skip cleanly when ~/S2S_data/pamap2 is absent.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.cross_embodiment.milestone_3g import (dimensions, pamap2,
                                                     passport, spec,
                                                     verdicts, views)

DATA_DIR = pamap2.resolve_data_dir()
HAVE_DATA = bool(list(DATA_DIR.glob("subject*.dat"))) if DATA_DIR.is_dir() \
    else False


# ---------- synthetic helpers ----------

def _dims(status="PASS"):
    return {d: {"status": status, "details": {}} for d in spec.DIMENSIONS}


def _engine_result(fail=(), not_assessed=("newton_second_law",),
                   low_conf=()):
    statuses = {f"law{i}": "PASS" for i in range(10)}
    for f in fail:
        statuses[f] = "FAIL"
    for k in not_assessed:
        statuses[k] = "NOT_ASSESSED"
    details = {}
    for k in statuses:
        conf = 30 if k in low_conf else 80
        details[k] = {"confidence": conf}
    return {"law_statuses": statuses, "law_details": details,
            "tier": "SILVER", "physical_law_score": 70,
            "assessment_status": "PARTIAL"}


# ---------- passport schema ----------

def test_passport_base_has_six_dimensions_and_required_keys():
    class FakeSD:
        subject_id = "subject999"
        path = "/tmp/x.dat"
        sha256 = "0" * 64
        timestamps_s = np.arange(1000) * 0.01
        n_rows_valid = 1000
        n_rows_dropped_malformed = 0
    p = passport.base_passport("seg1", FakeSD(), "hand", 0, 256, 0)
    for key in ("passport_version", "segment_id", "scope", "segment",
                "source", "embodiment", "modalities", "engine",
                "dimensions", "use_case_verdicts", "reason_codes",
                "limitations"):
        assert key in p
    assert p["passport_version"] == spec.SPEC_VERSION
    assert set(spec.DEVICES) == {"hand", "chest", "ankle"}
    # modalities preserve distinctions and provenance
    assert p["modalities"]["accel"]["units"] == "m/s^2"
    assert p["modalities"]["gyro"]["units"] == "rad/s"
    assert p["modalities"]["mag"]["used"] is False


def test_passport_serialization_deterministic():
    class FakeSD:
        subject_id = "s"
        path = "/tmp/x"
        sha256 = "a" * 64
        timestamps_s = np.zeros(10)
        n_rows_valid = 10
        n_rows_dropped_malformed = 0
    p = passport.base_passport("seg", FakeSD(), "ankle", 0, 5, 0)
    p["dimensions"]["provenance"] = {"status": "PASS"}
    a = passport.to_jsonl(p)
    b = passport.to_jsonl(p)
    assert a == b
    json.loads(a)  # valid JSON


# ---------- dimension logic ----------

def test_dim_physical_nan_is_not_assessed_not_rejected():
    d = dimensions.dim_physical(None, nan_in_window=True)
    assert d["status"] == "NOT_ASSESSED"
    assert d["details"]["reason"] == "INVALID_INPUT_PRESENT"


def test_dim_physical_fail_is_rejected():
    d = dimensions.dim_physical(_engine_result(fail=["jerk_bounds"]), False)
    assert d["status"] == "REJECTED"
    assert "jerk_bounds" in d["details"]["laws_failed"]


def test_dim_physical_all_pass_is_pass():
    d = dimensions.dim_physical(_engine_result(fail=()), False)
    assert d["status"] == "PASS"


def test_dim_physical_no_assessed_is_not_assessed():
    res = _engine_result()
    res["law_statuses"] = {k: "NOT_ASSESSED" for k in res["law_statuses"]}
    res["law_details"] = {}
    d = dimensions.dim_physical(res, False)
    assert d["status"] == "NOT_ASSESSED"


def test_dim_physical_low_confidence_warns():
    d = dimensions.dim_physical(
        _engine_result(low_conf=["law3"]), False)
    assert d["status"] == "WARNING"
    assert "law3" in d["details"]["low_confidence_passes"]


def test_dim_semantic_label_states():
    assert dimensions.dim_semantic(
        {"activity_id": 0, "activity_purity": 1.0,
         "n_distinct_activity_ids": 1})["status"] == "NOT_ASSESSED"
    d = dimensions.dim_semantic(
        {"activity_id": 4, "activity_purity": 0.9,
         "n_distinct_activity_ids": 1})
    assert d["status"] == "WARNING"
    assert d["details"]["activity_name_mapped"] == "walking"


# ---------- verdicts ----------

def test_verdict_admissible_all_mandatory_pass():
    uc = "inertial_movement_pretraining"
    r = verdicts.evaluate_use_case(uc, _dims("PASS"), "human_wearable")
    assert r["verdict"] == "ADMISSIBLE"
    assert r["reason_codes"][-1] == f"UC:{uc}:ADMISSIBLE"


def test_verdict_conditional_on_warning():
    dims = _dims("PASS")
    dims["physical_validity"]["status"] = "WARNING"
    r = verdicts.evaluate_use_case(
        "inertial_movement_pretraining", dims, "human_wearable")
    assert r["verdict"] == "CONDITIONAL"


def test_verdict_blocked_on_not_assessed():
    dims = _dims("PASS")
    dims["physical_validity"]["status"] = "NOT_ASSESSED"
    dims["physical_validity"]["details"]["reason"] = "INVALID_INPUT_PRESENT"
    r = verdicts.evaluate_use_case(
        "human_activity_learning", dims, "human_wearable")
    assert r["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    # NOT_ASSESSED is distinguishable from REJECTED
    dims["physical_validity"]["status"] = "REJECTED"
    r2 = verdicts.evaluate_use_case(
        "human_activity_learning", dims, "human_wearable")
    assert r2["verdict"] == "INADMISSIBLE"


def test_verdict_rejected_dominates_not_assessed():
    dims = _dims("PASS")
    dims["provenance"]["status"] = "REJECTED"
    dims["physical_validity"]["status"] = "NOT_ASSESSED"
    r = verdicts.evaluate_use_case(
        "inertial_movement_pretraining", dims, "human_wearable")
    assert r["verdict"] == "INADMISSIBLE"


def test_robot_use_cases_blocked_for_human_embodiment():
    for uc in ("robot_behavior_cloning", "contact_aware_manipulation"):
        r = verdicts.evaluate_use_case(uc, _dims("PASS"),
                                       "human_wearable")
        assert r["verdict"] == "BLOCKED_NOT_ESTABLISHED"
        assert any("EMBODIMENT_SCOPE_UNSUPPORTED" in c
                   for c in r["reason_codes"])


def test_optional_dimension_does_not_gate():
    dims = _dims("PASS")
    dims["semantic_observability"]["status"] = "NOT_ASSESSED"
    dims["compositional_evidence"]["status"] = "NOT_ASSESSED"
    r = verdicts.evaluate_use_case(
        "inertial_movement_pretraining", dims, "human_wearable")
    assert r["verdict"] == "ADMISSIBLE"


def test_no_global_verdict_exists():
    out = verdicts.evaluate_all(_dims("PASS"), "human_wearable")
    assert set(out) == set(spec.USE_CASES)
    assert all("verdict" in v for v in out.values())


# ---------- views ----------

def _fake_passport(sid, verdicts_map):
    return {"segment_id": sid,
            "scope": {"participant": "s1", "device": "hand"},
            "dimensions": {d: {"status": "PASS", "details": {}}
                           for d in spec.DIMENSIONS},
            "use_case_verdicts": {
                uc: {"verdict": verdicts_map.get(uc, "ADMISSIBLE"),
                     "reason_codes": ["X"]}
                for uc in spec.USE_CASES}}


def test_views_group_by_verdict_and_preserve_order():
    ps = [_fake_passport("a", {}), _fake_passport("b", {}),
          _fake_passport("c", {"human_activity_learning": "CONDITIONAL"})]
    doc = views.build_views(ps)
    v = doc["views"]["inertial_movement_pretraining"]
    assert v["ADMISSIBLE"] == ["a", "b", "c"]
    assert doc["views"]["human_activity_learning"]["CONDITIONAL"] == ["c"]


def test_summary_counts_and_retention():
    ps = [_fake_passport("a", {}), _fake_passport("b", {})]
    s = views.summarize(ps)
    assert s["n_segments"] == 2
    assert s["use_case_verdict_distribution"][
        "inertial_movement_pretraining"]["ADMISSIBLE"] == 2
    assert s["retention_fractions"]["inertial_movement_pretraining"][
        "ADMISSIBLE"] == 1.0


# ---------- real data ----------

@pytest.mark.skipif(not HAVE_DATA, reason="PAMAP2 data unavailable")
def test_subject_load_and_hash(tmp_path):
    f = pamap2.subject_files()[0]
    before = pamap2.file_sha256(f)
    sd = pamap2.load_subject(f)
    after = pamap2.file_sha256(f)
    assert before == after == sd.sha256  # raw source untouched
    assert sd.n_rows_valid > 1000
    assert set(sd.devices) == {"hand", "chest", "ankle"}
    for dev in sd.devices:
        assert sd.devices[dev]["acc16g"].shape[1] == 3
        assert sd.devices[dev]["gyro"].shape[1] == 3
    ta = sd.timestamp_audit
    assert ta["monotonic_nondecreasing"]
    assert ta["n_duplicate_or_reversal"] == 0


@pytest.mark.skipif(not HAVE_DATA, reason="PAMAP2 data unavailable")
def test_end_to_end_passport_on_small_subject(tmp_path):
    """Full pipeline on the smallest subject (subject109)."""
    files = pamap2.subject_files()
    small = min(files, key=lambda p: p.stat().st_size)
    sd = pamap2.load_subject(small)
    out = tmp_path / "passports.jsonl"
    out.touch()
    from experiments.cross_embodiment.milestone_3g import runner
    counts = runner.assess_subject(sd, out)
    assert counts["windows_total"] > 0
    assert counts["engine_runs"] + counts["nan_skipped"] == \
        counts["windows_total"]
    lines = out.read_text().strip().split("\n")
    assert len(lines) == counts["windows_total"]
    p = json.loads(lines[0])
    assert set(p["dimensions"]) == set(spec.DIMENSIONS)
    assert set(p["use_case_verdicts"]) == set(spec.USE_CASES)
    for uc, res in p["use_case_verdicts"].items():
        assert res["verdict"] in spec.USE_CASE_VERDICTS
    # robot use cases must be BLOCKED for human wearable evidence
    for uc in ("robot_behavior_cloning", "contact_aware_manipulation"):
        assert p["use_case_verdicts"][uc]["verdict"] == \
            "BLOCKED_NOT_ESTABLISHED"
    # every passport carries reason codes
    assert p["reason_codes"]
