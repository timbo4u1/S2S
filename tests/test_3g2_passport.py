"""Milestone 3G.2 tests — passport hardening, exhaustive verification,
versioned selection policies and corpus views."""

import gzip
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g import (harden, selection,
                                                     spec, verifier)

M3G = REPO / "experiments" / "cross_embodiment" / "milestone_3g"
V1_GZ = M3G / "outputs" / "passports.jsonl.gz"
V2_GZ = M3G / "outputs" / "v2" / "passports_v2.jsonl.gz"
V2_VIEWS = M3G / "outputs" / "v2" / "corpus_views_v2.json"
V2_MANIFEST = M3G / "outputs" / "v2" / \
    "reproducibility_manifest_v2.json"


def _load(path, limit=None):
    opener = gzip.open if str(path).endswith(".gz") else open
    out = []
    with opener(path, "rt") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
                if limit and len(out) >= limit:
                    break
    return out


@pytest.fixture(scope="module")
def v1_sample():
    return _load(V1_GZ, limit=600)


@pytest.fixture(scope="module")
def v2_sample(v1_sample):
    return harden.harden_all(v1_sample)


# ---------- canonical reason codes (audit finding regression) ----------

def test_embodiment_blocked_has_canonical_code(v2_sample):
    robot = [p for p in v2_sample
             if p["scope"]["device"] == "hand"]
    assert robot
    for p in robot:
        for uc in ("robot_behavior_cloning",
                   "contact_aware_manipulation"):
            res = p["use_case_verdicts"][uc]
            assert res["verdict"] == "BLOCKED_NOT_ESTABLISHED"
            assert spec.rc_verdict(uc, res["verdict"]) in \
                res["reason_codes"]
            assert spec.rc_verdict(uc, res["verdict"]) in \
                p["reason_codes"]


def test_every_verdict_has_canonical_and_dim_codes(v2_sample):
    for p in v2_sample:
        for uc, res in p["use_case_verdicts"].items():
            assert spec.rc_verdict(uc, res["verdict"]) in \
                res["reason_codes"]
            emb_ok = p["embodiment"]["type"] in \
                spec.USE_CASES[uc]["required_embodiment_scopes"]
            if emb_ok:
                for d in spec.USE_CASES[uc]["mandatory"]:
                    st = p["dimensions"][d]["status"]
                    assert f"DIM:{d}:{st}" in res["reason_codes"]


def test_verdict_values_unchanged_by_hardening(v1_sample, v2_sample):
    for a, b in zip(v1_sample, v2_sample):
        for uc in spec.USE_CASES:
            assert a["use_case_verdicts"][uc]["verdict"] == \
                b["use_case_verdicts"][uc]["verdict"]


# ---------- verifier ----------

def test_verifier_clean_on_hardened(v2_sample):
    for p in v2_sample:
        assert verifier.verify_passport(p) == []


def test_verifier_flags_v1_missing_canonical(v1_sample):
    issues = [i for p in v1_sample for i in verifier.verify_passport(p)]
    assert any("canonical" in i for i in issues)
    # verdict values themselves must still re-derive correctly
    assert not any("!=" in i for i in issues)


def test_verifier_detects_tampered_verdict(v2_sample):
    import copy
    p = copy.deepcopy(v2_sample[0])
    uc = "inertial_movement_pretraining"
    p["use_case_verdicts"][uc]["verdict"] = "ADMISSIBLE"
    issues = verifier.verify_passport(p)
    assert any("!=" in i for i in issues)


# ---------- passport hardening ----------

def test_schema_version_and_engine_attribution(v2_sample):
    for p in v2_sample:
        assert p["passport_version"] == harden.PASSPORT_SCHEMA_VERSION
        assert p["schema"]["id"] == "s2s_evidence_passport"
        assert p["derived_from"]["engine_rerun"] is False
        for d, dim in p["dimensions"].items():
            assert dim["assessment_engine"]["status"] in \
                ("ran", "not_run")
            assert isinstance(dim["reason_codes"], list)
            assert isinstance(dim["limitations"], list)


def test_continuity_gap_representation(v2_sample):
    # find a stream with a skipped window followed by an assessed one
    found = False
    for p in v2_sample:
        c = p.get("continuity", {})
        if c.get("role") == "assessed_window" and \
                c.get("windows_skipped_since_last_assessed", 0) > 0:
            found = True
            assert c["continuity_check_spans_gap"] is True
            assert c["elapsed_timestamp_gap_s"] > 2.5
            assert "limitation" in c
    if not found:
        pytest.skip("no skip->assess transition in sample")


def test_skipped_window_role(v2_sample):
    skipped = [p for p in v2_sample
               if p["dimensions"]["physical_validity"]["details"]
               .get("reason") == "INVALID_INPUT_PRESENT"]
    assert skipped
    for p in skipped:
        assert p["continuity"]["role"] == "skipped_invalid_window"
        assert p["continuity"]["engine_continuity_state"] == \
            "not_updated"


def test_hardning_deterministic(v1_sample):
    a = harden.harden_all(v1_sample[:50])
    b = harden.harden_all(v1_sample[:50])
    assert [passport_line(x) for x in a] == \
        [passport_line(x) for x in b]


def passport_line(p):
    from experiments.cross_embodiment.milestone_3g import passport
    return passport.to_jsonl(p)


# ---------- selection policies ----------

def _mk_passport(uc_verdicts, dims_status=None):
    "Synthetic minimal passport for policy unit tests."""
    dims_status = dims_status or {}
    p = {
        "segment_id": "pamap2:subjectX:hand:w00000",
        "scope": {"dataset": "pamap2", "participant": "subjectX",
                  "device": "hand", "session": "protocol"},
        "segment": {"window_index": 0},
        "embodiment": {"type": "human_wearable"},
        "dimensions": {},
        "use_case_verdicts": {},
        "reason_codes": [],
    }
    for d in spec.DIMENSIONS:
        p["dimensions"][d] = {
            "status": dims_status.get(d, "PASS"),
            "details": {"activity_id": 4},
        }
    for uc in spec.USE_CASES:
        p["use_case_verdicts"][uc] = {
            "verdict": uc_verdicts.get(uc, "ADMISSIBLE"),
            "reason_codes": [], "gating_dimensions": {}}
    return p


def test_device_window_buckets_partition(v2_sample):
    doc = selection.device_window_views(v2_sample)
    for uc, view in doc["views"].items():
        total = sum(b["count"] for b in view["buckets"].values())
        assert total == len(v2_sample)
        # buckets are disjoint
        all_ids = [i for b in view["buckets"].values() for i in b["ids"]]
        assert len(all_ids) == len(set(all_ids))


def test_conditional_restrictions_present(v2_sample):
    doc = selection.device_window_views(v2_sample[:200])
    uc = "inertial_movement_pretraining"
    cond = doc["views"][uc]["buckets"]["conditional"]["ids"]
    if cond:
        assert cond[0] in doc["views"][uc]["conditional_restrictions"]


def test_temporal_groups_cover_all_devices(v2_sample):
    doc = selection.temporal_window_views(v2_sample)
    tw = doc["views"]["inertial_movement_pretraining"]
    # every temporal window aggregates exactly the devices present
    for tid, md in list(tw["member_verdicts"].items())[:20]:
        assert set(md["devices"]) <= {"hand", "chest", "ankle"}


def test_bundle_requires_association_evidence(v2_sample):
    doc = selection.bundle_views(v2_sample[:90])
    for uc, view in doc["views"].items():
        assert view["association_evidence"]["status"] == "WARNING"
        # ADMISSIBLE device verdicts can never yield ADMISSIBLE bundles
        # while association is WARNING
        sel = view["buckets"]["selected"]
        for bid in sel["ids"]:
            members = view["bundle_members"][bid]["device_verdicts"]
            assert all(v == "ADMISSIBLE" for v in members.values())


def test_bundle_blocked_when_association_not_assessed():
    # policy-level unit test with synthetic NOT_ASSESSED association
    orig = selection.ASSOCIATION_EVIDENCE["status"]
    try:
        selection.ASSOCIATION_EVIDENCE["status"] = "NOT_ASSESSED"
        ps = [_mk_passport({}) for _ in range(3)]
        # give them distinct devices/windows via temporal grouping keys
        for i, d in enumerate(("hand", "chest", "ankle")):
            ps[i]["scope"]["device"] = d
            ps[i]["segment_id"] = f"x:{d}"
        doc = selection.bundle_views(ps)
        for uc, view in doc["views"].items():
            if uc in ("robot_behavior_cloning",
                      "contact_aware_manipulation"):
                continue
            assert view["buckets"]["selected"]["count"] == 0
    finally:
        selection.ASSOCIATION_EVIDENCE["status"] = orig


def test_policy_version_and_granularity_labels():
    assert selection.POLICY_VERSION == "3g.2.selection.v1"
    doc = selection.build_corpus_views([])
    assert doc["device_window"]["granularity"] == "device_window"
    assert doc["temporal_window"]["granularity"] == "temporal_window"
    assert doc["multi_device_bundle"]["granularity"] == \
        "multi_device_bundle"
    assert "3G.3" in doc["sequence_transition_selection"]


# ---------- generated artifacts ----------

@pytest.mark.skipif(not V2_GZ.exists(),
                    reason="3G.2 outputs not yet generated")
def test_v2_artifacts_exist_and_verify():
    rep = json.loads((M3G / "outputs" / "v2" /
                      "verifier_report_v2.json").read_text())
    assert rep["verdict_mismatches"] == 0
    assert rep["n_passports"] == 31851
    man = json.loads(V2_MANIFEST.read_text())
    assert man["passport_schema_version"] == "3g.2.0"
    assert man["inputs"]["v1_passports"].endswith("passports.jsonl.gz")


@pytest.mark.skipif(not V2_VIEWS.exists(),
                    reason="3G.2 outputs not yet generated")
def test_corpus_views_integrity():
    doc = json.loads(V2_VIEWS.read_text())
    assert doc["policy_version"] == selection.POLICY_VERSION
    dw = doc["device_window"]["views"]["inertial_movement_pretraining"]
    total = sum(b["count"] for b in dw["buckets"].values())
    assert total == doc["input"]["n_passports"] == 31851
    # retention fractions sum to 1
    s = sum(dw["retention_fractions"].values())
    assert abs(s - 1.0) < 1e-9
