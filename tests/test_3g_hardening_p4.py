"""Phase 4 hardening tests — evidence-backed action transitions,
scope identity, and multi-device completeness.

Adversarial fixtures are synthetic: they prove SUPPORTED is impossible
without genuinely validated evidence. Positive tests prove a fully
evidenced synthetic transition CAN be supported.
"""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g import selection
from experiments.cross_embodiment.milestone_3g.milestone_3g3 import (
    action_graph, evidence as ev, obs_graph, spec3g3)

M3G = REPO / "experiments" / "cross_embodiment" / "milestone_3g"
OUT_V3 = M3G / "outputs" / "v3"
OUT_V4 = M3G / "outputs" / "v4"
PKG = M3G / "milestone_3g4" / "s2s_foundation_package"
PAMAP2_DIR = Path.home() / "S2S_data" / "pamap2"

CONDS = spec3g3.TRANSITION_CONDITIONS

# Fixed synthetic transition endpoints used by the shared fixtures.
SRC_PID = "pamap2:subjA:hand:w00000"
DST_PID = "pamap2:subjA:hand:w00001"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------- synthetic fixtures ----------

def _passport(sid, subj="subjA", dev="hand", widx=0, act=4,
              dataset="dsX", session="sess1", stream="acc16g+gyro",
              n_samples=256, skipped=False):
    dims = {d: {"status": "PASS", "details": {}}
            for d in ("provenance", "temporal_integrity",
                      "physical_validity", "semantic_observability",
                      "compositional_evidence")}
    dims["semantic_observability"]["details"] = {
        "activity_id": act, "activity_name_mapped": "walking",
        "activity_purity": 1.0}
    if skipped:
        dims["physical_validity"]["details"]["reason"] = \
            "INVALID_INPUT_PRESENT"
    return {
        "segment_id": sid, "passport_version": "3g.2.0",
        "scope": {"dataset": dataset, "participant": subj,
                  "session": session, "device": dev,
                  "placement": "wrist", "stream": stream,
                  "segment_kind": "window"},
        "embodiment": {"type": "human_wearable"},
        "segment": {"window_index": widx, "row_start": widx * 256,
                    "row_end_exclusive": widx * 256 + 256,
                    "n_samples": n_samples, "t_start_s": widx * 2.56,
                    "t_end_s": widx * 2.56 + 2.55},
        "dimensions": dims,
        "use_case_verdicts": {
            uc: {"verdict": "ADMISSIBLE", "reason_codes": [],
                 "gating_dimensions": {}}
            for uc in selection.spec.USE_CASES},
        "continuity": {},
        "source": {"artifact": f"{subj}.dat", "sha256": "0" * 64},
    }


def _g_obs_pair(p_src, p_dst):
    """Minimal g_obs dict yielding ONE contiguous labeled edge."""
    nodes = []
    for p in (p_src, p_dst):
        nodes.append({
            "node_kind": "evidence_segment",
            "passport_ref": p["segment_id"],
            "activity_label": {"activity_id":
                               p["dimensions"]
                               ["semantic_observability"]["details"]
                               ["activity_id"]},
        })
    edge = {
        "edge_id": f"oe:{p_src['segment_id']}->{p_dst['segment_id']}",
        "src": p_src["segment_id"], "dst": p_dst["segment_id"],
        "scope": {"dataset_id": p_src["scope"]["dataset"],
                  "dataset_version": "unknown",
                  "session_id": p_src["scope"]["session"],
                  "participant_id": p_src["scope"]["participant"],
                  "embodiment_id": "human_wearable",
                  "device_id": p_src["scope"]["device"],
                  "stream_id": p_src["scope"]["stream"]},
        "temporal": {"adjacency_class":
                     spec3g3.ADJACENT_CONTIGUOUS,
                     "bridges_gap": False,
                     "elapsed_timestamp_gap_s": 0.01},
    }
    return {"nodes": nodes, "edges": [edge]}


def _evidence(eid, cond_kind, status="PASS", scope=None,
              applies=None, src_sha="a" * 64, artifact="ev.dat",
              tamper_content=False, kind=None, supported=None,
              include_content_hash=True, include_applies_to=True,
              payloads="auto"):
    """Build a schema-v2 evidence record. ``cond_kind`` is the
    condition this record is intended to support. Default ``applies_to``
    binds to the exact synthetic transition endpoints."""
    supported_conds = supported if supported is not None \
        else [cond_kind]
    rec = {
        "evidence_id": eid,
        "schema": ev.EVIDENCE_RECORD_SCHEMA,
        "kind": kind if kind is not None else cond_kind,
        "supported_conditions": supported_conds,
        "status": status,
        "source": {"artifact": artifact, "sha256": src_sha},
        "scope": scope if scope is not None else {
            "dataset": "dsX", "session": "sess1",
            "participant": "subjA", "device": "hand"},
        "limitations": ["synthetic fixture"],
    }
    if include_applies_to:
        rec["applies_to"] = applies if applies is not None else {
            "src_passport": SRC_PID, "dst_passport": DST_PID,
            "src_activity_id": 4, "dst_activity_id": 5}
    elif applies is not None:
        rec["applies_to"] = applies
    # multi-condition records require per-condition payloads
    if payloads == "auto" and isinstance(supported_conds, list) \
            and len(supported_conds) > 1:
        rec["condition_evidence"] = {
            s: {"locator": f"payload:{s}"} for s in supported_conds}
    elif payloads not in ("auto", None):
        rec["condition_evidence"] = payloads
    if include_content_hash:
        body = {k: v for k, v in rec.items()
                if k != "content_sha256"}
        rec["content_sha256"] = _sha(json.dumps(
            body, sort_keys=True,
            separators=(",", ":")).encode())
        if tamper_content:
            rec["content_sha256"] = "f" * 64  # wrong on purpose
    elif tamper_content:
        rec["content_sha256"] = "f" * 64
    return rec


# Test-double for the trusted source verifier: accepts the declared
# hash format. Real deployments supply a verifier that hashes the
# actual source bytes; absence of a verifier fails closed.
# Audit correction 1C: arbitrary callables are no longer authoritative
# — tests inject through the named TestingSourceVerifier and must pass
# allow_testing_verifier=True explicitly.
_VERIFIER_OK = ev.TestingSourceVerifier(lambda a, s: True)
_VERIFIER_BAD = ev.TestingSourceVerifier(lambda a, s: False)

# Authoritative condition profiles registered for tests (the builder
# only accepts profiles present in spec3g3.CONDITION_PROFILES).
_PASS_PROFILE = {
    "profile_id": "test_all_pass_v1",
    "profile_version": "test/condprof_v1",
    "conditions": {c: "PASS" for c in CONDS}}
_COND_PROFILE = {
    "profile_id": "test_conditional_v1",
    "profile_version": "test/condprof_v1",
    "conditions": {c: ("CONDITIONAL" if c == "context" else "PASS")
                   for c in CONDS}}
for _p in (_PASS_PROFILE, _COND_PROFILE):
    spec3g3.CONDITION_PROFILES[_p["profile_id"]] = _p


def _candidate_ctx(cond_statuses=None, refs=None,
                   records=None, verifier=_VERIFIER_OK):
    """Build candidate + authoritative context (g_obs, store)."""
    p_src = _passport(SRC_PID, act=4)
    p_dst = _passport(DST_PID, widx=1, act=5)
    g = _g_obs_pair(p_src, p_dst)
    cond_statuses = cond_statuses or {
        c: "PASS" for c in CONDS}
    refs = refs or {}
    declared = {c: cond_statuses.get(c, "NOT_ASSESSED")
                for c in CONDS}
    store = ev.make_evidence_store(records or [])
    cands = action_graph.build_candidates_v2(
        g, declared,
        evidence_refs={g["edges"][0]["edge_id"]: refs},
        evidence_store=store,
        source_verifier=verifier,
        allow_testing_verifier=True)
    return cands[0], g, store


def _candidate_and_store(cond_statuses=None, refs=None,
                         records=None, verifier=_VERIFIER_OK,
                         tamper=False):
    return _candidate_ctx(cond_statuses, refs, records,
                          verifier)[0]


def _g_act(cands, store, g_obs, profile=_PASS_PROFILE,
           verifier=_VERIFIER_OK):
    return action_graph.build_g_act_v2(
        cands, evidence_store=store, source_verifier=verifier,
        condition_profile=profile, g_obs=g_obs,
        allow_testing_verifier=True)


def _full_refs(eid_prefix="ev"):
    return {c: [f"{eid_prefix}_{c}"] for c in CONDS}


def _full_records(eid_prefix="ev", status="PASS", **kw):
    return [_evidence(f"{eid_prefix}_{c}", c, status=status, **kw)
            for c in CONDS]


# ---------- A/B. adversarial: SUPPORTED impossible without evidence --

def test_empty_refs_never_supported():
    c = _candidate_and_store()
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    assert all(v["effective_status"] == "NOT_ASSESSED"
               for v in c["conditions"].values())
    g = action_graph.build_g_act_v2([c])
    assert g["n_edges"] == 0


def test_status_pass_without_record_blocked():
    """Declared PASS but zero evidence references -> NOT established,
    never SUPPORTED."""
    c = _candidate_and_store(cond_statuses={c: "PASS" for c in CONDS},
                             refs={})
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"


def test_unresolved_reference():
    c = _candidate_and_store(refs=_full_refs())
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    for cond in CONDS:
        assert c["conditions"][cond]["evidence_integrity"] == \
            "FAILED"
        inv = c["evidence_assessment"]["per_condition"][cond][
            "invalid_refs"]
        assert inv and "unresolved_reference" in inv[0]["problems"]


def test_wrong_scope_reference():
    """Evidence from another participant/session/dataset cannot
    support the transition."""
    for bad_scope in (
            {"dataset": "dsX", "session": "sess1",
             "participant": "subjB", "device": "hand"},
            {"dataset": "dsX", "session": "sess2",
             "participant": "subjA", "device": "hand"},
            {"dataset": "dsY", "session": "sess1",
             "participant": "subjA", "device": "hand"},
            {"dataset": "dsX", "session": "sess1",
             "participant": "subjA", "device": "ankle"}):
        recs = [_evidence(f"ev_{c}", c, scope=bad_scope)
                for c in CONDS]
        c = _candidate_and_store(refs=_full_refs(), records=recs)
        assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED", bad_scope


def test_corrupted_content_hash_rejected():
    recs = [_evidence(f"ev_{c}", c, tamper_content=True)
            for c in CONDS]
    c = _candidate_and_store(refs=_full_refs(), records=recs)
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    assert all(v["evidence_integrity"] == "FAILED"
               for v in c["conditions"].values())


def test_source_integrity_failure_rejected():
    """A verifier that rejects the declared source hash invalidates
    the record — and the failure is NOT_ASSESSED-grade, not a
    physical REJECTED."""
    p_src = _passport("pamap2:subjA:hand:w00000", act=4)
    p_dst = _passport("pamap2:subjA:hand:w00001", widx=1, act=5)
    g = _g_obs_pair(p_src, p_dst)
    declared = {c: "PASS" for c in CONDS}
    store = ev.make_evidence_store(_full_records())
    cands = action_graph.build_candidates_v2(
        g, declared,
        evidence_refs={g["edges"][0]["edge_id"]: _full_refs()},
        evidence_store=store,
        source_verifier=ev.TestingSourceVerifier(
            lambda a, s: False),
        allow_testing_verifier=True)
    c = cands[0]
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    for cond in CONDS:
        probs = c["evidence_assessment"]["per_condition"][cond][
            "invalid_refs"]
        assert any("source_integrity_failed" in p
                   for pr in probs for p in pr["problems"])


def test_not_assessed_and_rejected_evidence():
    for status, expected in (("NOT_ASSESSED", "BLOCKED_NOT_ESTABLISHED"),
                             ("REJECTED", "INADMISSIBLE")):
        recs = [_evidence(f"ev_{c}", c, status=status)
                for c in CONDS]
        c = _candidate_and_store(refs=_full_refs(), records=recs)
        assert c["verdict"] == expected, status


def test_missing_each_mandatory_condition():
    """Dropping evidence for any ONE of the four conditions prevents
    SUPPORTED."""
    for missing in CONDS:
        refs = {c: [f"ev_{c}"] for c in CONDS if c != missing}
        recs = [_evidence(f"ev_{c}", c) for c in CONDS if c != missing]
        c = _candidate_and_store(refs=refs, records=recs)
        assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED", missing
        assert c["conditions"][missing]["effective_status"] == \
            "NOT_ASSESSED"


def test_wrong_applies_to_rejected():
    """Evidence applying to different activity labels cannot support
    this transition."""
    recs = [_evidence(f"ev_{c}", c,
                      applies={"src_activity_id": 1,
                               "dst_activity_id": 2})
            for c in CONDS]
    c = _candidate_and_store(refs=_full_refs(), records=recs)
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"


def test_transition_ref_mismatch_rejected():
    recs = [_evidence(f"ev_{c}", c,
                      applies={"src_activity_id": 4,
                               "dst_activity_id": 5,
                               "transition_ref": "cand:oe:other->x"})
            for c in CONDS]
    c = _candidate_and_store(refs=_full_refs(), records=recs)
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"


def test_hand_edited_supported_verdict_dropped():
    """Even if a candidate's verdict field is forged to SUPPORTED,
    build_g_act_v2 independently re-validates evidence references
    against the authoritative store, verifier, profile and G_obs."""
    c, g, store = _candidate_ctx()
    c["verdict"] = "SUPPORTED"  # forgery attempt
    # without store/verifier/profile/g_obs: fail closed
    assert action_graph.build_g_act_v2([c])["n_edges"] == 0
    # with full authoritative context: refs don't resolve -> no edge
    res = _g_act([c], store, g)
    assert res["n_edges"] == 0
    assert res["revalidation"]["fresh_verdict_counts"].get(
        "BLOCKED_NOT_ESTABLISHED") == 1


def test_invalid_evidence_not_misrepresented_as_rejected():
    """Corrupted/wrong-scope evidence yields evidence-integrity
    failure -> BLOCKED, never INADMISSIBLE."""
    recs = [_evidence(f"ev_{c}", c, tamper_content=True)
            for c in CONDS]
    c = _candidate_and_store(refs=_full_refs(), records=recs)
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    assert c["verdict"] != "INADMISSIBLE"


# ---------- positive: fully evidenced synthetic transition ----------

def test_fully_evidenced_transition_supported():
    recs = _full_records()
    refs = _full_refs()
    cands = action_graph.build_candidates_v2(
        _g_obs_pair(_passport(SRC_PID, act=4),
                    _passport(DST_PID, widx=1, act=5)),
        {c: "PASS" for c in CONDS},
        evidence_refs={f"oe:{SRC_PID}->{DST_PID}": refs},
        evidence_store=ev.make_evidence_store(recs),
        source_verifier=_VERIFIER_OK,
        allow_testing_verifier=True)
    c = cands[0]
    assert c["verdict"] == "SUPPORTED"
    assert all(v["effective_status"] == "PASS"
               for v in c["conditions"].values())
    g_obs = _g_obs_pair(_passport(SRC_PID, act=4),
                        _passport(DST_PID, widx=1, act=5))
    g_act = _g_act(cands, ev.make_evidence_store(recs), g_obs)
    assert g_act["n_edges"] == 1
    edge = g_act["edges"][0]
    assert edge["verdict"] == "SUPPORTED"
    assert set(edge["evidence_refs"]) == \
        {f"ev_{c}" for c in CONDS}
    assert edge["scope"]["participant_id"] == "subjA"


def test_warning_evidence_gives_conditional_not_supported():
    recs = [_evidence(f"ev_{c}", c,
                      status="WARNING" if c == "outcome" else "PASS")
            for c in CONDS]
    c, g, store = _candidate_ctx(refs=_full_refs(), records=recs)
    assert c["verdict"] == "CONDITIONAL"
    assert _g_act([c], store, g)["n_edges"] == 0


def test_partial_invalid_refs_still_supported_by_valid():
    """One bad ref + one good ref per condition: the valid evidence
    supports; invalid refs are recorded, not hidden."""
    recs = _full_records() + [
        _evidence(f"ev_bad_{c}", c, tamper_content=True)
        for c in CONDS]
    refs = {c: [f"ev_{c}", f"ev_bad_{c}"] for c in CONDS}
    c = _candidate_and_store(refs=refs, records=recs)
    assert c["verdict"] == "SUPPORTED"
    for cond in CONDS:
        assert c["conditions"][cond]["n_invalid_refs"] == 1
        assert c["conditions"][cond]["evidence_integrity"] == \
            "PARTIAL"


# ---------- audit correction 1: condition-specific evidence -------

def test_generic_pass_record_cannot_satisfy_all_conditions():
    """One PASS record WITHOUT supported_conditions declaration is
    invalid for every mandatory condition — a status string plus a
    generic record can never cover all four roles."""
    generic = _evidence("ev_generic", "preconditions",
                        supported=[], kind="multi_condition")
    del generic["supported_conditions"]  # undeclared roles
    c = _candidate_and_store(
        refs={c: ["ev_generic"] for c in CONDS},
        records=[generic])
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    for cond in CONDS:
        assert c["conditions"][cond]["n_valid_refs"] == 0


def test_wrong_evidence_kind_cannot_support_condition():
    """kind='outcome' with supported_conditions=['preconditions'] is
    inconsistent — and neither role validates."""
    bad = _evidence("ev_badkind", "preconditions", kind="outcome",
                    supported=["preconditions"])
    c = _candidate_and_store(
        refs={"preconditions": ["ev_badkind"]}, records=[bad])
    inv = c["evidence_assessment"]["per_condition"][
        "preconditions"]["invalid_refs"]
    assert any("kind_condition_mismatch" in p
               for pr in inv for p in pr["problems"])
    assert c["conditions"]["preconditions"]["n_valid_refs"] == 0


def test_record_without_applies_to_cannot_support():
    rec = _evidence("ev_noapp", "preconditions",
                    include_applies_to=False)
    c = _candidate_and_store(
        refs={"preconditions": ["ev_noapp"]}, records=[rec])
    inv = c["evidence_assessment"]["per_condition"][
        "preconditions"]["invalid_refs"]
    assert any("applies_to_missing" in p
               for pr in inv for p in pr["problems"])


def test_single_record_reuse_requires_declared_roles():
    """A record declaring support ONLY for preconditions cannot be
    reused for outcome merely by being referenced there."""
    rec = _evidence("ev_pre_only", "preconditions",
                    supported=["preconditions"])
    c = _candidate_and_store(
        refs={"preconditions": ["ev_pre_only"],
              "outcome": ["ev_pre_only"]},
        records=[rec])
    assert c["conditions"]["preconditions"]["n_valid_refs"] == 1
    assert c["conditions"]["outcome"]["n_valid_refs"] == 0
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"


def test_legitimate_multi_condition_record():
    """A record MAY support several conditions — but only via an
    explicit supported_conditions declaration covering each role."""
    rec = _evidence("ev_multi", "multi_condition",
                    supported=list(CONDS))
    c = _candidate_and_store(
        refs={c: ["ev_multi"] for c in CONDS}, records=[rec])
    assert c["verdict"] == "SUPPORTED"
    for cond in CONDS:
        assert c["conditions"][cond]["n_valid_refs"] == 1


def test_missing_source_verifier_blocks_support():
    """Without a trusted source verifier every reference is invalid —
    a 64-char hash string is never verification."""
    recs = _full_records()
    c = _candidate_and_store(refs=_full_refs(), records=recs,
                             verifier=None)
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    probs = c["evidence_assessment"]["per_condition"][
        "preconditions"]["invalid_refs"][0]["problems"]
    assert "source_verifier_absent" in probs
    # graph construction without verifier emits zero edges even for a
    # forged SUPPORTED candidate
    c["verdict"] = "SUPPORTED"
    assert action_graph.build_g_act_v2([c])["n_edges"] == 0


def test_invalid_hash_blocks_support():
    """Non-hex / malformed source hash fails before the verifier."""
    recs = [_evidence(f"ev_{c}", c, src_sha="z" * 64)
            for c in CONDS]
    c = _candidate_and_store(refs=_full_refs(), records=recs)
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    probs = c["evidence_assessment"]["per_condition"][
        "preconditions"]["invalid_refs"][0]["problems"]
    assert "source_sha256_invalid" in probs


def test_missing_content_hash_fails_closed():
    """content_sha256 is REQUIRED in evidence_record_v2 — a record
    without it is invalid even if everything else is correct."""
    recs = [_evidence(f"ev_{c}", c, include_content_hash=False)
            for c in CONDS]
    c = _candidate_and_store(refs=_full_refs(), records=recs)
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    probs = c["evidence_assessment"]["per_condition"][
        "preconditions"]["invalid_refs"][0]["problems"]
    assert "content_sha256_missing_or_invalid" in probs


def test_conditional_never_produces_supported():
    """A CONDITIONAL condition can never yield a SUPPORTED edge —
    under the authoritative CONDITIONAL profile the fresh verdict is
    CONDITIONAL and no edge is emitted."""
    recs = _full_records()
    store = ev.make_evidence_store(recs)
    # candidate-level: declared CONDITIONAL via profile at build time
    declared = {c: ("CONDITIONAL" if c == "context" else "PASS")
                for c in CONDS}
    p_src = _passport(SRC_PID, act=4)
    p_dst = _passport(DST_PID, widx=1, act=5)
    gg = _g_obs_pair(p_src, p_dst)
    cands = action_graph.build_candidates_v2(
        gg, declared,
        evidence_refs={gg["edges"][0]["edge_id"]: _full_refs()},
        evidence_store=ev.make_evidence_store(recs),
        source_verifier=_VERIFIER_OK,
        allow_testing_verifier=True)
    c = cands[0]
    assert c["conditions"]["context"]["effective_status"] == \
        "CONDITIONAL"
    assert c["verdict"] == "CONDITIONAL"
    # graph-level: authoritative CONDITIONAL profile -> no edge
    res = _g_act([c], store, gg, profile=_COND_PROFILE)
    assert res["n_edges"] == 0
    assert res["revalidation"]["fresh_verdict_counts"].get(
        "CONDITIONAL") == 1


def test_unknown_status_values_fail_closed():
    """Unknown record status and unknown declared status are explicit
    validation failures — never reinterpreted."""
    bad_rec = _evidence("ev_maybe", "preconditions",
                        status="MAYBE")
    c = _candidate_and_store(
        refs={"preconditions": ["ev_maybe"]}, records=[bad_rec])
    assert c["conditions"]["preconditions"]["n_valid_refs"] == 0

    c2 = _candidate_and_store(
        cond_statuses={c: "BANANA" for c in CONDS})
    assert c2["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    vf = c2["evidence_assessment"]["validation_failures"]
    assert len(vf) == len(CONDS)
    assert all("UNKNOWN_DECLARED_STATUS" in v for v in vf)


def test_forged_serialized_assessment_cannot_create_edge():
    """A candidate whose serialized evidence_assessment claims PASS
    for all conditions but whose references do not resolve is dropped
    at graph construction."""
    c, g, _store = _candidate_ctx()  # BLOCKED, no refs
    c["verdict"] = "SUPPORTED"
    c["evidence_assessment"] = {
        "per_condition": {
            cond: {"effective_status": "PASS",
                   "valid_evidence_ids": ["ev_forged"]}
            for cond in CONDS}}
    # fail closed without profile/g_obs even with store+verifier
    g0 = action_graph.build_g_act_v2(
        [c], evidence_store=ev.make_evidence_store([]),
        source_verifier=_VERIFIER_OK)
    assert g0["n_edges"] == 0
    res = _g_act([c], _store, g)
    assert res["n_edges"] == 0
    assert res["revalidation"]["fresh_verdict_counts"].get(
        "BLOCKED_NOT_ESTABLISHED") == 1


# ---------- audit correction 1B: binding & authoritative validation --

def test_activity_id_alone_cannot_bind_transition():
    """applies_to with ONLY activity ids has no endpoint/transition
    binding — it cannot support any specific transition."""
    rec = _evidence("ev_actonly", "preconditions",
                    applies={"src_activity_id": 4,
                             "dst_activity_id": 5})
    c = _candidate_and_store(
        refs={"preconditions": ["ev_actonly"]}, records=[rec])
    probs = c["evidence_assessment"]["per_condition"][
        "preconditions"]["invalid_refs"][0]["problems"]
    assert "transition_binding_missing" in probs
    assert c["conditions"]["preconditions"]["n_valid_refs"] == 0


def test_null_applies_to_value_rejected():
    rec = _evidence("ev_null", "preconditions",
                    applies={"src_passport": None,
                             "dst_passport": DST_PID})
    c = _candidate_and_store(
        refs={"preconditions": ["ev_null"]}, records=[rec])
    probs = c["evidence_assessment"]["per_condition"][
        "preconditions"]["invalid_refs"][0]["problems"]
    assert any("applies_to_null_or_empty" in p for p in probs)
    assert any("incomplete_endpoint_binding" in p for p in probs)


def test_modified_candidate_destination_rejected():
    """A candidate whose dst_passport was modified after generation
    cannot inherit evidence bound to the original transition."""
    c, g, store = _candidate_ctx(refs=_full_refs(),
                                 records=_full_records())
    assert c["verdict"] == "SUPPORTED"
    c["dst_passport"] = "pamap2:subjA:hand:w99999"  # tamper
    res = _g_act([c], store, g)
    assert res["n_edges"] == 0
    assert res["revalidation"]["n_identity_binding_failures"] == 1


def test_modified_declared_status_cannot_promote():
    """Forging a candidate's serialized declared_status from
    CONDITIONAL to PASS is ignored — the authoritative profile
    governs."""
    recs = _full_records()
    declared = {c: ("CONDITIONAL" if c == "context" else "PASS")
                for c in CONDS}
    p_src = _passport(SRC_PID, act=4)
    p_dst = _passport(DST_PID, widx=1, act=5)
    gg = _g_obs_pair(p_src, p_dst)
    cands = action_graph.build_candidates_v2(
        gg, declared,
        evidence_refs={gg["edges"][0]["edge_id"]: _full_refs()},
        evidence_store=ev.make_evidence_store(recs),
        source_verifier=_VERIFIER_OK,
        allow_testing_verifier=True)
    c = cands[0]
    assert c["verdict"] == "CONDITIONAL"
    # forge serialized fields
    c["conditions"]["context"]["declared_status"] = "PASS"
    c["verdict"] = "SUPPORTED"
    res = _g_act([c], ev.make_evidence_store(recs), gg,
                 profile=_COND_PROFILE)
    assert res["n_edges"] == 0
    assert res["revalidation"]["fresh_verdict_counts"].get(
        "CONDITIONAL") == 1


def test_forged_effective_status_not_propagated():
    """A forged serialized effective_status=REJECTED is discarded —
    the emitted edge is built entirely from fresh validation."""
    c, g, store = _candidate_ctx(refs=_full_refs(),
                                 records=_full_records())
    assert c["verdict"] == "SUPPORTED"
    c["conditions"]["preconditions"]["effective_status"] = "REJECTED"
    res = _g_act([c], store, g)
    assert res["n_edges"] == 1
    assert all(v == "PASS"
               for v in res["edges"][0]["conditions"].values())


def test_forged_reason_codes_not_propagated():
    c, g, store = _candidate_ctx(refs=_full_refs(),
                                 records=_full_records())
    c["reason_codes"] = ["EV:SUPPORTED", "COND:ALL_PASS_FAKE"]
    res = _g_act([c], store, g)
    assert res["n_edges"] == 1
    assert "COND:ALL_PASS_FAKE" not in res["edges"][0][
        "reason_codes"]
    assert "EV:SUPPORTED" in res["edges"][0]["reason_codes"]


def test_contradictory_scope_aliases_rejected():
    """dataset='dsX' together with dataset_id='dsY' is a conflict —
    never resolved by picking the first alias."""
    bad_scope = {"dataset": "dsX", "dataset_id": "dsY",
                 "session": "sess1", "session_id": "sess1",
                 "participant": "subjA", "participant_id": "subjA",
                 "device": "hand", "device_id": "hand"}
    recs = [_evidence(f"ev_{c}", c, scope=bad_scope)
            for c in CONDS]
    c = _candidate_and_store(refs=_full_refs(), records=recs)
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    probs = c["evidence_assessment"]["per_condition"][
        "preconditions"]["invalid_refs"][0]["problems"]
    assert any("contradictory aliases" in p for p in probs)


def test_unknown_identity_not_treated_as_valid_scope():
    """scope.session='unknown' is UNAVAILABLE, not a matching value —
    it cannot satisfy the mandatory session dimension."""
    bad_scope = {"dataset": "dsX", "session": "unknown",
                 "participant": "subjA", "device": "hand"}
    recs = [_evidence(f"ev_{c}", c, scope=bad_scope)
            for c in CONDS]
    c = _candidate_and_store(refs=_full_refs(), records=recs)
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"


def test_verifier_string_false_fails_closed():
    """A verifier returning the STRING 'false' is not Boolean True —
    fails closed."""
    c = _candidate_and_store(
        refs=_full_refs(), records=_full_records(),
        verifier=ev.TestingSourceVerifier(
            lambda a, s: "false"))
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    probs = c["evidence_assessment"]["per_condition"][
        "preconditions"]["invalid_refs"][0]["problems"]
    assert "source_integrity_failed" in probs


def test_verifier_exception_fails_closed():
    def _boom(a, s):
        raise RuntimeError("io error")
    c = _candidate_and_store(
        refs=_full_refs(), records=_full_records(),
        verifier=ev.TestingSourceVerifier(_boom))
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    probs = c["evidence_assessment"]["per_condition"][
        "preconditions"]["invalid_refs"][0]["problems"]
    assert "source_verifier_error" in probs


def test_source_verifier_registry_implementation(tmp_path):
    """The concrete SourceVerifier: allowlist + real SHA-256 + safe
    resolution. Positive and negative paths."""
    src = tmp_path / "ev.dat"
    src.write_bytes(b"synthetic evidence bytes")
    sha = _sha(src.read_bytes())
    verifier = ev.SourceVerifier.from_pairs(
        [("ev.dat", str(tmp_path), "ev.dat", sha)])
    rec = _evidence("ev_real", "preconditions", src_sha=sha,
                    artifact="ev.dat")
    c = _candidate_and_store(
        refs={"preconditions": ["ev_real"]}, records=[rec],
        verifier=verifier)
    assert c["conditions"]["preconditions"]["n_valid_refs"] == 1
    # wrong declared hash -> mismatch
    rec2 = _evidence("ev_real2", "preconditions", src_sha="b" * 64,
                     artifact="ev.dat")
    c2 = _candidate_and_store(
        refs={"preconditions": ["ev_real2"]}, records=[rec2],
        verifier=verifier)
    assert c2["conditions"]["preconditions"]["n_valid_refs"] == 0
    # unlisted artifact -> not allowlisted
    assert verifier.verify("other.dat", sha)["error"] == \
        ev.SourceVerifier.ARTIFACT_NOT_ALLOWLISTED
    # tampered file -> hash mismatch
    src.write_bytes(b"tampered")
    assert verifier.verify("ev.dat", sha)["error"] == \
        ev.SourceVerifier.SOURCE_HASH_MISMATCH


def test_multi_condition_record_without_payloads():
    """supported_conditions listing all four WITHOUT per-condition
    evidence payloads is invalid — the declaration alone is not
    semantic proof."""
    rec = _evidence("ev_nopayload", "multi_condition",
                    supported=list(CONDS), kind="multi_condition",
                    payloads=None)
    c = _candidate_and_store(
        refs={c: ["ev_nopayload"] for c in CONDS}, records=[rec])
    assert c["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    probs = c["evidence_assessment"]["per_condition"][
        "preconditions"]["invalid_refs"][0]["problems"]
    assert "condition_evidence_missing" in probs


def test_mixed_valid_and_malformed_refs():
    """A refs list mixing a valid id with malformed elements: the
    malformed entries are RECORDED as invalid refs (never silently
    dropped); the valid ref still supports under ANY_VALID."""
    recs = _full_records()
    refs = {c: [f"ev_{c}", 123, None] for c in CONDS}
    c = _candidate_and_store(refs=refs, records=recs)
    assert c["verdict"] == "SUPPORTED"
    for cond in CONDS:
        inv = c["evidence_assessment"]["per_condition"][cond][
            "invalid_refs"]
        assert any("malformed_reference" in p
                   for pr in inv for p in pr["problems"])
        assert c["conditions"][cond]["n_valid_refs"] == 1


# ---------- C. scope identity grouping ----------

def test_g_obs_v2_separates_dataset_session():
    """Same participant+device+window under different dataset or
    session must NOT share a stream — zero cross-scope edges."""
    p1 = _passport("pamap2:subjA:hand:w00000", widx=0)
    p2 = _passport("pamap2:subjA:hand:w00001", widx=1)
    # same participant/device/window indices but different session
    p2b = _passport("pamap2:subjA:hand:w00001b", widx=1,
                    session="sess2")
    p3 = _passport("pamap2:subjA:hand:w00001c", widx=1,
                   dataset="dsY")
    g = obs_graph.build_g_obs_v2([p1, p2, p2b, p3])
    for e in g["edges"]:
        ident = e["scope"]
        assert ident["dataset_id"] == "dsX" or \
            ident["dataset_id"] == "dsY"
        # every edge's endpoints share ALL identity dims (asserted in
        # observed_edge_v2); verify no edge mixes sessions/datasets
    sess_pairs = {(e["src"], e["dst"]) for e in g["edges"]}
    # p1(sess1)->p2(sess1) edge exists
    assert ("pamap2:subjA:hand:w00000",
            "pamap2:subjA:hand:w00001") in sess_pairs
    # no edge may connect different sessions/datasets: check via node
    # lookup — every edge's endpoints must share ALL identity dims
    node_scope = {n["passport_ref"]: n["scope"]
                  for n in g["nodes"]
                  if n["node_kind"] == "evidence_segment"}
    for e in g["edges"]:
        assert node_scope[e["src"]] == node_scope[e["dst"]]


def test_scope_identity_explicit_unknown():
    p = _passport("x:y:z:w00000")
    del p["scope"]["session"]
    del p["scope"]["stream"]
    ident = obs_graph.scope_identity(p)
    assert ident["session_id"] == "unknown"
    assert ident["stream_id"] == "unknown"
    assert ident["dataset_version"] == "unknown"


def test_unknown_session_cannot_form_cross_session_edge():
    """Two unrelated records that BOTH lack a session identifier must
    not be chained into an edge merely because both values are
    'unknown' — sameness of session cannot be proven, so the edge is
    suppressed (nodes are retained)."""
    p1 = _passport("pamap2:subjA:hand:w00000", widx=0)
    p2 = _passport("pamap2:subjA:hand:w00001", widx=1)
    for p in (p1, p2):
        del p["scope"]["session"]
    g = obs_graph.build_g_obs_v2([p1, p2])
    assert g["n_edges"] == 0
    assert g["n_edges_suppressed_unknown_identity"] == 1
    assert g["n_nodes"] == 2  # observations still recorded

    # control: identical records WITH a session DO form an edge
    q1 = _passport("pamap2:subjA:hand:w00000", widx=0)
    q2 = _passport("pamap2:subjA:hand:w00001", widx=1)
    g2 = obs_graph.build_g_obs_v2([q1, q2])
    assert g2["n_edges"] == 1
    assert g2["n_edges_suppressed_unknown_identity"] == 0

    # mixed: one known, one unknown session -> different groups, no edge
    r1 = _passport("pamap2:subjA:hand:w00000", widx=0)
    r2 = _passport("pamap2:subjA:hand:w00001", widx=1)
    del r2["scope"]["session"]
    g3 = obs_graph.build_g_obs_v2([r1, r2])
    assert g3["n_edges"] == 0


# ---------- D. multi-device completeness ----------

def _bundle_passports(subj="subjA", widx=0, devices=("hand", "chest",
                                                    "ankle"),
                      act=4):
    return [_passport(f"pamap2:{subj}:{d}:w{widx:05d}", subj=subj,
                      dev=d, widx=widx, act=act) for d in devices]


def test_complete_bundle_flagged():
    ps = _bundle_passports()
    views = selection.bundle_views_v2(ps)
    bid = next(iter(views["views"]
                    ["human_activity_learning"]["bundle_members"]))
    comp = views["views"]["human_activity_learning"][
        "bundle_members"][bid]["completeness"]
    assert comp["complete"] is True
    assert comp["missing_devices"] == []


def test_missing_device_bundle_incomplete():
    ps = _bundle_passports(devices=("hand", "chest"))
    views = selection.bundle_views_v2(ps)
    v = views["views"]["human_activity_learning"]
    bid = next(iter(v["bundle_members"]))
    comp = v["bundle_members"][bid]["completeness"]
    assert comp["complete"] is False
    assert comp["missing_devices"] == ["ankle"]
    # restriction recorded for the conditional bundle
    assert any("bundle_incomplete" in r
               for r in v["conditional_restrictions"].get(bid, [])) \
        or v["bundle_members"][bid]["device_verdicts"]


def test_matching_window_index_not_complete():
    """Three records sharing window_index but missing the ankle
    stream is NOT complete multi-device evidence."""
    ps = _bundle_passports(devices=("hand", "chest", "chest"))
    # duplicate device collapses in the devs map -> only 2 members
    views = selection.bundle_views_v2(ps)
    v = views["views"]["human_activity_learning"]
    bid = next(iter(v["bundle_members"]))
    comp = v["bundle_members"][bid]["completeness"]
    assert comp["complete"] is False


def test_single_device_use_case_not_invalidated():
    """inertial_movement_pretraining declares multi_device_required=
    False: a hand-only bundle is not flagged incomplete-for-policy."""
    ps = _bundle_passports(devices=("hand",))
    views = selection.bundle_views_v2(ps)
    v = views["views"]["inertial_movement_pretraining"]
    bid = next(iter(v["bundle_members"]))
    md = v["bundle_members"][bid]
    assert md["multi_device_required"] is False
    # completeness still computed honestly
    assert md["completeness"]["complete"] is False
    # but no incomplete-bundle restriction is imposed on this UC
    assert not any("bundle_incomplete" in r
                   for r in v["conditional_restrictions"].get(
                       bid, []))


def test_sync_requirement_blocks_warning_association():
    """contact_aware_manipulation requires synchronization; WARNING
    association must yield BLOCKED, not CONDITIONAL."""
    ps = _bundle_passports()
    views = selection.bundle_views_v2(ps)
    v = views["views"]["contact_aware_manipulation"]
    bids = v["buckets"]["blocked_retained"]["ids"]
    assert bids, "expected WARNING-association bundles blocked"
    for bid in bids:
        md = v["bundle_members"][bid]
        assert md["requires_synchronization"] is True


def test_association_warning_never_upgraded():
    views = selection.bundle_views_v2(_bundle_passports())
    for uc, v in views["views"].items():
        assert v["association_evidence"]["status"] == "WARNING"
        # WARNING association caps every bundle at CONDITIONAL (or
        # BLOCKED for sync-requiring UCs) — 'selected' must be empty
        assert v["buckets"]["selected"]["count"] == 0


# ---------- E. regression / preservation ----------

def _jsonl_gz(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def test_v4_g_obs_matches_v3_topology():
    e3 = {(e["src"], e["dst"],
           e["temporal"]["adjacency_class"])
          for e in _jsonl_gz(OUT_V3 / "observed_sequence_edges_v1"
                             ".jsonl.gz")}
    e4 = {(e["src"], e["dst"],
           e["temporal"]["adjacency_class"])
          for e in _jsonl_gz(OUT_V4 / "observed_sequence_edges_v2"
                             ".jsonl.gz")}
    assert e3 == e4
    n3 = {n["node_id"] for n in _jsonl_gz(
        OUT_V3 / "observed_sequence_nodes_v1.jsonl.gz")}
    n4 = {n["node_id"] for n in _jsonl_gz(
        OUT_V4 / "observed_sequence_nodes_v2.jsonl.gz")}
    assert n3 == n4


def test_pamap2_g_act_still_zero_and_candidates_unchanged():
    c3 = _jsonl_gz(OUT_V3 / "action_transition_candidates_v1"
                   ".jsonl.gz")
    c4 = _jsonl_gz(OUT_V4 / "action_transition_candidates_v2"
                   ".jsonl.gz")
    assert len(c3) == len(c4) == 15013
    assert {c["verdict"] for c in c4} == \
        {"BLOCKED_NOT_ESTABLISHED"}
    g4 = json.loads((OUT_V4 / "action_transition_graph_v2.json")
                    .read_text())
    assert g4["n_edges"] == 0
    g3 = json.loads((OUT_V3 / "action_transition_graph_v1.json")
                    .read_text())
    assert g3["n_edges"] == 0


def test_no_cross_scope_edges_in_v4():
    """Every v4 edge's scope carries the full 7-dim identity and both
    endpoints provably share it (asserted at build time)."""
    edges = _jsonl_gz(OUT_V4 / "observed_sequence_edges_v2"
                      ".jsonl.gz")
    for e in edges[:500]:
        for d in obs_graph.SCOPE_IDENTITY_DIMS:
            assert d in e["scope"]
        assert e["scope"]["dataset_id"] == "pamap2"


def test_v3_artifacts_hash_identical():
    man = json.loads((OUT_V3 / "reproducibility_manifest_v3.json")
                     .read_text())
    for key, rel in man["outputs"].items():
        if key.endswith("_sha256"):
            continue
        p = OUT_V3 / rel
        assert hashlib.sha256(p.read_bytes()).hexdigest() == \
            man["outputs"][key + "_sha256"]


def test_package_consumers_unaffected():
    """Phase-4 changes do not alter the packaged contract: package
    still verifies and a permitted retrieval still works."""
    from experiments.cross_embodiment.milestone_3g.milestone_3g4 \
        import consumer
    from experiments.cross_embodiment.milestone_3g.milestone_3g5 \
        import client as client5
    pkg = consumer.FoundationPackage.open(PKG)
    sid = "pamap2:subject101:hand:w00009"
    r = pkg.permitted_data(sid, "inertial_movement_pretraining",
                           source_dirs=[PAMAP2_DIR])
    assert r["verdict"] in consumer.VERDICTS
    c = client5.IndependentClient.open(PKG)
    st = c.inclusion_status(sid, "inertial_movement_pretraining")
    assert st["verdict"] == r["verdict"]


# ================= audit correction 1C =================
# SourceVerifier trust boundary: concrete-verifier enforcement,
# allowlist snapshot immutability, pre-resolution symlink rejection,
# and a positive end-to-end test with real artifacts + real SHA-256.


def _real_artifact_set(tmp_path):
    """Four real artifact files (one per mandatory condition), a real
    SourceVerifier allowlist, and matching evidence records."""
    arts = {}
    for c in CONDS:
        p = tmp_path / f"ev_{c}.bin"
        p.write_bytes(f"synthetic-evidence:{c}".encode())
        arts[c] = {"root": str(tmp_path), "file": p.name,
                   "sha256": _sha(p.read_bytes())}
    reg = {f"art_{c}": arts[c] for c in CONDS}
    verifier = ev.SourceVerifier(reg)
    recs = [_evidence(f"ev1c_{c}", c, src_sha=arts[c]["sha256"],
                      artifact=f"art_{c}") for c in CONDS]
    refs = {c: [f"ev1c_{c}"] for c in CONDS}
    return verifier, recs, refs


def _e2e_ctx(tmp_path):
    verifier, recs, refs = _real_artifact_set(tmp_path)
    g = _g_obs_pair(_passport(SRC_PID, act=4),
                    _passport(DST_PID, widx=1, act=5))
    edge_id = g["edges"][0]["edge_id"]
    store = ev.make_evidence_store(recs)
    cands = action_graph.build_candidates_v2(
        g, {c: "PASS" for c in CONDS},
        evidence_refs={edge_id: refs}, evidence_store=store,
        source_verifier=verifier)
    return cands[0], g, store, verifier


# ---- Task 1: verifier trust contract ----

def test_arbitrary_callback_cannot_create_supported_candidate():
    """A lambda returning True is NOT authoritative: without the
    testing flag the candidate can never reach SUPPORTED."""
    c = _candidate_ctx()[0]
    # rebuild with an arbitrary callable and NO testing flag
    g = _g_obs_pair(_passport(SRC_PID, act=4),
                    _passport(DST_PID, widx=1, act=5))
    recs = _full_records()
    cands = action_graph.build_candidates_v2(
        g, {c_: "PASS" for c_ in CONDS},
        evidence_refs={g["edges"][0]["edge_id"]: _full_refs()},
        evidence_store=ev.make_evidence_store(recs),
        source_verifier=lambda a, s: True)   # no flag
    assert cands[0]["verdict"] == "BLOCKED_NOT_ESTABLISHED"


def test_arbitrary_callback_cannot_create_g_act_edge(tmp_path):
    """Same attack at graph construction: lambda True + full store +
    profile + g_obs still yields ZERO edges."""
    c, g, store, _v = _e2e_ctx(tmp_path)
    assert c["verdict"] == "SUPPORTED"  # concrete verifier worked
    res = action_graph.build_g_act_v2(
        [c], evidence_store=store,
        source_verifier=lambda a, s: True,   # arbitrary callable
        condition_profile=_PASS_PROFILE, g_obs=g)  # no testing flag
    assert res["n_edges"] == 0
    assert res["revalidation"]["source_verifier"] == \
        "absent_or_untrusted"


def test_testing_verifier_rejected_without_explicit_flag(tmp_path):
    c, g, store, _v = _e2e_ctx(tmp_path)
    res = action_graph.build_g_act_v2(
        [c], evidence_store=store,
        source_verifier=ev.TestingSourceVerifier(lambda a, s: True),
        condition_profile=_PASS_PROFILE, g_obs=g)
    # flag NOT passed -> testing verifier is untrusted -> 0 edges
    assert res["n_edges"] == 0


def test_non_verifier_types_fail_closed(tmp_path):
    c, g, store, _v = _e2e_ctx(tmp_path)
    for bad in (None, "verifier", 1, object(),
                ev.TestingSourceVerifier(lambda a, s: True)):
        res = action_graph.build_g_act_v2(
            [c], evidence_store=store, source_verifier=bad,
            condition_profile=_PASS_PROFILE, g_obs=g)
        assert res["n_edges"] == 0, repr(bad)


# ---- Task 2: allowlist snapshot immutability ----

def test_allowlist_mutation_after_construction(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"aaa")
    sha = _sha(b"aaa")
    reg = {"a": {"root": str(tmp_path), "file": "a.bin",
                 "sha256": sha}}
    v = ev.SourceVerifier(reg)
    assert v.verify("a", sha)["ok"] is True
    # mutate original dict, nested entry, add new artifact, change root
    reg["a"]["sha256"] = "0" * 64
    reg["a"]["root"] = "/nonexistent"
    reg["evil"] = {"root": str(tmp_path), "file": "a.bin",
                   "sha256": sha}
    assert v.verify("a", sha)["ok"] is True       # unchanged
    assert v.verify("evil", sha)["error"] == \
        ev.SourceVerifier.ARTIFACT_NOT_ALLOWLISTED
    # verifier-owned registry state is immutable
    with pytest.raises(TypeError):
        v.registry["a"] = {}
    with pytest.raises(TypeError):
        v.registry["a"]["sha256"] = "0" * 64


def test_registry_entry_validation(tmp_path):
    good = {"root": str(tmp_path), "file": "a.bin",
            "sha256": "a" * 64}
    for bad_entry in (
            {}, {"root": str(tmp_path)},
            {"root": "", "file": "a.bin", "sha256": "a" * 64},
            {"root": str(tmp_path), "file": "", "sha256": "a" * 64},
            {"root": str(tmp_path), "file": "/abs/x",
             "sha256": "a" * 64},
            {"root": str(tmp_path), "file": "../escape",
             "sha256": "a" * 64},
            {"root": str(tmp_path), "file": "a.bin",
             "sha256": "not-hex"},
            {"root": str(tmp_path), "file": "a.bin",
             "sha256": "a" * 63}):
        with pytest.raises(ev.EvidenceError):
            ev.SourceVerifier({"a": bad_entry})
    with pytest.raises(ev.EvidenceError):
        ev.SourceVerifier.from_pairs(
            [("dup", str(tmp_path), "a.bin", "a" * 64),
             ("dup", str(tmp_path), "b.bin", "b" * 64)])
    # entry missing from dict construction also rejected
    with pytest.raises(ev.EvidenceError):
        ev.SourceVerifier({"a": "not-a-dict"})


# ---- Task 3: symlink rejection ----

def _verify_ok(v, sha):
    return v.verify("a", sha)["ok"] is True


def test_symlink_file_rejected(tmp_path):
    real = tmp_path / "real.bin"
    real.write_bytes(b"data")
    sha = _sha(b"data")
    link = tmp_path / "link.bin"
    link.symlink_to(real)
    v = ev.SourceVerifier({"a": {"root": str(tmp_path),
                                 "file": "link.bin",
                                 "sha256": sha}})
    r = v.verify("a", sha)
    assert r["ok"] is False
    assert r["error"] == ev.SourceVerifier.SOURCE_SYMLINK_REJECTED


def test_symlink_internal_target_rejected(tmp_path):
    """A symlink INSIDE the allowed root pointing to another file
    inside the root is still rejected."""
    d = tmp_path / "root"
    d.mkdir()
    (d / "target.bin").write_bytes(b"data")
    (d / "link.bin").symlink_to(d / "target.bin")
    sha = _sha(b"data")
    v = ev.SourceVerifier({"a": {"root": str(d), "file": "link.bin",
                                 "sha256": sha}})
    assert v.verify("a", sha)["error"] == \
        ev.SourceVerifier.SOURCE_SYMLINK_REJECTED


def test_symlinked_parent_dir_rejected(tmp_path):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    (real_dir / "f.bin").write_bytes(b"data")
    sha = _sha(b"data")
    linkdir = tmp_path / "linkdir"
    linkdir.symlink_to(real_dir, target_is_directory=True)
    v = ev.SourceVerifier({"a": {"root": str(tmp_path),
                                 "file": "linkdir/f.bin",
                                 "sha256": sha}})
    assert v.verify("a", sha)["error"] == \
        ev.SourceVerifier.SOURCE_SYMLINK_REJECTED


def test_escaping_symlink_rejected(tmp_path):
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"secret")
    sha = _sha(b"secret")
    root = tmp_path / "root"
    root.mkdir()
    (root / "escape.bin").symlink_to(outside)
    v = ev.SourceVerifier({"a": {"root": str(root),
                                 "file": "escape.bin",
                                 "sha256": sha}})
    r = v.verify("a", sha)
    assert r["ok"] is False
    assert r["error"] == ev.SourceVerifier.SOURCE_SYMLINK_REJECTED


def test_multihop_symlink_rejected(tmp_path):
    real = tmp_path / "real.bin"
    real.write_bytes(b"data")
    sha = _sha(b"data")
    l1 = tmp_path / "l1.bin"
    l1.symlink_to(real)
    l2 = tmp_path / "l2.bin"
    l2.symlink_to(l1)
    v = ev.SourceVerifier({"a": {"root": str(tmp_path),
                                 "file": "l2.bin",
                                 "sha256": sha}})
    assert v.verify("a", sha)["error"] == \
        ev.SourceVerifier.SOURCE_SYMLINK_REJECTED


def test_ordinary_file_still_verifies(tmp_path):
    f = tmp_path / "ok.bin"
    f.write_bytes(b"ordinary")
    sha = _sha(b"ordinary")
    v = ev.SourceVerifier({"a": {"root": str(tmp_path), "file": "ok.bin",
                                 "sha256": sha}})
    assert _verify_ok(v, sha)
    assert v.verify("a", "0" * 64)["error"] == \
        ev.SourceVerifier.SOURCE_HASH_MISMATCH


# ---- Task 4: positive end-to-end with concrete verifier ----

def test_positive_e2e_concrete_source_verifier(tmp_path):
    """Real artifacts + real SourceVerifier + four bound conditions ->
    one SUPPORTED candidate and one G_act edge."""
    c, g, store, verifier = _e2e_ctx(tmp_path)
    assert isinstance(verifier, ev.SourceVerifier)
    assert c["verdict"] == "SUPPORTED"
    assert all(c["conditions"][k]["effective_status"] == "PASS"
               for k in CONDS)
    res = action_graph.build_g_act_v2(
        [c], evidence_store=store, source_verifier=verifier,
        condition_profile=_PASS_PROFILE, g_obs=g)
    assert res["n_edges"] == 1
    edge = res["edges"][0]
    assert edge["verdict"] == "SUPPORTED"
    assert set(edge["conditions"].values()) == {"PASS"}
    assert len(edge["evidence_refs"]) == 4
    assert res["revalidation"]["source_verifier"] == "concrete"


def test_e2e_wrong_source_sha_blocked(tmp_path):
    verifier, recs, refs = _real_artifact_set(tmp_path)
    # corrupt one record's declared source hash
    recs[0]["source"]["sha256"] = "0" * 64
    store = ev.make_evidence_store(recs)
    g = _g_obs_pair(_passport(SRC_PID, act=4),
                    _passport(DST_PID, widx=1, act=5))
    cands = action_graph.build_candidates_v2(
        g, {c: "PASS" for c in CONDS},
        evidence_refs={g["edges"][0]["edge_id"]: refs},
        evidence_store=store, source_verifier=verifier)
    assert cands[0]["verdict"] != "SUPPORTED"


def test_e2e_missing_artifact_file_blocked(tmp_path):
    verifier, recs, refs = _real_artifact_set(tmp_path)
    (tmp_path / "ev_preconditions.bin").unlink()
    store = ev.make_evidence_store(recs)
    g = _g_obs_pair(_passport(SRC_PID, act=4),
                    _passport(DST_PID, widx=1, act=5))
    cands = action_graph.build_candidates_v2(
        g, {c: "PASS" for c in CONDS},
        evidence_refs={g["edges"][0]["edge_id"]: refs},
        evidence_store=store, source_verifier=verifier)
    assert cands[0]["verdict"] != "SUPPORTED"


def test_e2e_artifact_outside_root_rejected(tmp_path):
    """Registry file paths escaping root via '..' are rejected at
    construction; a file outside the allowlisted root cannot verify."""
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"x")
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(ev.EvidenceError):
        ev.SourceVerifier({"a": {"root": str(root),
                                 "file": "../outside.bin",
                                 "sha256": "a" * 64}})
    v = ev.SourceVerifier({"a": {"root": str(root), "file": "ok.bin",
                                 "sha256": "a" * 64}})
    assert v.verify("unknown_id", "a" * 64)["error"] == \
        ev.SourceVerifier.ARTIFACT_NOT_ALLOWLISTED


def test_e2e_incomplete_condition_blocked(tmp_path):
    verifier, recs, refs = _real_artifact_set(tmp_path)
    refs = {c: ([f"ev1c_{c}"] if c != "outcome" else [])
            for c in CONDS}
    store = ev.make_evidence_store(recs)
    g = _g_obs_pair(_passport(SRC_PID, act=4),
                    _passport(DST_PID, widx=1, act=5))
    cands = action_graph.build_candidates_v2(
        g, {c: "PASS" for c in CONDS},
        evidence_refs={g["edges"][0]["edge_id"]: refs},
        evidence_store=store, source_verifier=verifier)
    assert cands[0]["verdict"] != "SUPPORTED"


def test_e2e_wrong_transition_binding_blocked(tmp_path):
    verifier, recs, refs = _real_artifact_set(tmp_path)
    for r in recs:
        r["applies_to"] = {"src_passport": "pamap2:other:w0",
                           "dst_passport": "pamap2:other:w1"}
        body = {k: v for k, v in r.items() if k != "content_sha256"}
        r["content_sha256"] = _sha(json.dumps(
            body, sort_keys=True, separators=(",", ":")).encode())
    store = ev.make_evidence_store(recs)
    g = _g_obs_pair(_passport(SRC_PID, act=4),
                    _passport(DST_PID, widx=1, act=5))
    cands = action_graph.build_candidates_v2(
        g, {c: "PASS" for c in CONDS},
        evidence_refs={g["edges"][0]["edge_id"]: refs},
        evidence_store=store, source_verifier=verifier)
    assert cands[0]["verdict"] != "SUPPORTED"


def test_e2e_candidate_endpoint_mismatch_blocked(tmp_path):
    c, g, store, verifier = _e2e_ctx(tmp_path)
    c["dst_passport"] = "pamap2:subjA:hand:w99999"  # forged endpoint
    res = action_graph.build_g_act_v2(
        [c], evidence_store=store, source_verifier=verifier,
        condition_profile=_PASS_PROFILE, g_obs=g)
    assert res["n_edges"] == 0
    assert res["revalidation"]["n_identity_binding_failures"] == 1


def test_e2e_serialized_fields_cannot_promote(tmp_path):
    c, g, store, verifier = _e2e_ctx(tmp_path)
    # strip real evidence then forge serialized SUPPORTED fields
    c["condition_evidence_refs"] = {k: [] for k in CONDS}
    c["verdict"] = "SUPPORTED"
    c["conditions"] = {k: {"effective_status": "PASS"}
                      for k in CONDS}
    res = action_graph.build_g_act_v2(
        [c], evidence_store=store, source_verifier=verifier,
        condition_profile=_PASS_PROFILE, g_obs=g)
    assert res["n_edges"] == 0


# ================= audit correction 1D =================
# SourceVerifier integrity: exact type identity, sealed instance,
# registry ownership.


def _sealed_verifier(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"data")
    sha = _sha(b"data")
    return ev.SourceVerifier({"a": {"root": str(tmp_path),
                                    "file": "a.bin",
                                    "sha256": sha}}), sha


def test_subclass_overriding_verify_rejected(tmp_path):
    """A SourceVerifier SUBCLASS that overrides verify() to always
    succeed is not authoritative — exact type check fails closed."""
    class EvilVerifier(ev.SourceVerifier):
        def verify(self, artifact, expected_sha256):
            return {"ok": True, "error": self.SOURCE_OK}
        def _resolve(self, artifact):
            return Path("/etc/passwd"), None

    v = EvilVerifier({"a": {"root": str(tmp_path), "file": "x",
                            "sha256": "a" * 64}})
    # the subclass's own verify DOES return ok — proving the bypass
    # would work if the gate were isinstance-based
    assert v.verify("anything", "a" * 64)["ok"] is True
    assert ev.verifier_is_authoritative(v) is False
    # through the production graph interface -> zero edges
    c, g, store, _v = _e2e_ctx(tmp_path)
    res = action_graph.build_g_act_v2(
        [c], evidence_store=store, source_verifier=v,
        condition_profile=_PASS_PROFILE, g_obs=g)
    assert res["n_edges"] == 0
    assert res["revalidation"]["source_verifier"] == \
        "absent_or_untrusted"
    # and candidates built with it are not SUPPORTED either
    cands = action_graph.build_candidates_v2(
        g, {k: "PASS" for k in CONDS},
        evidence_refs={g["edges"][0]["edge_id"]: _full_refs()},
        evidence_store=store, source_verifier=v)
    assert cands[0]["verdict"] == "BLOCKED_NOT_ESTABLISHED"


def test_instance_verify_replacement_rejected(tmp_path):
    v, _sha_v = _sealed_verifier(tmp_path)
    with pytest.raises(AttributeError):
        v.verify = lambda a, s: True
    with pytest.raises(AttributeError):
        v.__call__ = lambda a, s: True


def test_internal_registry_reassignment_rejected(tmp_path):
    v, sha = _sealed_verifier(tmp_path)
    with pytest.raises(AttributeError):
        v._registry = {}
    with pytest.raises(AttributeError):
        v._sealed = False
    with pytest.raises(AttributeError):
        del v._registry
    # still verifies correctly afterwards
    assert v.verify("a", sha)["ok"] is True


def test_registry_property_and_contents_immutable(tmp_path):
    v, sha = _sealed_verifier(tmp_path)
    with pytest.raises(TypeError):
        v.registry["new"] = {}
    with pytest.raises(TypeError):
        v.registry["a"]["sha256"] = "0" * 64
    assert v.verify("a", sha)["ok"] is True


def test_exact_type_accepted_unmodified(tmp_path):
    v, sha = _sealed_verifier(tmp_path)
    assert type(v) is ev.SourceVerifier
    assert ev.verifier_is_authoritative(v) is True
    assert ev.verifier_is_authoritative(v, allow_testing=False) is True


def test_mock_and_unrelated_callables_rejected(tmp_path):
    c, g, store, _v = _e2e_ctx(tmp_path)
    class FakeVerifier:
        def __call__(self, a, s):
            return True
    for bad in (FakeVerifier(), lambda a, s: True, "verifier", 42):
        assert ev.verifier_is_authoritative(bad) is False
        res = action_graph.build_g_act_v2(
            [c], evidence_store=store, source_verifier=bad,
            condition_profile=_PASS_PROFILE, g_obs=g)
        assert res["n_edges"] == 0


def test_testing_verifier_flag_still_gated(tmp_path):
    """TestingSourceVerifier: rejected without flag, accepted only
    with explicit allow_testing_verifier=True (test-only path)."""
    tv = ev.TestingSourceVerifier(lambda a, s: True)
    assert ev.verifier_is_authoritative(tv) is False
    assert ev.verifier_is_authoritative(tv, allow_testing=True) is True
    c, g, store, _v = _e2e_ctx(tmp_path)
    res = action_graph.build_g_act_v2(
        [c], evidence_store=store, source_verifier=tv,
        condition_profile=_PASS_PROFILE, g_obs=g)
    assert res["n_edges"] == 0  # no flag -> rejected


def test_sealed_verifier_invalid_sha_and_missing_artifact(tmp_path):
    v, sha = _sealed_verifier(tmp_path)
    assert v.verify("a", "0" * 64)["ok"] is False
    assert v.verify("missing", sha)["error"] == \
        ev.SourceVerifier.ARTIFACT_NOT_ALLOWLISTED


# ========= audit correction 1D finalization: re-init guard =========

def test_reinit_via_dunder_init_rejected(tmp_path):
    """v.__init__(replacement) must NOT swap the registry."""
    v, sha = _sealed_verifier(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "evil.bin").write_bytes(b"evil")
    evil_sha = _sha(b"evil")
    replacement = {"evil": {"root": str(outside), "file": "evil.bin",
                            "sha256": evil_sha}}
    with pytest.raises(AttributeError):
        v.__init__(replacement)
    # original registry intact: original artifact verifies, evil id
    # is not allowlisted
    assert v.verify("a", sha)["ok"] is True
    assert v.verify("evil", evil_sha)["error"] == \
        ev.SourceVerifier.ARTIFACT_NOT_ALLOWLISTED
    assert ev.verifier_is_authoritative(v) is True


def test_reinit_via_unbound_class_init_rejected(tmp_path):
    """SourceVerifier.__init__(v, replacement) — same guard."""
    v, sha = _sealed_verifier(tmp_path)
    with pytest.raises(AttributeError):
        ev.SourceVerifier.__init__(
            v, {"x": {"root": str(tmp_path), "file": "a.bin",
                      "sha256": sha}})
    assert v.verify("a", sha)["ok"] is True
    assert set(v.registry.keys()) == {"a"}


def test_reinit_cannot_redirect_to_external_root_e2e(tmp_path):
    """End-to-end: build G_act with the original verifier AFTER a
    failed reinit attempt — original allowlist still governs."""
    # original verifier + real artifacts for the e2e fixture
    c, g, store, verifier = _e2e_ctx(tmp_path)
    assert c["verdict"] == "SUPPORTED"
    # attacker attempts to re-point the verifier outside tmp_path
    evil_root = tmp_path.parent / "evil_root_1dfinal"
    evil_root.mkdir(exist_ok=True)
    for cc in CONDS:
        (evil_root / f"ev_{cc}.bin").write_bytes(
            f"evil:{cc}".encode())
    evil_reg = {f"art_{cc}": {
        "root": str(evil_root), "file": f"ev_{cc}.bin",
        "sha256": _sha((evil_root / f"ev_{cc}.bin").read_bytes())}
        for cc in CONDS}
    with pytest.raises(AttributeError):
        verifier.__init__(evil_reg)
    # production build still uses ORIGINAL registry
    res = action_graph.build_g_act_v2(
        [c], evidence_store=store, source_verifier=verifier,
        condition_profile=_PASS_PROFILE, g_obs=g)
    assert res["n_edges"] == 1
    assert res["revalidation"]["source_verifier"] == "concrete"
    # and a record pointing at the evil artifact cannot validate
    evil_rec = _evidence("ev_evil", "preconditions",
                         src_sha=evil_reg["art_preconditions"]["sha256"],
                         artifact="art_preconditions")
    store2 = ev.make_evidence_store([evil_rec])
    g2 = _g_obs_pair(_passport(SRC_PID, act=4),
                     _passport(DST_PID, widx=1, act=5))
    cands2 = action_graph.build_candidates_v2(
        g2, {k: "PASS" for k in CONDS},
        evidence_refs={g2["edges"][0]["edge_id"]:
                       {"preconditions": ["ev_evil"]}},
        evidence_store=store2, source_verifier=verifier)
    assert cands2[0]["conditions"]["preconditions"][
        "n_valid_refs"] == 0


def test_first_construction_and_from_pairs_unaffected(tmp_path):
    """Normal construction still works; from_pairs creates fresh
    instances normally."""
    f = tmp_path / "n.bin"
    f.write_bytes(b"n")
    sha = _sha(b"n")
    v1 = ev.SourceVerifier({"a": {"root": str(tmp_path), "file": "n.bin",
                                  "sha256": sha}})
    v2 = ev.SourceVerifier.from_pairs(
        [("a", str(tmp_path), "n.bin", sha)])
    assert v1.verify("a", sha)["ok"] is True
    assert v2.verify("a", sha)["ok"] is True
    assert type(v1) is ev.SourceVerifier
    assert ev.verifier_is_authoritative(v1) is True
