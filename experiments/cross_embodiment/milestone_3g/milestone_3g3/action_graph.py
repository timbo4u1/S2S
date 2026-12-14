"""Milestone 3G.3 — candidate action-transition registry and the
Supported Action Transition Graph (G_act).

Candidates are generated ONLY from ADJACENT_CONTIGUOUS G_obs edges with
both endpoints carrying a recorded (WARNING-grade) activity label.
Every candidate is assessed against the four mandatory transition
conditions (preconditions, end_conditions, context, outcome). For
PAMAP2 all four are NOT_ASSESSED, so every candidate is
BLOCKED_NOT_ESTABLISHED and G_act contains zero edges. Chronological
adjacency alone can never create a supported transition.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Optional

from experiments.cross_embodiment.milestone_3g.milestone_3g3 import \
    evidence as evidence_mod
from experiments.cross_embodiment.milestone_3g.milestone_3g3 import \
    obs_graph
from experiments.cross_embodiment.milestone_3g.milestone_3g3 import \
    spec3g3


def _endpoint_label(node: Dict[str, Any]) -> int:
    return node["activity_label"]["activity_id"]


def candidate_verdict(conditions: Dict[str, str]) -> str:
    """Apply the approved verdict precedence to condition statuses."""
    sts = list(conditions.values())
    if "REJECTED" in sts:
        return "INADMISSIBLE"
    if "NOT_ASSESSED" in sts:
        return "BLOCKED_NOT_ESTABLISHED"
    if "CONDITIONAL" in sts or "WARNING" in sts:
        return "CONDITIONAL"
    return "SUPPORTED"


def build_candidates(g_obs: Dict[str, Any],
                     condition_evidence: Dict[str, str]
                     ) -> List[Dict[str, Any]]:
    """Generate and assess candidate action transitions.

    ``condition_evidence`` maps each mandatory condition to the best
    available evidence status for this dataset (PAMAP2: all
    NOT_ASSESSED). Candidates are registry records only — they are
    NEVER inserted into G_act unless SUPPORTED.
    """
    node_by_passport = {n["passport_ref"]: n for n in g_obs["nodes"]
                        if n["node_kind"] == "evidence_segment"}
    candidates: List[Dict[str, Any]] = []
    for e in g_obs["edges"]:
        if e["temporal"]["adjacency_class"] != \
                spec3g3.ADJACENT_CONTIGUOUS:
            continue  # gap-bridging edges never generate candidates
        src = node_by_passport[e["src"]]
        dst = node_by_passport[e["dst"]]
        aid_s, aid_d = _endpoint_label(src), _endpoint_label(dst)
        if aid_s == spec3g3.UNLABELED_ACTIVITY_ID or \
                aid_d == spec3g3.UNLABELED_ACTIVITY_ID:
            continue  # unlabeled endpoints cannot anchor candidates

        reasons = ["OBSERVED_CONTIGUOUS_ADJACENCY"]
        if aid_s != aid_d:
            reasons.append("ACTIVITY_LABEL_CHANGE")

        conditions = {c: condition_evidence[c]
                      for c in spec3g3.TRANSITION_CONDITIONS}
        verdict = candidate_verdict(conditions)
        candidates.append({
            "candidate_id": f"cand:{e['edge_id']}",
            "candidate_artifact_version":
                spec3g3.CANDIDATE_ARTIFACT_VERSION,
            "src_passport": e["src"],
            "dst_passport": e["dst"],
            "generation_reasons": reasons,
            "temporal_relationship": {
                "adjacency_class": e["temporal"]["adjacency_class"],
                "bridges_gap": e["temporal"]["bridges_gap"],
                "elapsed_timestamp_gap_s":
                    e["temporal"]["elapsed_timestamp_gap_s"],
                "timestamp_association": "WARNING",
            },
            "scope": e["scope"],
            "label_evidence": {
                "src_activity_id": aid_s,
                "dst_activity_id": aid_d,
                "label_grade": "protocol_annotation_warning",
                "note": ("recorded protocol labels only; NOT evidence "
                         "of action identity, intent, or outcomes"),
            },
            "conditions": conditions,
            "condition_evidence_refs": {
                c: "NOT_ASSESSED:no_evidence_source_in_pamap2"
                for c in spec3g3.TRANSITION_CONDITIONS},
            "verdict": verdict,
            "reason_codes": [
                f"CAND:{verdict}",
                "COND:ALL_NOT_ASSESSED"
                if all(v == "NOT_ASSESSED" for v in conditions.values())
                else "COND:MIXED",
            ] + [f"GEN:{r}" for r in reasons],
            "limitations": [
                "chronological adjacency is ordering evidence only",
                "PAMAP2 contains no object-state, contact, phase, "
                "precondition or outcome evidence",
            ],
        })
    return candidates


def build_g_act(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    """G_act contains ONLY SUPPORTED candidates. Unsupported and
    blocked candidates remain exclusively in the registry."""
    supported = [c for c in candidates if c["verdict"] == "SUPPORTED"]
    edges = [{
        "edge_id": f"ae:{c['candidate_id']}",
        "edge_kind": "action_transition",
        "src": c["src_passport"],
        "dst": c["dst_passport"],
        "candidate_ref": c["candidate_id"],
        "conditions": c["conditions"],
        "verdict": "SUPPORTED",
        "evidence_refs": ["candidate:" + c["candidate_id"]],
        "reason_codes": c["reason_codes"],
    } for c in supported]
    verdict_counts = Counter(c["verdict"] for c in candidates)
    return {
        "graph_spec_version": spec3g3.GRAPH_SPEC_VERSION,
        "edge_artifact_version": spec3g3.G_ACT_ARTIFACT_VERSION,
        "graph_kind": "supported_action_transition",
        "semantics": ("only transitions with full mandatory condition "
                      "evidence; chronological adjacency alone never "
                      "creates an edge"),
        "n_candidates_assessed": len(candidates),
        "candidate_verdict_counts": dict(verdict_counts),
        "n_edges": len(edges),
        "edges": edges,
        "expected_pamap2_result": ("zero supported edges; all "
                                  "candidates BLOCKED_NOT_ESTABLISHED "
                                  "because all four conditions are "
                                  "NOT_ASSESSED"),
    }


# --- Phase 4: evidence-backed transition graph (v2) ------------------
#
# v2 candidates carry structured per-condition evidence references and
# a full evidence assessment. G_act v2 admits a transition ONLY when
# every mandatory condition is backed by >=1 validated PASS evidence
# record — a status string alone can never create an edge.

SPEC_VERSION_V2 = "3g.3.2"
G_ACT_ARTIFACT_VERSION_V2 = "action_transition_graph_v2"
CANDIDATE_ARTIFACT_VERSION_V2 = "action_transition_candidates_v2"


def build_candidates_v2(g_obs: Dict[str, Any],
                        condition_evidence: Dict[str, str],
                        evidence_refs: Optional[Dict[str, Any]] = None,
                        evidence_store: Optional[Dict[str, Any]] = None,
                        source_verifier=None,
                        allow_testing_verifier: bool = False
                        ) -> List[Dict[str, Any]]:
    """Phase-4 candidate registry.

    ``evidence_refs`` maps ``edge_id`` -> {condition: [evidence_id,...]}
    (or candidate_id). ``evidence_store`` is the id->record mapping
    used for validation; an empty store is valid and yields the same
    BLOCKED_NOT_ESTABLISHED outcome as v1 for PAMAP2.
    """
    node_by_passport = {n["passport_ref"]: n for n in g_obs["nodes"]
                        if n["node_kind"] == "evidence_segment"}
    evidence_refs = evidence_refs or {}
    evidence_store = evidence_store or {}
    candidates: List[Dict[str, Any]] = []
    for e in g_obs["edges"]:
        if e["temporal"]["adjacency_class"] != \
                spec3g3.ADJACENT_CONTIGUOUS:
            continue
        src = node_by_passport[e["src"]]
        dst = node_by_passport[e["dst"]]
        aid_s, aid_d = _endpoint_label(src), _endpoint_label(dst)
        if aid_s == spec3g3.UNLABELED_ACTIVITY_ID or \
                aid_d == spec3g3.UNLABELED_ACTIVITY_ID:
            continue

        reasons = ["OBSERVED_CONTIGUOUS_ADJACENCY"]
        if aid_s != aid_d:
            reasons.append("ACTIVITY_LABEL_CHANGE")

        cand_id = f"cand:{e['edge_id']}"
        refs_for = evidence_refs.get(e["edge_id"]) or \
            evidence_refs.get(cand_id) or {}
        refs = {c: list(refs_for.get(c, []))
                for c in spec3g3.TRANSITION_CONDITIONS}

        base = {
            "candidate_id": cand_id,
            "candidate_artifact_version":
                CANDIDATE_ARTIFACT_VERSION_V2,
            "spec_version": SPEC_VERSION_V2,
            "src_passport": e["src"],
            "dst_passport": e["dst"],
            "generation_reasons": reasons,
            "temporal_relationship": {
                "adjacency_class": e["temporal"]["adjacency_class"],
                "bridges_gap": e["temporal"]["bridges_gap"],
                "elapsed_timestamp_gap_s":
                    e["temporal"]["elapsed_timestamp_gap_s"],
                "timestamp_association": "WARNING",
            },
            "scope": dict(e.get("scope", {})),
            "label_evidence": {
                "src_activity_id": aid_s,
                "dst_activity_id": aid_d,
                "label_grade": "protocol_annotation_warning",
                "note": ("recorded protocol labels only; NOT evidence "
                         "of action identity, intent, or outcomes"),
            },
            "condition_evidence_refs": refs,
            "limitations": [
                "chronological adjacency is ordering evidence only",
                "a status string is not evidence; SUPPORTED requires "
                "validated evidence records for all four conditions",
            ],
        }
        assessment = evidence_mod.assess_candidate(
            base, condition_evidence, evidence_store,
            _authoritative_verifier(source_verifier,
                                    allow_testing_verifier))
        base["conditions"] = {
            c: {"declared_status":
                    condition_evidence.get(c, "NOT_ASSESSED"),
                "effective_status":
                    assessment["conditions"][c]["effective_status"],
                "evidence_status":
                    assessment["conditions"][c].get("evidence_status"),
                "n_valid_refs":
                    len(assessment["conditions"][c]["evidence"]),
                "n_invalid_refs":
                    len(assessment["conditions"][c]["invalid_refs"]),
                "evidence_integrity":
                    assessment["conditions"][c].get(
                        "evidence_integrity")}
            for c in spec3g3.TRANSITION_CONDITIONS}
        base["evidence_assessment"] = {
            "spec_version": evidence_mod.EVIDENCE_SPEC_VERSION,
            "validation_failures":
                assessment.get("validation_failures", []),
            "per_condition": {
                c: {
                    "effective_status":
                        assessment["conditions"][c]["effective_status"],
                    "valid_evidence_ids": [
                        v["evidence_id"]
                        for v in assessment["conditions"][c]
                        ["evidence"]],
                    "invalid_refs":
                        assessment["conditions"][c]["invalid_refs"],
                } for c in spec3g3.TRANSITION_CONDITIONS},
        }
        base["verdict"] = assessment["verdict"]
        base["reason_codes"] = assessment["reason_codes"] + [
            f"GEN:{r}" for r in reasons]
        candidates.append(base)
    return candidates


def _validate_condition_profile(profile: Any
                                ) -> "Optional[Dict[str, str]]":
    """Validate an authoritative condition profile against the
    versioned registry in spec3g3. Returns the AUTHORITATIVE
    conditions mapping, or None when the profile is absent,
    malformed, unknown, or version-mismatched — fail closed."""
    if not isinstance(profile, dict):
        return None
    pid = profile.get("profile_id")
    pver = profile.get("profile_version")
    registered = spec3g3.CONDITION_PROFILES.get(pid)
    if registered is None or registered.get("profile_version") != pver:
        return None
    conditions = registered.get("conditions")
    if not isinstance(conditions, dict) or set(
            conditions) != set(spec3g3.TRANSITION_CONDITIONS) or not \
            all(v in ("PASS", "WARNING", "CONDITIONAL",
                      "NOT_ASSESSED", "REJECTED")
                for v in conditions.values()):
        return None
    return dict(conditions)


def _candidate_edge_binding(candidate: Dict[str, Any],
                            edge_by_id: Dict[str, Dict[str, Any]]
                            ) -> "Optional[Dict[str, Any]]":
    """Bind a candidate to its authoritative G_obs edge. Returns the
    edge only when candidate_id, src/dst passports and ALL seven
    scope-identity dimensions match exactly; otherwise None."""
    cid = candidate.get("candidate_id")
    if not isinstance(cid, str) or not cid.startswith("cand:"):
        return None
    edge = edge_by_id.get(cid[len("cand:"):])
    if edge is None:
        return None
    if edge.get("src") != candidate.get("src_passport") or \
            edge.get("dst") != candidate.get("dst_passport"):
        return None
    edge_scope = edge.get("scope") or {}
    cand_scope = candidate.get("scope") or {}
    for dim in obs_graph.SCOPE_IDENTITY_DIMS:
        ev = edge_scope.get(dim) or obs_graph.UNKNOWN_SCOPE_DIM
        cv = cand_scope.get(dim) or obs_graph.UNKNOWN_SCOPE_DIM
        if ev != cv:
            return None
    return edge


def _authoritative_verifier(verifier, allow_testing: bool):
    """Audit correction 1C: only the concrete SourceVerifier — or a
    TestingSourceVerifier when ``allow_testing`` is explicitly set —
    carries verification authority. Arbitrary callables (lambdas,
    mocks, truthy non-verifiers) normalize to None and fail closed."""
    if evidence_mod.verifier_is_authoritative(verifier,
                                              allow_testing):
        return verifier
    return None


def build_g_act_v2(candidates: List[Dict[str, Any]],
                   evidence_store: Optional[Dict[str, Any]] = None,
                   source_verifier=None,
                   condition_profile: Optional[Dict[str, Any]] = None,
                   g_obs: Optional[Dict[str, Any]] = None,
                   allow_testing_verifier: bool = False
                   ) -> Dict[str, Any]:
    """G_act v2: SUPPORTED transitions only, decided ENTIRELY by fresh
    authoritative validation at graph construction.

    Nothing serialized on the candidate is trusted: not the verdict,
    not effective statuses, not reason codes, not candidate-declared
    condition statuses. For every candidate the builder
   
    1. binds it to its authoritative G_obs edge (candidate_id, src/dst
       passports and all seven scope-identity dimensions must match);
    2. takes declared condition statuses from the versioned
       ``condition_profile`` registry entry — never from the
       candidate;
    3. re-runs the full evidence assessment against the authoritative
       ``evidence_store`` and ``source_verifier``;
    4. emits an edge ONLY when the fresh verdict is SUPPORTED — which
       by construction contains no REJECTED or CONDITIONAL condition.

    Missing store, verifier, profile or G_obs => zero edges (fail
    closed).
    """
    authoritative_conditions = _validate_condition_profile(
        condition_profile)
    edge_by_id = {e.get("edge_id"): e
                  for e in (g_obs or {}).get("edges", [])}
    verifier = _authoritative_verifier(source_verifier,
                                       allow_testing_verifier)
    store_available = evidence_store is not None and \
        verifier is not None and g_obs is not None and \
        authoritative_conditions is not None
    edges = []
    fresh_verdicts = Counter()
    n_identity_failed = 0
    n_dropped_revalidation = 0
    for c in candidates:
        if not store_available:
            n_dropped_revalidation += 1
            continue
        if _candidate_edge_binding(c, edge_by_id) is None:
            n_identity_failed += 1
            continue
        assessment = evidence_mod.assess_candidate(
            c, authoritative_conditions, evidence_store,
            verifier)
        fresh_verdicts[assessment["verdict"]] += 1
        if assessment["verdict"] != "SUPPORTED":
            continue
        conds = assessment["conditions"]
        evidence_ids = sorted({
            v["evidence_id"]
            for cond in spec3g3.TRANSITION_CONDITIONS
            for v in conds[cond]["evidence"]
            if v["status"] == "PASS"})
        edges.append({
            "edge_id": f"ae:{c['candidate_id']}",
            "edge_kind": "action_transition",
            "spec_version": SPEC_VERSION_V2,
            "src": c["src_passport"],
            "dst": c["dst_passport"],
            "scope": dict(c.get("scope", {})),
            "candidate_ref": c["candidate_id"],
            "conditions": {k: conds[k]["effective_status"]
                           for k in spec3g3.TRANSITION_CONDITIONS},
            "verdict": "SUPPORTED",
            "evidence_refs": evidence_ids,
            "reason_codes": assessment["reason_codes"],
        })
    verdict_counts = Counter(c["verdict"] for c in candidates)
    return {
        "graph_spec_version": SPEC_VERSION_V2,
        "edge_artifact_version": G_ACT_ARTIFACT_VERSION_V2,
        "graph_kind": "supported_action_transition",
        "semantics": ("edges are emitted only after fresh "
                      "authoritative re-validation: candidate->G_obs "
                      "edge identity binding, versioned condition "
                      "profile, evidence store and source verifier. "
                      "Serialized verdicts/statuses/reason codes are "
                      "never trusted; a SUPPORTED edge can contain no "
                      "REJECTED or CONDITIONAL condition"),
        "revalidation": {
            "evidence_store": ("authoritative" if evidence_store
                               is not None else "unavailable"),
            "source_verifier": (
                "concrete" if type(source_verifier) is
                evidence_mod.SourceVerifier
                else "testing_only" if verifier is not None
                else "absent_or_untrusted"),
            "condition_profile": (
                f"{condition_profile.get('profile_id')}@"
                f"{condition_profile.get('profile_version')}"
                if isinstance(condition_profile, dict)
                and authoritative_conditions is not None
                else "invalid_or_absent"),
            "g_obs_binding": ("authoritative" if g_obs is not None
                              else "unavailable"),
            "n_supported_dropped_revalidation":
                n_dropped_revalidation,
            "n_identity_binding_failures": n_identity_failed,
            "fresh_verdict_counts": dict(fresh_verdicts),
        },
        "n_candidates_assessed": len(candidates),
        "candidate_verdict_counts": dict(verdict_counts),
        "n_edges": len(edges),
        "edges": edges,
    }
