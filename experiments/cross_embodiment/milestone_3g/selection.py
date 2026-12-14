"""Milestone 3G.2 — versioned selection policies and corpus views.

Selection granularity (plan + 3G.2 spec):

A. device-window selection      — one passport = one (subject, device,
                                  window) evidence segment.
B. temporal-window selection    — (subject, window_index) grouping the
                                  same time window across devices.
C. multi-device evidence bundle — (subject, window_index) bundle of the
                                  three device streams, permitted only
                                  when temporal association is evidenced.
D. sequence/transition selection — reserved for 3G.3; not implemented.

Policies are pre-registered here (POLICY_VERSION). They never use
activity labels or downstream outcomes, never collapse to a universal
score, and never destroy the raw or assessed corpora.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List

from experiments.cross_embodiment.milestone_3g import spec
from experiments.cross_embodiment.milestone_3g.milestone_3g3 import \
    obs_graph as _obs_graph

POLICY_VERSION = "3g.2.selection.v1"

# Verdict ordering for conservative aggregation: worst-of wins.
_VERDICT_RANK = {"ADMISSIBLE": 0, "CONDITIONAL": 1,
                 "BLOCKED_NOT_ESTABLISHED": 2, "INADMISSIBLE": 3}

# Conditional-use restrictions keyed by the dimension whose WARNING
# produced the CONDITIONAL verdict. Deterministic, label-free.
CONDITIONAL_RESTRICTIONS = {
    "physical_validity":
        "physical evidence WARNING (low-confidence law passes); "
        "use with documented uncertainty",
    "semantic_observability":
        "activity labels are unverified experimenter protocol labels; "
        "label-dependent claims restricted",
    "compositional_evidence":
        "composition context absent; sequence/composition claims "
        "restricted to ordering evidence only",
    "temporal_integrity":
        "timestamp regularity WARNING; timing-sensitive uses restricted",
    "provenance":
        "provenance WARNING; traceability claims restricted",
}

# Multi-device temporal association evidence. All three IMU blocks in a
# PAMAP2 .dat share one timestamp column (col 0) recorded on a single
# merged ~100 Hz timeline — association is measured at acquisition
# scope, but per-device true sample times differ <0.4% and are not
# separately recorded, so status is WARNING, never clean PASS.
ASSOCIATION_EVIDENCE = {
    "status": "WARNING",
    "measured_at_scope": "subject_session",
    "evidence_refs": ["source:shared_col0_timestamps",
                      "audit:merged_100hz_caveat"],
    "detail": ("all device streams share the artifact's single timestamp "
               "column; per-IMU real rates differ <0.4% and are not "
               "separately recorded"),
    "inheritance_permitted": False,
}


def _bucket_for(verdict: str) -> str:
    return {"ADMISSIBLE": "selected",
            "CONDITIONAL": "conditional",
            "BLOCKED_NOT_ESTABLISHED": "blocked_retained",
            "INADMISSIBLE": "excluded"}[verdict]


def _restrictions_for(p: Dict[str, Any], uc: str) -> List[str]:
    """Conditional-use restrictions derived from dimension WARNINGs."""
    if p["use_case_verdicts"][uc]["verdict"] != "CONDITIONAL":
        return []
    out = []
    gating = spec.USE_CASES[uc]["mandatory"]
    for d in gating:
        if p["dimensions"][d]["status"] == "WARNING":
            out.append(f"{d}: {CONDITIONAL_RESTRICTIONS[d]}")
    return out


def _coverage(ids: List[str],
              index: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    subs = Counter(index[i]["scope"]["participant"] for i in ids)
    devs = Counter(index[i]["scope"]["device"] for i in ids)
    acts = Counter(
        str(index[i]["dimensions"]["semantic_observability"]
            ["details"].get("activity_id")) for i in ids)
    return {"n": len(ids),
            "participants": dict(sorted(subs.items())),
            "devices": dict(sorted(devs.items())),
            "activity_ids": dict(sorted(acts.items(),
                                        key=lambda kv: int(kv[0])))}


def device_window_views(passports: List[Dict[str, Any]]
                        ) -> Dict[str, Any]:
    """Granularity A: per-use-case device-window selection views."""
    index = {p["segment_id"]: p for p in passports}
    views = {}
    for uc in spec.USE_CASES:
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        restrictions: Dict[str, List[str]] = {}
        reasons = Counter()
        for p in passports:
            sid = p["segment_id"]
            v = p["use_case_verdicts"][uc]["verdict"]
            buckets[_bucket_for(v)].append(sid)
            if v == "CONDITIONAL":
                restrictions[sid] = _restrictions_for(p, uc)
            reasons.update(p["use_case_verdicts"][uc]["reason_codes"])
        n = len(passports)
        views[uc] = {
            "granularity": "device_window",
            "policy_version": POLICY_VERSION,
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "conditional_restrictions": restrictions,
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "coverage": {k: _coverage(v, index)
                         for k, v in buckets.items()},
            "reason_code_distribution": dict(reasons.most_common()),
            "notes": ("blocked_retained segments remain available for "
                      "reassessment against other use cases; excluded "
                      "segments carry INADMISSIBLE verdicts only"),
        }
    return {"policy_version": POLICY_VERSION,
            "granularity": "device_window",
            "views": views}


def _temporal_groups(passports: List[Dict[str, Any]]
                     ) -> Dict[tuple, Dict[str, Dict[str, Any]]]:
    groups: Dict[tuple, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for p in passports:
        key = (p["scope"]["participant"], p["segment"]["window_index"])
        groups[key][p["scope"]["device"]] = p
    return groups


def _worst_verdict(verdicts_: Iterable[str]) -> str:
    return max(verdicts_, key=lambda v: _VERDICT_RANK[v])


def temporal_window_views(passports: List[Dict[str, Any]]
                          ) -> Dict[str, Any]:
    """Granularity B: (subject, window_index) temporal windows.

    Aggregate verdict per use case = worst constituent device verdict
    (conservative). A temporal window is only as admissible as its least
    admissible device stream.
    """
    groups = _temporal_groups(passports)
    out: Dict[str, Any] = {}
    for uc in spec.USE_CASES:
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        member_detail = {}
        for (subj, widx), devs in sorted(groups.items()):
            twid = f"tw:{subj}:w{widx:05d}"
            vs = {d: devs[d]["use_case_verdicts"][uc]["verdict"]
                  for d in sorted(devs)}
            agg = _worst_verdict(vs.values())
            buckets[_bucket_for(agg)].append(twid)
            member_detail[twid] = {"devices": vs}
        n = len(groups)
        out[uc] = {
            "granularity": "temporal_window",
            "policy_version": POLICY_VERSION,
            "aggregation": "worst_of_device_verdicts",
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "n_temporal_windows": n,
            "member_verdicts": member_detail,
        }
    return {"policy_version": POLICY_VERSION,
            "granularity": "temporal_window",
            "n_temporal_windows": len(groups),
            "views": out}


def bundle_views(passports: List[Dict[str, Any]]
                 ) -> Dict[str, Any]:
    """Granularity C: multi-device evidence bundles per (subject, window).

    A bundle may only be formed when temporal association is evidenced
    (ASSOCIATION_EVIDENCE, status WARNING here). Bundle verdict = worst
    constituent device verdict, capped at CONDITIONAL while association
    is WARNING. If association were NOT_ASSESSED the bundle verdict would
    be BLOCKED_NOT_ESTABLISHED and only stream passports retained.
    """
    groups = _temporal_groups(passports)
    assoc = ASSOCIATION_EVIDENCE["status"]
    out: Dict[str, Any] = {}
    for uc in spec.USE_CASES:
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        restrictions: Dict[str, List[str]] = {}
        member_detail = {}
        for (subj, widx), devs in sorted(groups.items()):
            bid = f"bundle:{subj}:w{widx:05d}"
            members = {d: devs[d]["segment_id"] for d in sorted(devs)}
            vs = {d: devs[d]["use_case_verdicts"][uc]["verdict"]
                  for d in sorted(devs)}
            if assoc == "NOT_ASSESSED":
                agg = "BLOCKED_NOT_ESTABLISHED"
            else:
                agg = _worst_verdict(vs.values())
                if agg == "ADMISSIBLE" and assoc != "PASS":
                    agg = "CONDITIONAL"
            b = _bucket_for(agg)
            buckets[b].append(bid)
            member_detail[bid] = {"members": members, "device_verdicts": vs}
            if agg == "CONDITIONAL":
                restrictions[bid] = [
                    "multi_device_association: shared acquisition "
                    "timeline, per-device rates unverified (<0.4% caveat)"]
                for d, v in vs.items():
                    if v == "CONDITIONAL":
                        restrictions[bid] += [
                            f"{d}: {r}" for r in
                            _restrictions_for(devs[d], uc)]
        n = len(groups)
        out[uc] = {
            "granularity": "multi_device_bundle",
            "policy_version": POLICY_VERSION,
            "association_evidence": ASSOCIATION_EVIDENCE,
            "aggregation": "worst_of_device_verdicts; capped at "
                           "CONDITIONAL while association != PASS",
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "conditional_restrictions": restrictions,
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "n_bundles": n,
            "bundle_members": member_detail,
        }
    return {"policy_version": POLICY_VERSION,
            "granularity": "multi_device_bundle",
            "association_evidence": ASSOCIATION_EVIDENCE,
            "n_bundles": len(groups),
            "views": out}


def build_corpus_views(passports: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "policy_version": POLICY_VERSION,
        "input": {"n_passports": len(passports),
                  "passport_schema": "3g.2.0"},
        "sequence_transition_selection": "reserved_for_3G.3",
        "device_window": device_window_views(passports),
        "temporal_window": temporal_window_views(passports),
        "multi_device_bundle": bundle_views(passports),
    }


# --- Phase 4: scope-complete, completeness-checked views (v2) ---------
#
# Policy 3g.2.selection.v2. Differences from v1:
#  * temporal/bundle groups are keyed by (dataset, session,
#    participant, window_index) — never participant alone.
#  * bundles declare required devices/streams explicitly; a bundle is
#    COMPLETE only when every required stream is present with matching
#    window coverage. Matching window_index alone never implies
#    completeness.
#  * association WARNING is preserved verbatim; bundles remain
#    conditional-capped and never claim synchronization.

POLICY_VERSION_V2 = "3g.2.selection.v2"
REQUIRED_BUNDLE_DEVICES = ("hand", "chest", "ankle")
REQUIRED_BUNDLE_STREAMS = ("acc16g+gyro",)  # scope.stream value

# Per-use-case device/stream requirements declared by the v2 policy.
# ``multi_device_required``: whether a multi-device bundle is even
# applicable — a single-device use case is never invalidated by
# missing optional devices. ``requires_synchronization``: whether the
# use case has a MANDATORY synchronized-fusion requirement that
# WARNING-grade temporal association can never satisfy.
USE_CASE_DEVICE_REQUIREMENTS = {
    "inertial_movement_pretraining": {
        "multi_device_required": False,
        "required_devices": (),
        "required_streams": (),
        "requires_synchronization": False,
        "rationale": "single-stream signal-quality pretraining; "
                     "multi-device fusion not required"},
    "human_activity_learning": {
        "multi_device_required": True,
        "required_devices": REQUIRED_BUNDLE_DEVICES,
        "required_streams": REQUIRED_BUNDLE_STREAMS,
        "requires_synchronization": False,
        "rationale": "activity evidence benefits from all wearable "
                     "streams but does not mandate sample-exact sync"},
    "action_sequence_learning": {
        "multi_device_required": True,
        "required_devices": REQUIRED_BUNDLE_DEVICES,
        "required_streams": REQUIRED_BUNDLE_STREAMS,
        "requires_synchronization": False,
        "rationale": "ordering evidence across streams; association "
                     "WARNING remains a restriction, not a blocker"},
    "robot_behavior_cloning": {
        "multi_device_required": True,
        "required_devices": REQUIRED_BUNDLE_DEVICES,
        "required_streams": REQUIRED_BUNDLE_STREAMS,
        "requires_synchronization": False,
        "rationale": "embodiment-scoped; human wearable bundles are "
                     "already BLOCKED by scope policy"},
    "contact_aware_manipulation": {
        "multi_device_required": True,
        "required_devices": REQUIRED_BUNDLE_DEVICES,
        "required_streams": REQUIRED_BUNDLE_STREAMS,
        "requires_synchronization": True,
        "rationale": "contact/timing claims require synchronized "
                     "fusion; WARNING association cannot satisfy "
                     "this mandatory requirement"},
}


def _scope_dims(p: Dict[str, Any]) -> Dict[str, str]:
    """7-dimension scope identity; unavailable dims are explicit
    'unknown'. Mirrors obs_graph.scope_identity without importing
    3G.3 (selection must stay usable standalone)."""
    scope = p.get("scope", {})
    emb = p.get("embodiment", {}) or {}
    return {
        "dataset_id": scope.get("dataset") or "unknown",
        "dataset_version": (scope.get("dataset_version")
                            or p.get("dataset_version")
                            or "unknown"),
        "session_id": scope.get("session") or "unknown",
        "participant_id": scope.get("participant") or "unknown",
        "embodiment_id": (emb.get("type")
                          or scope.get("embodiment") or "unknown"),
        "device_id": scope.get("device") or "unknown",
        "stream_id": scope.get("stream") or "unknown",
    }


def _temporal_groups_v2(passports: List[Dict[str, Any]]
                        ) -> Dict[tuple, Dict[str, Dict[str, Any]]]:
    """Groups keyed by scope identity EXCLUDING device/stream (those
    are the grouped member dimensions) plus window_index."""
    groups: Dict[tuple, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for p in passports:
        ident = _scope_dims(p)
        key = (ident["dataset_id"], ident["dataset_version"],
               ident["session_id"], ident["participant_id"],
               ident["embodiment_id"], p["segment"]["window_index"])
        groups[key][ident["device_id"]] = p
    return groups


def _bundle_completeness(devs: Dict[str, Dict[str, Any]],
                         required_devices=REQUIRED_BUNDLE_DEVICES,
                         required_streams=REQUIRED_BUNDLE_STREAMS
                         ) -> Dict[str, Any]:
    """Deterministic completeness check for one scope-grouped window.
    Requirements come from the use-case profile — never assumed."""
    missing = [d for d in required_devices if d not in devs]
    present = sorted(devs)
    extra = [d for d in present if d not in required_devices]
    stream_ids = {_scope_dims(devs[d])["stream_id"] for d in present}
    stream_ok = all(isinstance(s, str) and s for s in stream_ids)
    missing_streams = [s for s in required_streams
                       if s not in stream_ids]
    n_samples = {devs[d]["segment"].get("n_samples") for d in present}
    window_coverage_ok = len(n_samples) <= 1
    complete = (not missing and not extra and window_coverage_ok
                and stream_ok and not missing_streams)
    return {
        "complete": complete,
        "required_devices": list(required_devices),
        "required_streams": list(required_streams),
        "present_devices": present,
        "missing_devices": missing,
        "unexpected_devices": extra,
        "missing_streams": missing_streams,
        "member_streams": {d: _scope_dims(devs[d])["stream_id"]
                           for d in present},
        "window_coverage_ok": window_coverage_ok,
        "n_samples_per_device": {d: devs[d]["segment"].get("n_samples")
                                 for d in present},
        "note": ("completeness requires every required device stream "
                 "declared by the use-case profile with matching "
                 "window coverage; matching window indices alone "
                 "never imply completeness"),
    }


def temporal_window_views_v2(passports: List[Dict[str, Any]]
                             ) -> Dict[str, Any]:
    """Granularity B v2: groups keyed by full scope identity."""
    groups = _temporal_groups_v2(passports)
    out: Dict[str, Any] = {}
    for uc in spec.USE_CASES:
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        member_detail = {}
        for (ds_id, ds_ver, sess, subj, emb, widx), devs in \
                sorted(groups.items()):
            twid = (f"tw:{ds_id}:{ds_ver}:{sess}:{subj}:{emb}:"
                    f"w{widx:05d}")
            vs = {d: devs[d]["use_case_verdicts"][uc]["verdict"]
                  for d in sorted(devs)}
            agg = _worst_verdict(vs.values())
            buckets[_bucket_for(agg)].append(twid)
            member_detail[twid] = {
                "dataset_id": ds_id, "dataset_version": ds_ver,
                "session_id": sess, "participant_id": subj,
                "embodiment_id": emb, "window_index": widx,
                "devices": vs,
                "n_devices_present": len(devs)}
        n = len(groups)
        out[uc] = {
            "granularity": "temporal_window",
            "policy_version": POLICY_VERSION_V2,
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "aggregation": "worst_of_device_verdicts",
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "n_temporal_windows": n,
            "member_verdicts": member_detail,
        }
    return {"policy_version": POLICY_VERSION_V2,
            "granularity": "temporal_window",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "n_temporal_windows": len(groups),
            "views": out}


def bundle_views_v2(passports: List[Dict[str, Any]]
                    ) -> Dict[str, Any]:
    """Granularity C v2: completeness-checked multi-device bundles.

    A bundle is COMPLETE only when all required device streams are
    present with consistent window coverage. Incomplete bundles keep
    their worst-of verdict aggregation but are flagged
    ``completeness: INCOMPLETE`` with explicit missing/unexpected
    devices and carry an additional restriction; they are never
    presented as complete multi-device evidence. Association WARNING
    is preserved: bundle verdicts remain capped at CONDITIONAL.
    """
    groups = _temporal_groups_v2(passports)
    assoc = ASSOCIATION_EVIDENCE["status"]
    out: Dict[str, Any] = {}
    for uc in spec.USE_CASES:
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        restrictions: Dict[str, List[str]] = {}
        member_detail = {}
        for (ds_id, ds_ver, sess, subj, emb, widx), devs in \
                sorted(groups.items()):
            req = USE_CASE_DEVICE_REQUIREMENTS[uc]
            bid = (f"bundle:{ds_id}:{ds_ver}:{sess}:{subj}:{emb}:"
                   f"w{widx:05d}")
            members = {d: devs[d]["segment_id"] for d in sorted(devs)}
            vs = {d: devs[d]["use_case_verdicts"][uc]["verdict"]
                  for d in sorted(devs)}
            comp = _bundle_completeness(
                devs, req["required_devices"],
                req["required_streams"])
            if assoc == "NOT_ASSESSED":
                agg = "BLOCKED_NOT_ESTABLISHED"
            elif req["requires_synchronization"] and \
                    assoc != "PASS":
                # WARNING association can never satisfy a mandatory
                # synchronized-fusion requirement
                agg = "BLOCKED_NOT_ESTABLISHED"
            else:
                agg = _worst_verdict(vs.values())
                if agg == "ADMISSIBLE" and assoc != "PASS":
                    agg = "CONDITIONAL"
            b = _bucket_for(agg)
            buckets[b].append(bid)
            member_detail[bid] = {
                "dataset_id": ds_id, "dataset_version": ds_ver,
                "session_id": sess, "participant_id": subj,
                "embodiment_id": emb, "window_index": widx,
                "members": members,
                "device_verdicts": vs,
                "multi_device_required":
                    req["multi_device_required"],
                "requires_synchronization":
                    req["requires_synchronization"],
                "completeness": comp}
            if agg == "CONDITIONAL":
                restrictions[bid] = [
                    "multi_device_association: shared acquisition "
                    "timeline, per-device rates unverified (<0.4% "
                    "caveat)"]
                if req["multi_device_required"] and \
                        not comp["complete"]:
                    restrictions[bid].append(
                        "bundle_incomplete: missing devices "
                        f"{comp['missing_devices']}; not complete "
                        "multi-device evidence")
                for d, v in vs.items():
                    if v == "CONDITIONAL":
                        restrictions[bid] += [
                            f"{d}: {r}" for r in
                            _restrictions_for(devs[d], uc)]
        n = len(groups)
        out[uc] = {
            "granularity": "multi_device_bundle",
            "policy_version": POLICY_VERSION_V2,
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "use_case_device_requirements":
                USE_CASE_DEVICE_REQUIREMENTS,
            "association_evidence": ASSOCIATION_EVIDENCE,
            "aggregation": ("worst_of_device_verdicts; capped at "
                            "CONDITIONAL while association != PASS; "
                            "incomplete bundles flagged, never "
                            "complete"),
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "conditional_restrictions": restrictions,
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "n_bundles": n,
            "bundle_members": member_detail,
        }
    return {"policy_version": POLICY_VERSION_V2,
            "granularity": "multi_device_bundle",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "use_case_device_requirements":
                USE_CASE_DEVICE_REQUIREMENTS,
            "association_evidence": ASSOCIATION_EVIDENCE,
            "n_bundles": len(groups),
            "views": out}


def build_corpus_views_v2(passports: List[Dict[str, Any]]
                          ) -> Dict[str, Any]:
    return {
        "policy_version": POLICY_VERSION_V2,
        "supersedes": POLICY_VERSION,
        "input": {"n_passports": len(passports),
                  "passport_schema": "3g.2.0"},
        "device_window": device_window_views(passports),
        "temporal_window": temporal_window_views_v2(passports),
        "multi_device_bundle": bundle_views_v2(passports),
    }


# --- Correction 3: topology & completeness hardening (v3) -------------
#
# Policy 3g.2.selection.v3. v1/v2 remain frozen above for historical
# reproduction. v3 corrections:
#  * identity uses the SAME canonical helpers as authoritative G_obs
#    (obs_graph.scope_identity / scope_identity_conflicts /
#    SCOPE_IDENTITY_DIMS / UNKNOWN_SCOPE_DIM) — no second drifting
#    implementation. Shared "unknown" values are never proof that
#    records belong together; groups with missing required identity
#    dims or conflicting aliases are retained but can never produce
#    an ADMISSIBLE temporal-window or bundle verdict.
#  * membership granularity is (device_id, stream_id) — multiple
#    streams per device are preserved, never overwritten; duplicate
#    or conflicting membership is detected and fails closed.
#  * use-case requirements are declared PER DEVICE (required vs
#    optional streams); the v2 global stream list survives only as
#    derived metadata.
#  * sample coverage is validated per required member: n_samples must
#    exist, be a non-bool positive int, equal the parsed-row span when
#    row bounds are present, and be consistent across required members
#    when the profile demands equal coverage. Missing counts are never
#    "consistent".
#  * an incomplete mandatory bundle is BLOCKED_NOT_ESTABLISHED —
#    member verdicts can no longer keep it CONDITIONAL/ADMISSIBLE.

POLICY_VERSION_V3 = "3g.2.selection.v3"

# Grouping dims shared by every member of a temporal window / bundle
# (device_id and stream_id are member dimensions, not group dims).
_GROUP_IDENTITY_DIMS = ("dataset_id", "dataset_version", "session_id",
                        "participant_id", "embodiment_id")
# Identity dims that must be KNOWN for a group to be admissible-
# eligible. dataset_version keeps the documented G_obs exemption
# (compatibility attribute, legitimately "unknown" for PAMAP2);
# device_id/stream_id are member-level requirements handled by the
# completeness evaluator.
_REQUIRED_KNOWN_DIMS = ("dataset_id", "session_id", "participant_id",
                        "embodiment_id")

# Per-use-case, per-device stream requirements. Stream identifiers
# are the actual passport scope.stream values ("acc16g+gyro" for all
# three PAMAP2 IMU devices) — never invented or renamed.
# ``role``: "required" | "optional". ``required_streams`` must be
# present (exactly one unambiguous member each) for bundle
# completeness; ``optional_streams`` may be present but are never
# required. Streams outside both lists are reported as
# ``unexpected_streams`` (informational, non-blocking).
DEVICE_STREAM_REQUIREMENTS = {
    "hand": {"required_streams": ("acc16g+gyro",),
             "optional_streams": ()},
    "chest": {"required_streams": ("acc16g+gyro",),
              "optional_streams": ()},
    "ankle": {"required_streams": ("acc16g+gyro",),
              "optional_streams": ()},
}

USE_CASE_DEVICE_REQUIREMENTS_V3 = {
    "inertial_movement_pretraining": {
        "multi_device_required": False,
        "requires_synchronization": False,
        "equal_sample_coverage_required": False,
        "required_devices": {},
        "optional_devices": {"hand": "optional", "chest": "optional",
                             "ankle": "optional"},
        "rationale": "single-stream signal-quality pretraining; "
                     "multi-device fusion not required; all devices "
                     "optional"},
    "human_activity_learning": {
        "multi_device_required": True,
        "requires_synchronization": False,
        "equal_sample_coverage_required": True,
        "required_devices": {"hand": "required", "chest": "required",
                             "ankle": "required"},
        "optional_devices": {},
        "rationale": "activity evidence benefits from all wearable "
                     "streams but does not mandate sample-exact sync"},
    "action_sequence_learning": {
        "multi_device_required": True,
        "requires_synchronization": False,
        "equal_sample_coverage_required": True,
        "required_devices": {"hand": "required", "chest": "required",
                             "ankle": "required"},
        "optional_devices": {},
        "rationale": "ordering evidence across streams; association "
                     "WARNING remains a restriction, not a blocker"},
    "robot_behavior_cloning": {
        "multi_device_required": True,
        "requires_synchronization": False,
        "equal_sample_coverage_required": True,
        "required_devices": {"hand": "required", "chest": "required",
                             "ankle": "required"},
        "optional_devices": {},
        "rationale": "embodiment-scoped; human wearable bundles are "
                     "already BLOCKED by scope policy"},
    "contact_aware_manipulation": {
        "multi_device_required": True,
        "requires_synchronization": True,
        "equal_sample_coverage_required": True,
        "required_devices": {"hand": "required", "chest": "required",
                             "ankle": "required"},
        "optional_devices": {},
        "rationale": "contact/timing claims require synchronized "
                     "fusion; WARNING association cannot satisfy "
                     "this mandatory requirement"},
}


def _member_label(device_id: str, stream_id: str) -> str:
    return f"{device_id}/{stream_id}"


def _group_identity_status(group_members_conflicts,
                           first_ident: Dict[str, str]) -> Dict[str, Any]:
    """Group-level identity admissibility: every REQUIRED_KNOWN_DIM
    must be known (dataset_version exempt, matching G_obs edge
    semantics) and no member may carry conflicting identity aliases."""
    missing = [d for d in _REQUIRED_KNOWN_DIMS
               if first_ident.get(d) in (None, _obs_graph
                                         .UNKNOWN_SCOPE_DIM)]
    conflicting = sorted({dim for dims in
                          group_members_conflicts.values()
                          for dim in dims})
    ambiguous_members = sorted(group_members_conflicts)
    ok = not missing and not conflicting
    return {"identity_ok": ok,
            "missing_identity_dims": missing,
            "conflicting_identity_dims": conflicting,
            "ambiguous_members": ambiguous_members,
            "dataset_version": first_ident.get("dataset_version")}


def _temporal_groups_v3(passports: List[Dict[str, Any]]
                        ) -> Dict[tuple, Dict[str, Any]]:
    """v3 grouping: key = 5 shared identity dims + window_index;
    membership = (device_id, stream_id) -> [passports] (lists, never
    overwritten). Deterministic member order by
    (device, stream, segment_id)."""
    groups: Dict[tuple, Dict[str, Any]] = {}
    for p in passports:
        ident = _obs_graph.scope_identity(p)
        key = tuple(ident[d] for d in _GROUP_IDENTITY_DIMS) + (
            p["segment"]["window_index"],)
        g = groups.get(key)
        if g is None:
            g = {"key": key, "identity": dict(ident),
                 "members": {}, "conflicts": {}}
            groups[key] = g
        mk = (ident["device_id"], ident["stream_id"])
        g["members"].setdefault(mk, []).append(p)
        cf = _obs_graph.scope_identity_conflicts(p)
        if cf:
            g["conflicts"][p.get("segment_id")] = cf
    for g in groups.values():
        for mk in g["members"]:
            g["members"][mk].sort(key=lambda p: p["segment_id"])
    return groups


def _member_issues(member_passports: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-(device,stream) member diagnostics."""
    ids = [p.get("segment_id") for p in member_passports]
    dev = _obs_graph.scope_identity(member_passports[0])["device_id"]
    stm = _obs_graph.scope_identity(member_passports[0])["stream_id"]
    unknown_member = dev == _obs_graph.UNKNOWN_SCOPE_DIM or \
        stm == _obs_graph.UNKNOWN_SCOPE_DIM
    return {
        "segment_ids": ids,
        "n_passports": len(member_passports),
        "duplicate_or_conflicting": len(member_passports) > 1,
        "unknown_device_or_stream": unknown_member,
        "valid_required_member": (not unknown_member
                                  and len(member_passports) == 1),
    }


def _sample_coverage(member_passports: List[Dict[str, Any]]
                     ) -> Dict[str, Any]:
    """Validate n_samples / row bounds for ONE required member.

    Fails closed: missing, non-int, bool, non-positive, span-mismatch
    or out-of-bounds values invalidate coverage. Missing row bounds
    are reported as 'unavailable' — distinguished from validated."""
    p = member_passports[0]
    seg = p.get("segment", {})
    ns = seg.get("n_samples")
    problems = []
    if not isinstance(ns, int) or isinstance(ns, bool):
        problems.append("n_samples_missing_or_non_integer")
    elif ns <= 0:
        problems.append("n_samples_non_positive")
    rs, re_ = seg.get("row_start"), seg.get("row_end_exclusive")
    bounds_state = "unavailable"
    bounds_ok = None
    if isinstance(rs, int) and not isinstance(rs, bool) and \
            isinstance(re_, int) and not isinstance(re_, bool):
        bounds_state = "present"
        bounds_ok = True
        if rs < 0:
            problems.append("row_start_negative"); bounds_ok = False
        if re_ <= rs:
            problems.append("row_end_not_after_start"); bounds_ok = False
        if isinstance(ns, int) and not isinstance(ns, bool) and \
                ns != re_ - rs:
            problems.append("n_samples_span_mismatch"); bounds_ok = False
    coverage_ok = not problems
    return {"n_samples": ns if isinstance(ns, int)
            and not isinstance(ns, bool) else None,
            "row_start": rs, "row_end_exclusive": re_,
            "row_bounds": bounds_state,
            "row_bounds_valid": bounds_ok,
            "coverage_ok": coverage_ok,
            "problems": problems}


def _bundle_completeness_v3(group: Dict[str, Any],
                            req: Dict[str, Any]
                            ) -> Dict[str, Any]:
    """Per-device/per-stream completeness for one temporal group.

    Required members must exist as exactly-one unambiguous
    (device,stream) membership with valid sample coverage; optional
    members never gate; unexpected devices/streams are reported but
    non-blocking; duplicate/ambiguous required members fail closed."""
    members = group["members"]
    member_diag = {}
    for (d, s), ps in sorted(members.items()):
        lbl = _member_label(d, s)
        diag = _member_issues(ps)
        diag["sample_coverage"] = _sample_coverage(ps)
        member_diag[lbl] = diag
    present_devices = sorted({d for (d, _s) in members})
    required_devices = sorted(req["required_devices"])
    optional_devices = sorted(req["optional_devices"])
    missing_devices = [d for d in required_devices
                       if d not in present_devices]
    unexpected_devices = [d for d in present_devices
                          if d not in required_devices
                          and d not in optional_devices]

    # device -> declared stream contract (DEVICE_STREAM_REQUIREMENTS
    # is the corpus-level contract; use-case device roles gate which
    # devices are required)
    missing_required_members = []
    ambiguous_required_members = []
    invalid_required_members = []
    unexpected_streams = {}
    per_member_coverage = {}
    required_member_labels = []

    for dev in required_devices:
        contract = DEVICE_STREAM_REQUIREMENTS.get(dev, {})
        req_streams = set(contract.get("required_streams", ()))
        opt_streams = set(contract.get("optional_streams", ()))
        present_streams = {s for (d, s) in members if d == dev}
        for s in sorted(req_streams):
            label = _member_label(dev, s)
            required_member_labels.append(label)
            ps = members.get((dev, s))
            if ps is None:
                missing_required_members.append(label)
                continue
            diag = member_diag[label]
            if diag["duplicate_or_conflicting"]:
                ambiguous_required_members.append(label)
                continue
            if diag["unknown_device_or_stream"]:
                invalid_required_members.append(label)
                continue
            cov = diag["sample_coverage"]
            per_member_coverage[label] = cov
            if not cov["coverage_ok"]:
                invalid_required_members.append(label)
        for s in sorted(present_streams - req_streams - opt_streams):
            unexpected_streams.setdefault(dev, []).append(s)

    # optional devices: report their streams, never gate
    for dev in optional_devices:
        if dev in present_devices:
            contract = DEVICE_STREAM_REQUIREMENTS.get(dev, {})
            known = (set(contract.get("required_streams", ()))
                     | set(contract.get("optional_streams", ())))
            for s in sorted({s for (d, s) in members
                             if d == dev} - known):
                unexpected_streams.setdefault(dev, []).append(s)

    # equal-coverage consistency across VALID required members
    coverage_counts = [c["n_samples"] for c in
                       per_member_coverage.values()
                       if c["coverage_ok"]]
    coverage_mismatched = False
    if req.get("equal_sample_coverage_required") and \
            len(coverage_counts) > 1 and \
            len(set(coverage_counts)) > 1:
        coverage_mismatched = True

    identity = _group_identity_status(group["conflicts"],
                                      group["identity"])
    complete = (not missing_devices
                and not missing_required_members
                and not ambiguous_required_members
                and not invalid_required_members
                and not coverage_mismatched
                and identity["identity_ok"])
    return {
        "complete": complete,
        "identity": identity,
        "required_devices": required_devices,
        "optional_devices": optional_devices,
        "present_devices": present_devices,
        "missing_devices": missing_devices,
        "unexpected_devices": unexpected_devices,
        "required_members": required_member_labels,
        "missing_required_members": missing_required_members,
        "ambiguous_required_members": ambiguous_required_members,
        "invalid_required_members": invalid_required_members,
        "unexpected_streams": unexpected_streams,
        "member_diagnostics": member_diag,
        "sample_coverage": per_member_coverage,
        "coverage_mismatched": coverage_mismatched,
        "n_samples_per_member": {lbl: c["n_samples"] for lbl, c in
                                 per_member_coverage.items()},
        "row_spans": {lbl: {"row_start": c["row_start"],
                            "row_end_exclusive":
                                c["row_end_exclusive"],
                            "row_bounds": c["row_bounds"]}
                      for lbl, c in per_member_coverage.items()},
        "note": ("completeness requires every required (device,stream) "
                 "member present exactly once with valid sample "
                 "coverage and known group identity; matching "
                 "window_index alone never implies completeness"),
    }


def _member_verdicts(group: Dict[str, Any], uc: str
                     ) -> Dict[str, str]:
    """Worst use-case verdict per (device,stream) member."""
    vs = {}
    for (d, s), ps in sorted(group["members"].items()):
        vs[_member_label(d, s)] = _worst_verdict(
            p["use_case_verdicts"][uc]["verdict"] for p in ps)
    return vs


def _group_verdict_base(group: Dict[str, Any], uc: str,
                        req: Dict[str, Any],
                        comp: Dict[str, Any],
                        assoc: str,
                        bundle_gates: bool = True
                        ) -> tuple:
    """Shared verdict logic.

    Returns (agg_verdict, gate_reasons). With ``bundle_gates`` (bundle
    granularity): association NOT_ASSESSED -> BLOCKED; mandatory
    synchronization unmet -> BLOCKED; identity incomplete/conflicted ->
    BLOCKED; mandatory bundle incomplete -> BLOCKED; else worst-of
    member verdicts capped at CONDITIONAL while association != PASS.
    Temporal windows (``bundle_gates=False``) apply ONLY the identity
    gate on top of worst-of member verdicts — they never claim
    multi-device completeness or synchronization."""
    reasons = []
    if bundle_gates:
        if assoc == "NOT_ASSESSED":
            return "BLOCKED_NOT_ESTABLISHED", \
                ["association_not_assessed"]
        if req["requires_synchronization"] and assoc != "PASS":
            return "BLOCKED_NOT_ESTABLISHED", \
                ["synchronization_required_but_association_warning"]
    ident = comp["identity"]
    if not ident["identity_ok"]:
        if ident["missing_identity_dims"]:
            reasons.append("missing_identity_dims:"
                           + ",".join(ident["missing_identity_dims"]))
        if ident["conflicting_identity_dims"]:
            reasons.append("conflicting_identity_dims:"
                           + ",".join(ident["conflicting_identity_dims"]))
        return "BLOCKED_NOT_ESTABLISHED", reasons
    if bundle_gates and req["multi_device_required"] and \
            not comp["complete"]:
        if comp["missing_devices"]:
            reasons.append("missing_devices:"
                           + ",".join(comp["missing_devices"]))
        if comp["missing_required_members"]:
            reasons.append("missing_required_members:"
                           + ",".join(comp["missing_required_members"]))
        if comp["ambiguous_required_members"]:
            reasons.append("ambiguous_required_members:"
                           + ",".join(comp["ambiguous_required_members"]))
        if comp["invalid_required_members"]:
            reasons.append("invalid_required_members:"
                           + ",".join(comp["invalid_required_members"]))
        if comp["coverage_mismatched"]:
            reasons.append("sample_coverage_mismatch")
        return "BLOCKED_NOT_ESTABLISHED", reasons
    all_vs = list(_member_verdicts(group, uc).values())
    agg = _worst_verdict(all_vs) if all_vs else \
        "BLOCKED_NOT_ESTABLISHED"
    if bundle_gates and agg == "ADMISSIBLE" and assoc != "PASS":
        agg = "CONDITIONAL"
    return agg, reasons


def _group_label(key: tuple) -> str:
    ds_id, ds_ver, sess, subj, emb, widx = key
    return (f"{ds_id}:{ds_ver}:{sess}:{subj}:{emb}:"
            f"w{widx:05d}")


def temporal_window_views_v3(passports: List[Dict[str, Any]]
                             ) -> Dict[str, Any]:
    """Granularity B v3: scope-grouped temporal windows with
    stream-level membership and explicit identity status.

    A temporal window never implies all devices/streams are present;
    member identity and completeness information are explicit. Groups
    with missing required identity dims or conflicting aliases are
    retained but capped at BLOCKED_NOT_ESTABLISHED."""
    groups = _temporal_groups_v3(passports)
    assoc = ASSOCIATION_EVIDENCE["status"]
    out: Dict[str, Any] = {}
    for uc in spec.USE_CASES:
        req = USE_CASE_DEVICE_REQUIREMENTS_V3[uc]
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        member_detail = {}
        for key, g in sorted(groups.items()):
            gl = _group_label(key)
            twid = f"tw:{gl}"
            comp = _bundle_completeness_v3(g, req)
            vs = _member_verdicts(g, uc)
            agg, reasons = _group_verdict_base(g, uc, req, comp,
                                               assoc,
                                               bundle_gates=False)
            buckets[_bucket_for(agg)].append(twid)
            member_detail[twid] = {
                "dataset_id": key[0], "dataset_version": key[1],
                "session_id": key[2], "participant_id": key[3],
                "embodiment_id": key[4], "window_index": key[5],
                "member_streams": {lbl: d["segment_ids"]
                                   for lbl, d in sorted(
                                       comp["member_diagnostics"]
                                       .items())},
                "member_verdicts": vs,
                "identity": comp["identity"],
                "verdict_gate_reasons": reasons,
                "n_members": len(g["members"]),
                "n_passports": sum(len(ps) for ps in
                                   g["members"].values())}
        n = len(groups)
        out[uc] = {
            "granularity": "temporal_window",
            "policy_version": POLICY_VERSION_V3,
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "aggregation": ("worst_of_member_verdicts; "
                            "BLOCKED_NOT_ESTABLISHED when group "
                            "identity incomplete/conflicted"),
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "n_temporal_windows": n,
            "member_verdicts": member_detail,
        }
    return {"policy_version": POLICY_VERSION_V3,
            "granularity": "temporal_window",
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "n_temporal_windows": len(groups),
            "views": out}


def bundle_views_v3(passports: List[Dict[str, Any]]
                    ) -> Dict[str, Any]:
    """Granularity C v3: completeness-checked multi-device bundles.

    Differences from v2: per-device stream requirements, stream-level
    membership, validated sample coverage, identity gate, and an
    incomplete mandatory bundle is BLOCKED_NOT_ESTABLISHED (member
    verdicts cannot keep it admissible). Association WARNING is
    preserved verbatim: verdicts remain capped at CONDITIONAL and
    synchronization-requiring use cases stay BLOCKED."""
    groups = _temporal_groups_v3(passports)
    assoc = ASSOCIATION_EVIDENCE["status"]
    out: Dict[str, Any] = {}
    for uc in spec.USE_CASES:
        req = USE_CASE_DEVICE_REQUIREMENTS_V3[uc]
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        restrictions: Dict[str, List[str]] = {}
        member_detail = {}
        for key, g in sorted(groups.items()):
            gl = _group_label(key)
            bid = f"bundle:{gl}"
            comp = _bundle_completeness_v3(g, req)
            vs = _member_verdicts(g, uc)
            agg, gate_reasons = _group_verdict_base(g, uc, req,
                                                    comp, assoc)
            b = _bucket_for(agg)
            buckets[b].append(bid)
            member_detail[bid] = {
                "dataset_id": key[0], "dataset_version": key[1],
                "session_id": key[2], "participant_id": key[3],
                "embodiment_id": key[4], "window_index": key[5],
                "members": {lbl: d["segment_ids"]
                            for lbl, d in sorted(
                                comp["member_diagnostics"].items())},
                "member_verdicts": vs,
                "multi_device_required": req["multi_device_required"],
                "requires_synchronization":
                    req["requires_synchronization"],
                "completeness": comp,
                "verdict_gate_reasons": gate_reasons}
            if agg == "CONDITIONAL":
                restrictions[bid] = [
                    "multi_device_association: shared acquisition "
                    "timeline, per-device rates unverified (<0.4% "
                    "caveat)"]
                for lbl, v in vs.items():
                    if v == "CONDITIONAL":
                        restrictions[bid] += [
                            f"{lbl}: {r}" for r in
                            _member_conditional_restrictions(
                                g, lbl, uc)]
            if gate_reasons:
                restrictions.setdefault(bid, []).extend(
                    f"verdict_gate: {r}" for r in gate_reasons)
        n = len(groups)
        out[uc] = {
            "granularity": "multi_device_bundle",
            "policy_version": POLICY_VERSION_V3,
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "use_case_device_requirements":
                USE_CASE_DEVICE_REQUIREMENTS_V3,
            "device_stream_requirements":
                DEVICE_STREAM_REQUIREMENTS,
            "derived_required_devices": REQUIRED_BUNDLE_DEVICES,
            "derived_required_streams": list(
                REQUIRED_BUNDLE_STREAMS),
            "association_evidence": ASSOCIATION_EVIDENCE,
            "aggregation": ("worst_of_member_verdicts; capped at "
                            "CONDITIONAL while association != PASS; "
                            "incomplete mandatory bundles are "
                            "BLOCKED_NOT_ESTABLISHED"),
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "conditional_restrictions": restrictions,
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "n_bundles": n,
            "bundle_members": member_detail,
        }
    return {"policy_version": POLICY_VERSION_V3,
            "granularity": "multi_device_bundle",
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "use_case_device_requirements":
                USE_CASE_DEVICE_REQUIREMENTS_V3,
            "device_stream_requirements": DEVICE_STREAM_REQUIREMENTS,
            "association_evidence": ASSOCIATION_EVIDENCE,
            "n_bundles": len(groups),
            "views": out}


def _member_conditional_restrictions(group: Dict[str, Any],
                                     label: str, uc: str
                                     ) -> List[str]:
    """CONDITIONAL restrictions for one (device,stream) member —
    same dimension-WARNING semantics as v1/v2, applied per member."""
    out = []
    for (d, s), ps in group["members"].items():
        if _member_label(d, s) != label:
            continue
        gating = spec.USE_CASES[uc]["mandatory"]
        for p in ps:
            if p["use_case_verdicts"][uc]["verdict"] != "CONDITIONAL":
                continue
            for dim in gating:
                if p["dimensions"][dim]["status"] == "WARNING":
                    out.append(
                        f"{dim}: {CONDITIONAL_RESTRICTIONS[dim]}")
    return out


def build_corpus_views_v3(passports: List[Dict[str, Any]]
                          ) -> Dict[str, Any]:
    return {
        "policy_version": POLICY_VERSION_V3,
        "supersedes": POLICY_VERSION_V2,
        "correction": ("selection topology & completeness hardening: "
                       "canonical G_obs identity, stream-level "
                       "membership, per-device requirements, "
                       "validated sample coverage, completeness-gated "
                       "verdicts"),
        "input": {"n_passports": len(passports),
                  "passport_schema": "3g.2.0"},
        "device_window": device_window_views(passports),
        "temporal_window": temporal_window_views_v3(passports),
        "multi_device_bundle": bundle_views_v3(passports),
    }


# =====================================================================
# Correction 3A — selection policy v3.1 (3g.2.selection.v3.1)
#
# v3.1 corrects four audit findings against v3 while preserving every
# v3 function byte-for-byte (v3 views remain reproducible):
#
#  1. UNKNOWN-IDENTITY ISOLATION. v3 grouped passports by canonical
#     identity values directly, so unrelated passports sharing the
#     "unknown" sentinel for a missing required dimension landed in
#     ONE group (later BLOCKED, but merged). v3.1 gives every passport
#     with a missing required grouping dimension (dataset_id,
#     session_id, participant_id, embodiment_id — dataset_version
#     keeps the G_obs exemption) or conflicting identity aliases its
#     OWN deterministic isolated group keyed by a stable passport
#     fingerprint. No passport is discarded; shared "unknown" values
#     are never evidence of membership.
#
#  2. REQUIRED-VS-OPTIONAL VERDICTS. v3 aggregated worst-of over ALL
#     member passports, so an optional/unexpected INADMISSIBLE member
#     could invalidate a complete required bundle. v3.1 classifies
#     every member as required | optional | unexpected | unknown and
#     aggregates ONLY over gating members: required-slot members for
#     multi-device use cases; eligible (recognized, unambiguous)
#     members for single-device use cases. Optional/unexpected member
#     verdicts remain fully visible in member diagnostics.
#
#  3. SINGLE-DEVICE MINIMUM-MEMBER CONTRACT. inertial_movement_
#     pretraining now declares min_valid_members=1: at least one
#     recognized, unambiguous member with valid positive-integer
#     n_samples (row-span validated when bounds exist) must qualify,
#     else BLOCKED_NOT_ESTABLISHED. It does NOT require all three
#     devices. ASSOCIATION_EVIDENCE concerns cross-device fusion on a
#     shared acquisition timeline; for single-device signal use it is
#     not applicable, so the profile declares association_applies=
#     False and the WARNING cap / NOT_ASSESSED gate do not apply.
#     Multi-device profiles keep association_applies=True.
#
#  4. TEMPORAL-WINDOW DUPLICATE GATE. v3 only gated duplicates at
#     bundle granularity. v3.1 applies ambiguity semantics at BOTH
#     granularities: a duplicated required-slot member forces the
#     temporal window to BLOCKED_NOT_ESTABLISHED; duplicates on
#     optional/unexpected members are reported but cannot poison
#     sufficient required evidence.
#
#  5. REQUIREMENT-CONTRACT VALIDATION. A required device without a
#     valid DEVICE_STREAM_REQUIREMENTS contract (missing, no required
#     streams, or required/optional stream conflict) now fails closed
#     with explicit contract_errors diagnostics instead of being
#     silently treated as complete.
#
# All v3 entry points (temporal_window_views_v3, bundle_views_v3,
# build_corpus_views_v3, POLICY_VERSION_V3) are UNCHANGED.

POLICY_VERSION_V3_1 = "3g.2.selection.v3.1"

# v3.1 use-case requirements: identical device/stream contracts to
# v3 plus the new explicit fields ``min_valid_members`` (minimum
# qualifying members for non-multi-device profiles) and
# ``association_applies`` (whether cross-device association evidence
# gates this use case).
USE_CASE_DEVICE_REQUIREMENTS_V3_1 = {
    uc: dict(req,
             min_valid_members=1 if uc ==
             "inertial_movement_pretraining" else 0,
             association_applies=uc != "inertial_movement_pretraining")
    for uc, req in USE_CASE_DEVICE_REQUIREMENTS_V3.items()}
USE_CASE_DEVICE_REQUIREMENTS_V3_1[
    "inertial_movement_pretraining"]["rationale"] += (
    "; v3.1: min_valid_members=1 (any one recognized unambiguous "
    "member with valid coverage qualifies); association_applies="
    "False — ASSOCIATION_EVIDENCE measures cross-device fusion on a "
    "shared acquisition timeline and does not restrict single-"
    "device signal use")


def _passport_fingerprint(p: Dict[str, Any]) -> str:
    """Deterministic stable fingerprint for an isolated group:
    segment_id when present, else a content hash of the passport."""
    sid = p.get("segment_id")
    if sid:
        return str(sid)
    return "sha256:" + hashlib.sha256(
        json.dumps(p, sort_keys=True, default=str)
        .encode("utf-8")).hexdigest()[:24]


def _temporal_groups_v3_1(passports: List[Dict[str, Any]]
                          ) -> Dict[Any, Dict[str, Any]]:
    """v3.1 grouping: identical canonical grouping to v3 for
    well-formed passports, PLUS per-passport isolation for any
    passport with a missing required identity dimension or
    conflicting identity aliases.

    Isolated groups are keyed by ('__isolated__', fingerprint) — a
    stable passport/segment identifier — so unrelated passports can
    never merge through a shared 'unknown' sentinel. Every isolated
    group retains its identity diagnostics and remains
    BLOCKED_NOT_ESTABLISHED via the identity gate."""
    groups: Dict[Any, Dict[str, Any]] = {}
    for p in passports:
        ident = _obs_graph.scope_identity(p)
        cf = _obs_graph.scope_identity_conflicts(p)
        missing = [d for d in _REQUIRED_KNOWN_DIMS
                   if ident.get(d) in (None,
                                       _obs_graph.UNKNOWN_SCOPE_DIM)]
        if missing or cf:
            fp = _passport_fingerprint(p)
            key = ("__isolated__", fp)
            isolated = True
        else:
            key = tuple(ident[d] for d in _GROUP_IDENTITY_DIMS) + (
                p["segment"]["window_index"],)
            isolated = False
        g = groups.get(key)
        if g is None:
            g = {"key": key, "identity": dict(ident),
                 "members": {}, "conflicts": {},
                 "isolated": isolated,
                 "isolation_reasons": (
                     (["missing_identity_dims:" + ",".join(missing)]
                      if missing else [])
                     + (["conflicting_identity_dims"] if cf else []))}
            if isolated:
                g["label"] = f"iso:{fp}"
                g["ident6"] = tuple(
                    ident[d] for d in _GROUP_IDENTITY_DIMS) + (
                    p["segment"]["window_index"],)
            else:
                g["label"] = _group_label(key)
                g["ident6"] = key
            groups[key] = g
        mk = (ident["device_id"], ident["stream_id"])
        g["members"].setdefault(mk, []).append(p)
        if cf:
            g["conflicts"][p.get("segment_id")] = cf
    for g in groups.values():
        for mk in g["members"]:
            g["members"][mk].sort(key=lambda p: p["segment_id"])
    return groups


def _member_role(device_id: str, stream_id: str,
                 req: Dict[str, Any]) -> str:
    """Classify one (device,stream) member relative to a use-case
    requirement contract: 'required' | 'optional' | 'unexpected' |
    'unknown'. Only recognized contract members of declared devices
    can be required or optional; everything else is unexpected or
    unknown and can never satisfy a required slot."""
    unk = _obs_graph.UNKNOWN_SCOPE_DIM
    if device_id in (None, unk) or stream_id in (None, unk):
        return "unknown"
    contract = DEVICE_STREAM_REQUIREMENTS.get(device_id)
    if contract is None:
        return "unexpected"
    req_streams = set(contract.get("required_streams", ()))
    opt_streams = set(contract.get("optional_streams", ()))
    if stream_id not in req_streams | opt_streams:
        return "unexpected"
    if device_id in req["required_devices"]:
        return ("required" if stream_id in req_streams
                else "optional")
    if device_id in req["optional_devices"]:
        return "optional"
    return "unexpected"


def _requirement_contract_errors(req: Dict[str, Any]
                                 ) -> List[str]:
    """Fail-closed validation of the requirement contract itself:
    every required device must have a DEVICE_STREAM_REQUIREMENTS
    contract declaring >=1 required stream with no required/optional
    stream conflict."""
    errors = []
    for dev in sorted(req["required_devices"]):
        contract = DEVICE_STREAM_REQUIREMENTS.get(dev)
        if contract is None:
            errors.append(f"missing_contract:{dev}")
            continue
        rs = set(contract.get("required_streams", ()))
        os_ = set(contract.get("optional_streams", ()))
        if not rs:
            errors.append(f"no_required_streams:{dev}")
        if rs & os_:
            errors.append(f"stream_role_conflict:{dev}")
    return errors


def _bundle_completeness_v3_1(group: Dict[str, Any],
                              req: Dict[str, Any]
                              ) -> Dict[str, Any]:
    """v3.1 completeness: v3 checks PLUS per-member roles, eligible/
    qualifying member accounting for the single-device minimum-
    member contract, and requirement-contract validation."""
    members = group["members"]
    member_diag = {}
    for (d, s), ps in sorted(members.items()):
        lbl = _member_label(d, s)
        diag = _member_issues(ps)
        diag["sample_coverage"] = _sample_coverage(ps)
        diag["role"] = _member_role(d, s, req)
        diag["eligible"] = (diag["role"] in ("required", "optional")
                            and not diag["unknown_device_or_stream"]
                            and not diag["duplicate_or_conflicting"])
        member_diag[lbl] = diag
    present_devices = sorted({d for (d, _s) in members})
    required_devices = sorted(req["required_devices"])
    optional_devices = sorted(req["optional_devices"])
    missing_devices = [d for d in required_devices
                       if d not in present_devices]
    unexpected_devices = [d for d in present_devices
                          if d not in required_devices
                          and d not in optional_devices]

    contract_errors = _requirement_contract_errors(req)

    missing_required_members = []
    ambiguous_required_members = []
    invalid_required_members = []
    unexpected_streams = {}
    per_member_coverage = {}
    required_member_labels = []

    for dev in required_devices:
        contract = DEVICE_STREAM_REQUIREMENTS.get(dev)
        if contract is None:
            continue  # contract_errors already records the failure
        req_streams = set(contract.get("required_streams", ()))
        opt_streams = set(contract.get("optional_streams", ()))
        present_streams = {s for (d, s) in members if d == dev}
        for s in sorted(req_streams):
            label = _member_label(dev, s)
            required_member_labels.append(label)
            ps = members.get((dev, s))
            if ps is None:
                missing_required_members.append(label)
                continue
            diag = member_diag[label]
            if diag["duplicate_or_conflicting"]:
                ambiguous_required_members.append(label)
                continue
            if diag["unknown_device_or_stream"]:
                invalid_required_members.append(label)
                continue
            cov = diag["sample_coverage"]
            per_member_coverage[label] = cov
            if not cov["coverage_ok"]:
                invalid_required_members.append(label)
        for s in sorted(present_streams - req_streams - opt_streams):
            unexpected_streams.setdefault(dev, []).append(s)

    for dev in optional_devices:
        if dev in present_devices:
            contract = DEVICE_STREAM_REQUIREMENTS.get(dev, {})
            known = (set(contract.get("required_streams", ()))
                     | set(contract.get("optional_streams", ())))
            for s in sorted({s for (d, s) in members
                             if d == dev} - known):
                unexpected_streams.setdefault(dev, []).append(s)

    coverage_counts = [c["n_samples"] for c in
                       per_member_coverage.values()
                       if c["coverage_ok"]]
    coverage_mismatched = False
    if req.get("equal_sample_coverage_required") and \
            len(coverage_counts) > 1 and \
            len(set(coverage_counts)) > 1:
        coverage_mismatched = True

    # single-device minimum-member contract: count members that are
    # eligible (recognized role, unambiguous, known device/stream)
    # AND have valid sample coverage.
    min_required = int(req.get("min_valid_members", 0) or 0)
    qualifying_members = sorted(
        lbl for lbl, d in member_diag.items()
        if d["eligible"] and d["sample_coverage"]["coverage_ok"])
    n_qualifying = len(qualifying_members)
    min_members_met = (n_qualifying >= min_required
                       if min_required else True)

    identity = _group_identity_status(group["conflicts"],
                                      group["identity"])
    if req["multi_device_required"]:
        complete = (not missing_devices
                    and not missing_required_members
                    and not ambiguous_required_members
                    and not invalid_required_members
                    and not coverage_mismatched
                    and not contract_errors
                    and identity["identity_ok"])
    else:
        complete = (min_members_met
                    and not contract_errors
                    and identity["identity_ok"])
    return {
        "complete": complete,
        "identity": identity,
        "contract_errors": contract_errors,
        "required_devices": required_devices,
        "optional_devices": optional_devices,
        "present_devices": present_devices,
        "missing_devices": missing_devices,
        "unexpected_devices": unexpected_devices,
        "required_members": required_member_labels,
        "missing_required_members": missing_required_members,
        "ambiguous_required_members": ambiguous_required_members,
        "invalid_required_members": invalid_required_members,
        "unexpected_streams": unexpected_streams,
        "member_diagnostics": member_diag,
        "sample_coverage": per_member_coverage,
        "coverage_mismatched": coverage_mismatched,
        "min_valid_members_required": min_required,
        "qualifying_members": qualifying_members,
        "n_qualifying_members": n_qualifying,
        "min_members_met": min_members_met,
        "n_samples_per_member": {lbl: c["n_samples"] for lbl, c in
                                 per_member_coverage.items()},
        "row_spans": {lbl: {"row_start": c["row_start"],
                            "row_end_exclusive":
                                c["row_end_exclusive"],
                            "row_bounds": c["row_bounds"]}
                      for lbl, c in per_member_coverage.items()},
        "note": ("v3.1: completeness requires every required "
                 "(device,stream) member present exactly once with "
                 "valid sample coverage and known group identity; "
                 "single-device profiles additionally require "
                 "min_valid_members qualifying members; matching "
                 "window_index alone never implies completeness"),
    }


def _gating_labels(comp: Dict[str, Any],
                   req: Dict[str, Any]) -> List[str]:
    """Member labels whose verdicts determine the aggregate.

    Multi-device use cases: ONLY required-slot members gate —
    optional/unexpected/unknown members are diagnostics, never
    silent invalidators. Single-device use cases: eligible
    (recognized, unambiguous) members gate; at least
    min_valid_members must also have valid coverage (enforced via
    min_members_met)."""
    diag = comp["member_diagnostics"]
    if req["multi_device_required"]:
        return sorted(lbl for lbl, d in diag.items()
                      if d["role"] == "required")
    return sorted(lbl for lbl, d in diag.items()
                  if d["role"] in ("required", "optional")
                  and d["eligible"])


def _group_verdict_base_v3_1(group: Dict[str, Any], uc: str,
                             req: Dict[str, Any],
                             comp: Dict[str, Any],
                             assoc: str,
                             bundle_gates: bool = True
                             ) -> tuple:
    """v3.1 shared verdict logic.

    Bundle granularity: association gates apply only when the use
    case declares association_applies; identity, contract and
    completeness/min-member gates fail closed; aggregate is worst-of
    over GATING members only; the CONDITIONAL association cap applies
    only when association_applies. Temporal windows apply the
    identity gate, the ambiguous-required-member gate (multi-device)
    or the minimum-eligible-member gate (single-device), and the
    same gating-member aggregate — never completeness or
    synchronization claims."""
    reasons = []
    assoc_applies = bool(req.get("association_applies", True))
    if bundle_gates and assoc_applies:
        if assoc == "NOT_ASSESSED":
            return "BLOCKED_NOT_ESTABLISHED", \
                ["association_not_assessed"]
        if req["requires_synchronization"] and assoc != "PASS":
            return "BLOCKED_NOT_ESTABLISHED", \
                ["synchronization_required_but_association_warning"]
    ident = comp["identity"]
    if not ident["identity_ok"]:
        if ident["missing_identity_dims"]:
            reasons.append("missing_identity_dims:"
                           + ",".join(ident["missing_identity_dims"]))
        if ident["conflicting_identity_dims"]:
            reasons.append("conflicting_identity_dims:"
                           + ",".join(ident["conflicting_identity_dims"]))
        return "BLOCKED_NOT_ESTABLISHED", reasons
    if comp["contract_errors"]:
        return "BLOCKED_NOT_ESTABLISHED", [
            "invalid_requirement_contract:"
            + ",".join(comp["contract_errors"])]
    if req["multi_device_required"]:
        if bundle_gates and not comp["complete"]:
            if comp["missing_devices"]:
                reasons.append("missing_devices:"
                               + ",".join(comp["missing_devices"]))
            if comp["missing_required_members"]:
                reasons.append("missing_required_members:"
                               + ",".join(
                                   comp["missing_required_members"]))
            if comp["ambiguous_required_members"]:
                reasons.append("ambiguous_required_members:"
                               + ",".join(
                                   comp["ambiguous_required_members"]))
            if comp["invalid_required_members"]:
                reasons.append("invalid_required_members:"
                               + ",".join(
                                   comp["invalid_required_members"]))
            if comp["coverage_mismatched"]:
                reasons.append("sample_coverage_mismatch")
            return "BLOCKED_NOT_ESTABLISHED", reasons
        if not bundle_gates and comp["ambiguous_required_members"]:
            return "BLOCKED_NOT_ESTABLISHED", [
                "ambiguous_required_members:"
                + ",".join(comp["ambiguous_required_members"])]
    elif not comp["min_members_met"]:
        return "BLOCKED_NOT_ESTABLISHED", [
            f"min_valid_members_unmet:"
            f"{comp['n_qualifying_members']}<"
            f"{comp['min_valid_members_required']}"]

    mv = _member_verdicts(group, uc)
    gating = _gating_labels(comp, req)
    gating_vs = [mv[lbl] for lbl in gating if lbl in mv]
    if not gating_vs:
        return "BLOCKED_NOT_ESTABLISHED", ["no_gating_member_evidence"]
    agg = _worst_verdict(gating_vs)
    if bundle_gates and assoc_applies and agg == "ADMISSIBLE" \
            and assoc != "PASS":
        agg = "CONDITIONAL"
    return agg, reasons


def _member_detail_v3_1(twid: str, g: Dict[str, Any],
                        comp: Dict[str, Any], uc: str,
                        vs: Dict[str, str],
                        extra: Dict[str, Any]) -> Dict[str, Any]:
    ident = g["identity"]
    return {
        "dataset_id": ident.get("dataset_id"),
        "dataset_version": ident.get("dataset_version"),
        "session_id": ident.get("session_id"),
        "participant_id": ident.get("participant_id"),
        "embodiment_id": ident.get("embodiment_id"),
        "window_index": g["ident6"][5],
        "isolated": g["isolated"],
        "isolation_reasons": g["isolation_reasons"],
        "member_streams": {lbl: d["segment_ids"]
                           for lbl, d in sorted(
                               comp["member_diagnostics"].items())},
        "member_roles": {lbl: d["role"]
                         for lbl, d in sorted(
                             comp["member_diagnostics"].items())},
        "member_verdicts": vs,
        "identity": comp["identity"],
        **extra}


def temporal_window_views_v3_1(passports: List[Dict[str, Any]]
                               ) -> Dict[str, Any]:
    """Granularity B v3.1: temporal windows with identity isolation,
    member roles and the duplicate/ambiguity gate applied at window
    granularity. Windows never imply device/stream completeness."""
    groups = _temporal_groups_v3_1(passports)
    assoc = ASSOCIATION_EVIDENCE["status"]
    ordered = sorted(groups.values(), key=lambda g: g["label"])
    out: Dict[str, Any] = {}
    for uc in spec.USE_CASES:
        req = USE_CASE_DEVICE_REQUIREMENTS_V3_1[uc]
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        member_detail = {}
        for g in ordered:
            twid = f"tw:{g['label']}"
            comp = _bundle_completeness_v3_1(g, req)
            vs = _member_verdicts(g, uc)
            agg, reasons = _group_verdict_base_v3_1(
                g, uc, req, comp, assoc, bundle_gates=False)
            buckets[_bucket_for(agg)].append(twid)
            member_detail[twid] = _member_detail_v3_1(
                twid, g, comp, uc, vs,
                {"verdict_gate_reasons": reasons,
                 "n_members": len(g["members"]),
                 "n_passports": sum(len(ps) for ps in
                                    g["members"].values())})
        n = len(ordered)
        out[uc] = {
            "granularity": "temporal_window",
            "policy_version": POLICY_VERSION_V3_1,
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "identity_isolation": ("passports with missing required "
                                   "identity dims or conflicting "
                                   "aliases are isolated per-"
                                   "passport (iso:<fingerprint>), "
                                   "never merged via 'unknown'"),
            "aggregation": ("worst_of_gating_member_verdicts; "
                            "identity/ambiguity gates; optional/"
                            "unexpected members never gate"),
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "n_temporal_windows": n,
            "member_verdicts": member_detail,
        }
    return {"policy_version": POLICY_VERSION_V3_1,
            "granularity": "temporal_window",
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "identity_isolation": "per-passport iso:<fingerprint>",
            "n_temporal_windows": len(ordered),
            "views": out}


def bundle_views_v3_1(passports: List[Dict[str, Any]]
                      ) -> Dict[str, Any]:
    """Granularity C v3.1: completeness-checked multi-device bundles
    with member roles, gating-member aggregation, the single-device
    minimum-member contract, requirement-contract validation and
    per-use-case association applicability."""
    groups = _temporal_groups_v3_1(passports)
    assoc = ASSOCIATION_EVIDENCE["status"]
    ordered = sorted(groups.values(), key=lambda g: g["label"])
    out: Dict[str, Any] = {}
    for uc in spec.USE_CASES:
        req = USE_CASE_DEVICE_REQUIREMENTS_V3_1[uc]
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        restrictions: Dict[str, List[str]] = {}
        member_detail = {}
        for g in ordered:
            bid = f"bundle:{g['label']}"
            comp = _bundle_completeness_v3_1(g, req)
            vs = _member_verdicts(g, uc)
            agg, gate_reasons = _group_verdict_base_v3_1(
                g, uc, req, comp, assoc)
            b = _bucket_for(agg)
            buckets[b].append(bid)
            member_detail[bid] = _member_detail_v3_1(
                bid, g, comp, uc, vs,
                {"multi_device_required":
                     req["multi_device_required"],
                 "requires_synchronization":
                     req["requires_synchronization"],
                 "min_valid_members_required":
                     comp["min_valid_members_required"],
                 "association_applies":
                     bool(req.get("association_applies", True)),
                 "completeness": comp,
                 "verdict_gate_reasons": gate_reasons})
            if agg == "CONDITIONAL":
                restrictions[bid] = [
                    "multi_device_association: shared acquisition "
                    "timeline, per-device rates unverified (<0.4% "
                    "caveat)"]
                for lbl, v in vs.items():
                    if v == "CONDITIONAL":
                        restrictions[bid] += [
                            f"{lbl}: {r}" for r in
                            _member_conditional_restrictions(
                                g, lbl, uc)]
            if gate_reasons:
                restrictions.setdefault(bid, []).extend(
                    f"verdict_gate: {r}" for r in gate_reasons)
        n = len(ordered)
        out[uc] = {
            "granularity": "multi_device_bundle",
            "policy_version": POLICY_VERSION_V3_1,
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "use_case_device_requirements":
                USE_CASE_DEVICE_REQUIREMENTS_V3_1,
            "device_stream_requirements":
                DEVICE_STREAM_REQUIREMENTS,
            "derived_required_devices": REQUIRED_BUNDLE_DEVICES,
            "derived_required_streams": list(
                REQUIRED_BUNDLE_STREAMS),
            "association_evidence": ASSOCIATION_EVIDENCE,
            "aggregation": ("worst_of_gating_member_verdicts "
                            "(required slots for multi-device UCs; "
                            "eligible members for single-device UCs); "
                            "optional/unexpected members never gate; "
                            "association cap applies only when "
                            "association_applies; incomplete "
                            "mandatory bundles and unmet "
                            "min_valid_members are "
                            "BLOCKED_NOT_ESTABLISHED"),
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "conditional_restrictions": restrictions,
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "n_bundles": n,
            "bundle_members": member_detail,
        }
    return {"policy_version": POLICY_VERSION_V3_1,
            "granularity": "multi_device_bundle",
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "use_case_device_requirements":
                USE_CASE_DEVICE_REQUIREMENTS_V3_1,
            "device_stream_requirements":
                DEVICE_STREAM_REQUIREMENTS,
            "association_evidence": ASSOCIATION_EVIDENCE,
            "n_bundles": len(ordered),
            "views": out}


def build_corpus_views_v3_1(passports: List[Dict[str, Any]]
                            ) -> Dict[str, Any]:
    return {
        "policy_version": POLICY_VERSION_V3_1,
        "supersedes": POLICY_VERSION_V3,
        "correction": ("selection topology v3.1: per-passport "
                       "isolation of unknown/conflicting identity, "
                       "required-vs-optional gating-member "
                       "aggregation, single-device min_valid_"
                       "members contract, temporal-window "
                       "ambiguity gate, requirement-contract "
                       "validation, per-use-case association "
                       "applicability"),
        "input": {"n_passports": len(passports),
                  "passport_schema": "3g.2.0"},
        "device_window": device_window_views(passports),
        "temporal_window": temporal_window_views_v3_1(passports),
        "multi_device_bundle": bundle_views_v3_1(passports),
    }


# =====================================================================
# Correction 3A.1 — selection policy v3.2 (3g.2.selection.v3.2)
#
# v3.2 preserves the v3/v3.1 implementations and corrects three
# reporting/identity defects:
#
#  1. ASSOCIATION RESTRICTIONS ARE PROFILE-SCOPED. v3.1 emitted the
#     multi_device_association restriction for every CONDITIONAL
#     bundle even when association_applies=False. v3.2 emits it only
#     for profiles that declare association_applies=True AND whose
#     association evidence is not PASS. Member-specific restrictions
#     remain independently reported.
#
#  2. ISOLATED SEGMENT-ID COLLISIONS ARE CONTENT-BOUND. v3.1 used a
#     bare segment_id as the isolated-group fingerprint, so unrelated
#     malformed passports sharing a segment_id could merge. v3.2 binds
#     the fingerprint to the segment_id plus a canonical SHA-256 of
#     the complete passport record. Duplicate and conflicting segment
#     IDs are detected globally, retained, marked explicitly, and can
#     never qualify as unambiguous members.
#
#  3. SINGLE-DEVICE MEMBER COVERAGE IS EXPLICIT. For non-multi-device
#     minimum-member profiles, sample_coverage now reports every
#     role-eligible member (not only required members, of which there
#     are none), while qualifying_members remains the only
#     min_valid_members qualification signal. ``eligible`` retains its
#     v3.1 meaning: recognized role + known device/stream + no
#     duplicate member passports. It does NOT assert valid coverage or
#     segment-ID uniqueness; those are reported separately.
#
# v1/v2/v3/v3.1 entry points and artifacts are unchanged.

POLICY_VERSION_V3_2 = "3g.2.selection.v3.2"

USE_CASE_DEVICE_REQUIREMENTS_V3_2 = {
    uc: dict(req,
             required_devices=dict(req["required_devices"]),
             optional_devices=dict(req["optional_devices"]))
    for uc, req in USE_CASE_DEVICE_REQUIREMENTS_V3_1.items()}

_SEGMENT_STATUS_RANK_V3_2 = {
    "unique": 0,
    "absent": 1,
    "segment_id_duplicate": 2,
    "segment_id_collision": 3,
}


def _canonical_passport_json_v3_2(p: Dict[str, Any]) -> str:
    return json.dumps(p, sort_keys=True, separators=(",", ":"),
                      default=str)


def _passport_content_hash_v3_2(p: Dict[str, Any]) -> str:
    return hashlib.sha256(
        _canonical_passport_json_v3_2(p).encode("utf-8")).hexdigest()


def _passport_segment_meta_v3_2(
        passports: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Content-bound segment metadata for every passport record.

    ``segment_id_status`` is:
      * ``unique`` — one record for a present segment_id;
      * ``segment_id_duplicate`` — multiple records, one canonical
        content hash (exact duplicate passport records);
      * ``segment_id_collision`` — multiple distinct content hashes
        for one segment_id;
      * ``absent`` — no usable segment_id.

    ``record_key`` is deterministic and unique per affected record;
    unique passports retain their segment_id as the record key for
    schema continuity.
    """
    records: List[Dict[str, Any]] = []
    sid_index: Dict[str, Dict[str, Any]] = {}
    for pos, p in enumerate(passports):
        content_hash = _passport_content_hash_v3_2(p)
        sid = p.get("segment_id")
        sid_text = str(sid) if sid else None
        fingerprint = (
            f"{sid_text}:sha256:{content_hash[:24]}"
            if sid_text else f"sha256:{content_hash[:24]}")
        meta = {"passport": p, "record_index": pos,
                "segment_id": sid_text,
                "segment_id_status": "unique",
                "content_hash": content_hash,
                "content_hash_short": content_hash[:16],
                "fingerprint": fingerprint,
                "record_key": sid_text or fingerprint}
        records.append(meta)
        if sid_text:
            ent = sid_index.setdefault(
                sid_text, {"content_hashes": set(), "count": 0})
            ent["content_hashes"].add(content_hash)
            ent["count"] += 1

    for meta in records:
        sid = meta["segment_id"]
        if sid is None:
            meta["segment_id_status"] = "absent"
        else:
            ent = sid_index[sid]
            if len(ent["content_hashes"]) > 1:
                meta["segment_id_status"] = "segment_id_collision"
            elif ent["count"] > 1:
                meta["segment_id_status"] = "segment_id_duplicate"

    # Assign deterministic record keys only where the bare segment_id
    # cannot identify one record. Ordinals are per (segment_id,
    # content_hash), so conflicting contents remain separated by hash
    # and exact duplicates remain distinguishable without reordering.
    ordinal_index: Dict[tuple, int] = {}
    for meta in records:
        if meta["segment_id_status"] == "unique":
            meta["record_key"] = meta["segment_id"]
            continue
        ck = (meta["segment_id"] or "", meta["content_hash"])
        ordinal = ordinal_index.get(ck, 0)
        ordinal_index[ck] = ordinal + 1
        meta["record_key"] = (
            f"{meta['segment_id'] or '<no-segment-id>'}|"
            f"sha256:{meta['content_hash_short']}|{ordinal}")
    return records


def _passport_fingerprint_v3_2(p: Dict[str, Any],
                               meta: Dict[str, Any] = None) -> str:
    """Deterministic content-bound fingerprint for an isolated group."""
    if meta is not None:
        return meta["fingerprint"]
    content_hash = _passport_content_hash_v3_2(p)
    sid = p.get("segment_id")
    sid_text = str(sid) if sid else None
    return (f"{sid_text}:sha256:{content_hash[:24]}"
            if sid_text else f"sha256:{content_hash[:24]}")


def _worst_segment_status_v3_2(statuses: List[str]) -> str:
    return max(statuses,
               key=lambda s: _SEGMENT_STATUS_RANK_V3_2.get(s, 1),
               default="unique")


def _temporal_groups_v3_2(passports: List[Dict[str, Any]]
                          ) -> Dict[Any, Dict[str, Any]]:
    """v3.2 grouping: v3.1 canonical grouping plus content-bound
    isolated fingerprints and explicit segment-ID diagnostics.

    Isolated groups are keyed by ('__isolated__', fingerprint) where
    the fingerprint binds segment_id to the canonical passport
    content hash. Exact duplicate records share a fingerprint and
    remain together as an ambiguous duplicate member; conflicting
    records sharing a segment_id receive different fingerprints and
    therefore separate isolated groups. Every affected record is
    retained in ``members`` and ``passport_meta``."""
    metas = _passport_segment_meta_v3_2(passports)
    groups: Dict[Any, Dict[str, Any]] = {}
    for meta in metas:
        p = meta["passport"]
        ident = _obs_graph.scope_identity(p)
        cf = _obs_graph.scope_identity_conflicts(p)
        missing = [d for d in _REQUIRED_KNOWN_DIMS
                   if ident.get(d) in (None,
                                       _obs_graph.UNKNOWN_SCOPE_DIM)]
        if missing or cf:
            key = ("__isolated__", meta["fingerprint"])
            isolated = True
        else:
            key = tuple(ident[d] for d in _GROUP_IDENTITY_DIMS) + (
                p["segment"]["window_index"],)
            isolated = False
        g = groups.get(key)
        if g is None:
            g = {"key": key, "identity": dict(ident),
                 "members": {}, "conflicts": {},
                 "isolated": isolated,
                 "isolation_reasons": (
                     (["missing_identity_dims:" + ",".join(missing)]
                      if missing else [])
                     + (["conflicting_identity_dims"] if cf else [])),
                 "passport_meta": {}}
            if isolated:
                g["label"] = f"iso:{meta['fingerprint']}"
                g["ident6"] = tuple(
                    ident[d] for d in _GROUP_IDENTITY_DIMS) + (
                    p["segment"]["window_index"],)
            else:
                g["label"] = _group_label(key)
                g["ident6"] = key
            groups[key] = g
        mk = (ident["device_id"], ident["stream_id"])
        g["members"].setdefault(mk, []).append(p)
        g["passport_meta"][id(p)] = meta
        if cf:
            g["conflicts"][meta["record_key"]] = cf

    for g in groups.values():
        group_metas = list(g["passport_meta"].values())
        statuses = [m["segment_id_status"] for m in group_metas]
        g["segment_id_status"] = _worst_segment_status_v3_2(statuses)
        g["segment_id_collisions"] = sorted({
            m["segment_id"] for m in group_metas
            if m["segment_id_status"] == "segment_id_collision"})
        g["segment_id_duplicates"] = sorted({
            m["segment_id"] for m in group_metas
            if m["segment_id_status"] == "segment_id_duplicate"})
        if g["isolated"]:
            if g["segment_id_collisions"]:
                g["isolation_reasons"].append(
                    "segment_id_collision:"
                    + ",".join(g["segment_id_collisions"]))
            if g["segment_id_duplicates"]:
                g["isolation_reasons"].append(
                    "segment_id_duplicate:"
                    + ",".join(g["segment_id_duplicates"]))
        for mk in g["members"]:
            g["members"][mk].sort(
                key=lambda p: (
                    str(p.get("segment_id") or ""),
                    g["passport_meta"][id(p)]["content_hash"],
                    g["passport_meta"][id(p)]["record_index"]))
    return groups


def _member_segment_diagnostics_v3_2(
        group: Dict[str, Any],
        member_passports: List[Dict[str, Any]]) -> Dict[str, Any]:
    metas = [group["passport_meta"][id(p)] for p in member_passports]
    statuses = [m["segment_id_status"] for m in metas]
    return {
        "segment_id_status": _worst_segment_status_v3_2(statuses),
        "segment_id_unambiguous": all(s == "unique"
                                      for s in statuses),
        "segment_id_collisions": sorted({
            m["segment_id"] for m in metas
            if m["segment_id_status"] == "segment_id_collision"}),
        "segment_id_duplicates": sorted({
            m["segment_id"] for m in metas
            if m["segment_id_status"] == "segment_id_duplicate"}),
        "passport_fingerprints": sorted(m["fingerprint"]
                                        for m in metas),
    }


def _bundle_completeness_v3_2(group: Dict[str, Any],
                              req: Dict[str, Any]
                              ) -> Dict[str, Any]:
    """v3.2 completeness: v3.1 checks plus content-bound segment-ID
    ambiguity handling and explicit single-device member coverage.

    ``eligible`` intentionally retains the v3.1 meaning (recognized
    role, known device/stream, no duplicate member passports). It is
    NOT a coverage or training-authorization verdict. Coverage
    qualification is reported by ``coverage_ok``;
    ``qualifies_for_min_valid_members`` additionally requires an
    unambiguous unique segment_id."""
    members = group["members"]
    member_diag = {}
    for (d, s), ps in sorted(members.items()):
        lbl = _member_label(d, s)
        diag = _member_issues(ps)
        diag.update(_member_segment_diagnostics_v3_2(group, ps))
        diag["sample_coverage"] = _sample_coverage(ps)
        diag["role"] = _member_role(d, s, req)
        diag["eligible"] = (diag["role"] in ("required", "optional")
                            and not diag["unknown_device_or_stream"]
                            and not diag["duplicate_or_conflicting"])
        diag["qualifies_for_min_valid_members"] = (
            diag["eligible"]
            and diag["sample_coverage"]["coverage_ok"]
            and diag["segment_id_unambiguous"])
        member_diag[lbl] = diag
    present_devices = sorted({d for (d, _s) in members})
    required_devices = sorted(req["required_devices"])
    optional_devices = sorted(req["optional_devices"])
    missing_devices = [d for d in required_devices
                       if d not in present_devices]
    unexpected_devices = [d for d in present_devices
                          if d not in required_devices
                          and d not in optional_devices]

    contract_errors = _requirement_contract_errors(req)

    missing_required_members = []
    ambiguous_required_members = []
    invalid_required_members = []
    segment_id_ambiguous_required_members = []
    unexpected_streams = {}
    per_member_coverage = {}
    required_member_labels = []

    for dev in required_devices:
        contract = DEVICE_STREAM_REQUIREMENTS.get(dev)
        if contract is None:
            continue  # contract_errors already records the failure
        req_streams = set(contract.get("required_streams", ()))
        opt_streams = set(contract.get("optional_streams", ()))
        present_streams = {s for (d, s) in members if d == dev}
        for s in sorted(req_streams):
            label = _member_label(dev, s)
            required_member_labels.append(label)
            ps = members.get((dev, s))
            if ps is None:
                missing_required_members.append(label)
                continue
            diag = member_diag[label]
            if diag["duplicate_or_conflicting"]:
                ambiguous_required_members.append(label)
                continue
            if not diag["segment_id_unambiguous"]:
                ambiguous_required_members.append(label)
                segment_id_ambiguous_required_members.append(label)
                continue
            if diag["unknown_device_or_stream"]:
                invalid_required_members.append(label)
                continue
            cov = diag["sample_coverage"]
            per_member_coverage[label] = cov
            if not cov["coverage_ok"]:
                invalid_required_members.append(label)
        for s in sorted(present_streams - req_streams - opt_streams):
            unexpected_streams.setdefault(dev, []).append(s)

    for dev in optional_devices:
        if dev in present_devices:
            contract = DEVICE_STREAM_REQUIREMENTS.get(dev, {})
            known = (set(contract.get("required_streams", ()))
                     | set(contract.get("optional_streams", ())))
            for s in sorted({s for (d, s) in members
                             if d == dev} - known):
                unexpected_streams.setdefault(dev, []).append(s)

    coverage_counts = [c["n_samples"] for c in
                       per_member_coverage.values()
                       if c["coverage_ok"]]
    coverage_mismatched = False
    if req.get("equal_sample_coverage_required") and \
            len(coverage_counts) > 1 and \
            len(set(coverage_counts)) > 1:
        coverage_mismatched = True

    min_required = int(req.get("min_valid_members", 0) or 0)
    eligible_members = sorted(
        lbl for lbl, d in member_diag.items() if d["eligible"])
    coverage_valid_members = sorted(
        lbl for lbl, d in member_diag.items()
        if d["eligible"] and d["sample_coverage"]["coverage_ok"])
    qualifying_members = sorted(
        lbl for lbl, d in member_diag.items()
        if d["qualifies_for_min_valid_members"])
    segment_id_ambiguous_members = sorted(
        lbl for lbl, d in member_diag.items()
        if not d["segment_id_unambiguous"])
    segment_id_blocked_qualifiers = sorted(
        lbl for lbl, d in member_diag.items()
        if d["eligible"]
        and d["sample_coverage"]["coverage_ok"]
        and not d["segment_id_unambiguous"])
    n_qualifying = len(qualifying_members)
    min_members_met = (n_qualifying >= min_required
                       if min_required else True)

    # For single-device minimum-member profiles there are no required
    # devices, so the aggregate coverage map is built from every
    # role-eligible member. ``sample_coverage`` remains a coverage
    # report, not a validity/authorization claim.
    if req["multi_device_required"]:
        coverage_map = per_member_coverage
    else:
        coverage_map = {
            lbl: member_diag[lbl]["sample_coverage"]
            for lbl in eligible_members}

    all_segment_collisions = sorted({
        sid for d in member_diag.values()
        for sid in d["segment_id_collisions"]})
    all_segment_duplicates = sorted({
        sid for d in member_diag.values()
        for sid in d["segment_id_duplicates"]})

    identity = _group_identity_status(group["conflicts"],
                                      group["identity"])
    if req["multi_device_required"]:
        complete = (not missing_devices
                    and not missing_required_members
                    and not ambiguous_required_members
                    and not invalid_required_members
                    and not coverage_mismatched
                    and not contract_errors
                    and identity["identity_ok"])
    else:
        complete = (min_members_met
                    and not contract_errors
                    and identity["identity_ok"])

    member_coverage_summary = {}
    if not req["multi_device_required"]:
        member_coverage_summary = {
            lbl: {
                "role": d["role"],
                "eligible": d["eligible"],
                "segment_id_unambiguous":
                    d["segment_id_unambiguous"],
                "coverage_ok": d["sample_coverage"]["coverage_ok"],
                "qualifies_for_min_valid_members":
                    d["qualifies_for_min_valid_members"],
            } for lbl, d in sorted(member_diag.items())}

    return {
        "complete": complete,
        "identity": identity,
        "contract_errors": contract_errors,
        "required_devices": required_devices,
        "optional_devices": optional_devices,
        "present_devices": present_devices,
        "missing_devices": missing_devices,
        "unexpected_devices": unexpected_devices,
        "required_members": required_member_labels,
        "missing_required_members": missing_required_members,
        "ambiguous_required_members": ambiguous_required_members,
        "invalid_required_members": invalid_required_members,
        "segment_id_ambiguous_members": segment_id_ambiguous_members,
        "segment_id_ambiguous_required_members":
            segment_id_ambiguous_required_members,
        "segment_id_blocked_qualifiers":
            segment_id_blocked_qualifiers,
        "segment_id_collisions": all_segment_collisions,
        "segment_id_duplicates": all_segment_duplicates,
        "unexpected_streams": unexpected_streams,
        "member_diagnostics": member_diag,
        "member_coverage_summary": member_coverage_summary,
        "sample_coverage": coverage_map,
        "coverage_mismatched": coverage_mismatched,
        "min_valid_members_required": min_required,
        "eligible_members": eligible_members,
        "coverage_valid_members": coverage_valid_members,
        "qualifying_members": qualifying_members,
        "n_qualifying_members": n_qualifying,
        "min_members_met": min_members_met,
        "n_samples_per_member": {lbl: c["n_samples"] for lbl, c in
                                 coverage_map.items()},
        "row_spans": {lbl: {"row_start": c["row_start"],
                            "row_end_exclusive":
                                c["row_end_exclusive"],
                            "row_bounds": c["row_bounds"]}
                      for lbl, c in coverage_map.items()},
        "note": ("v3.2: completeness requires every required "
                 "(device,stream) member present exactly once with "
                 "valid sample coverage, known group identity and an "
                 "unambiguous segment_id; single-device profiles "
                 "report coverage for every role-eligible member and "
                 "require min_valid_members qualifying members. "
                 "eligible means role eligibility only; "
                 "qualifying_members is the sole min_valid_members "
                 "qualification signal and non-qualifying members "
                 "are not authorized training members merely "
                 "because the parent bundle is selected"),
    }


def _group_verdict_base_v3_2(group: Dict[str, Any], uc: str,
                             req: Dict[str, Any],
                             comp: Dict[str, Any],
                             assoc: str,
                             bundle_gates: bool = True
                             ) -> tuple:
    """v3.2 shared verdict logic.

    Identical gating semantics to v3.1, plus explicit segment-ID
    ambiguity reasons when those ambiguities contribute to a
    BLOCKED_NOT_ESTABLISHED verdict."""
    reasons = []
    assoc_applies = bool(req.get("association_applies", True))
    if bundle_gates and assoc_applies:
        if assoc == "NOT_ASSESSED":
            return "BLOCKED_NOT_ESTABLISHED", \
                ["association_not_assessed"]
        if req["requires_synchronization"] and assoc != "PASS":
            return "BLOCKED_NOT_ESTABLISHED", \
                ["synchronization_required_but_association_warning"]
    ident = comp["identity"]
    if not ident["identity_ok"]:
        if ident["missing_identity_dims"]:
            reasons.append("missing_identity_dims:"
                           + ",".join(ident["missing_identity_dims"]))
        if ident["conflicting_identity_dims"]:
            reasons.append("conflicting_identity_dims:"
                           + ",".join(ident["conflicting_identity_dims"]))
        return "BLOCKED_NOT_ESTABLISHED", reasons
    if comp["contract_errors"]:
        return "BLOCKED_NOT_ESTABLISHED", [
            "invalid_requirement_contract:"
            + ",".join(comp["contract_errors"])]
    if req["multi_device_required"]:
        if bundle_gates and not comp["complete"]:
            if comp["missing_devices"]:
                reasons.append("missing_devices:"
                               + ",".join(comp["missing_devices"]))
            if comp["missing_required_members"]:
                reasons.append("missing_required_members:"
                               + ",".join(
                                   comp["missing_required_members"]))
            if comp["ambiguous_required_members"]:
                reasons.append("ambiguous_required_members:"
                               + ",".join(
                                   comp["ambiguous_required_members"]))
            if comp["invalid_required_members"]:
                reasons.append("invalid_required_members:"
                               + ",".join(
                                   comp["invalid_required_members"]))
            if comp["coverage_mismatched"]:
                reasons.append("sample_coverage_mismatch")
            if comp["segment_id_ambiguous_required_members"]:
                reasons.append(
                    "segment_id_ambiguous_required_members:"
                    + ",".join(
                        comp["segment_id_ambiguous_required_members"]))
                for sid in comp["segment_id_collisions"]:
                    reasons.append(f"segment_id_collision:{sid}")
                for sid in comp["segment_id_duplicates"]:
                    reasons.append(f"segment_id_duplicate:{sid}")
            return "BLOCKED_NOT_ESTABLISHED", reasons
        if not bundle_gates and comp["ambiguous_required_members"]:
            return "BLOCKED_NOT_ESTABLISHED", [
                "ambiguous_required_members:"
                + ",".join(comp["ambiguous_required_members"])]
    elif not comp["min_members_met"]:
        reasons.append(
            f"min_valid_members_unmet:"
            f"{comp['n_qualifying_members']}<"
            f"{comp['min_valid_members_required']}")
        if comp["segment_id_blocked_qualifiers"]:
            reasons.append(
                "segment_id_ambiguous_qualifiers:"
                + ",".join(comp["segment_id_blocked_qualifiers"]))
            for sid in comp["segment_id_collisions"]:
                reasons.append(f"segment_id_collision:{sid}")
            for sid in comp["segment_id_duplicates"]:
                reasons.append(f"segment_id_duplicate:{sid}")
        return "BLOCKED_NOT_ESTABLISHED", reasons

    mv = _member_verdicts(group, uc)
    gating = _gating_labels(comp, req)
    gating_vs = [mv[lbl] for lbl in gating if lbl in mv]
    if not gating_vs:
        return "BLOCKED_NOT_ESTABLISHED", ["no_gating_member_evidence"]
    agg = _worst_verdict(gating_vs)
    if bundle_gates and assoc_applies and agg == "ADMISSIBLE" \
            and assoc != "PASS":
        agg = "CONDITIONAL"
    return agg, reasons


def _member_detail_v3_2(twid: str, g: Dict[str, Any],
                        comp: Dict[str, Any], uc: str,
                        vs: Dict[str, str],
                        extra: Dict[str, Any]) -> Dict[str, Any]:
    detail = _member_detail_v3_1(twid, g, comp, uc, vs, extra)
    detail.update({
        "segment_id_status": g.get("segment_id_status", "unique"),
        "segment_id_collisions": g.get("segment_id_collisions", []),
        "segment_id_duplicates": g.get("segment_id_duplicates", []),
    })
    return detail


def temporal_window_views_v3_2(passports: List[Dict[str, Any]]
                               ) -> Dict[str, Any]:
    """Granularity B v3.2: v3.1 temporal windows with content-bound
    isolated identities and segment-ID collision diagnostics."""
    groups = _temporal_groups_v3_2(passports)
    assoc = ASSOCIATION_EVIDENCE["status"]
    ordered = sorted(groups.values(), key=lambda g: g["label"])
    out: Dict[str, Any] = {}
    for uc in spec.USE_CASES:
        req = USE_CASE_DEVICE_REQUIREMENTS_V3_2[uc]
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        member_detail = {}
        for g in ordered:
            twid = f"tw:{g['label']}"
            comp = _bundle_completeness_v3_2(g, req)
            vs = _member_verdicts(g, uc)
            agg, reasons = _group_verdict_base_v3_2(
                g, uc, req, comp, assoc, bundle_gates=False)
            buckets[_bucket_for(agg)].append(twid)
            member_detail[twid] = _member_detail_v3_2(
                twid, g, comp, uc, vs,
                {"verdict_gate_reasons": reasons,
                 "n_members": len(g["members"]),
                 "n_passports": sum(len(ps) for ps in
                                    g["members"].values())})
        n = len(ordered)
        out[uc] = {
            "granularity": "temporal_window",
            "policy_version": POLICY_VERSION_V3_2,
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "identity_isolation": ("passports with missing required "
                                   "identity dims or conflicting "
                                   "aliases are isolated per-"
                                   "passport-content fingerprint; "
                                   "segment_id collisions and "
                                   "duplicates are explicit and "
                                   "non-qualifying"),
            "aggregation": ("worst_of_gating_member_verdicts; "
                            "identity/ambiguity/segment-ID gates; "
                            "optional/unexpected members never gate"),
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "n_temporal_windows": n,
            "member_verdicts": member_detail,
        }
    return {"policy_version": POLICY_VERSION_V3_2,
            "granularity": "temporal_window",
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "identity_isolation": ("per-passport iso:<segment_id+:"
                                   "content_hash>; segment_id "
                                   "collisions/duplicates explicit"),
            "n_temporal_windows": len(ordered),
            "views": out}


def _association_restriction_v3_2(assoc_applies: bool,
                                  assoc: str) -> List[str]:
    """Association restriction is emitted only when the use-case
    profile declares association_applies=True and the association
    evidence is not PASS (i.e., it actually contributes a restriction
    to a CONDITIONAL bundle)."""
    if assoc_applies and assoc != "PASS":
        return ["multi_device_association: shared acquisition "
                "timeline, per-device rates unverified (<0.4% "
                "caveat)"]
    return []


def bundle_views_v3_2(passports: List[Dict[str, Any]]
                      ) -> Dict[str, Any]:
    """Granularity C v3.2: v3.1 bundles with profile-scoped
    association restrictions, content-bound isolated identities,
    segment-ID ambiguity gates and explicit single-device coverage."""
    groups = _temporal_groups_v3_2(passports)
    assoc = ASSOCIATION_EVIDENCE["status"]
    ordered = sorted(groups.values(), key=lambda g: g["label"])
    selection_contract = {
        "group_level_selection": (
            "the bundle verdict describes admissibility of the "
            "use-case selection unit only; it does not by itself "
            "authorize every member passport for training"),
        "qualifying_members": (
            "for single-device minimum-member profiles, members "
            "satisfying min_valid_members are listed in "
            "completeness.qualifying_members"),
        "member_authorization": (
            "a downstream consumer must not treat non-qualifying "
            "members as authorized training members merely because "
            "the parent bundle is selected"),
    }
    out: Dict[str, Any] = {}
    for uc in spec.USE_CASES:
        req = USE_CASE_DEVICE_REQUIREMENTS_V3_2[uc]
        assoc_applies = bool(req.get("association_applies", True))
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        restrictions: Dict[str, List[str]] = {}
        member_detail = {}
        for g in ordered:
            bid = f"bundle:{g['label']}"
            comp = _bundle_completeness_v3_2(g, req)
            vs = _member_verdicts(g, uc)
            agg, gate_reasons = _group_verdict_base_v3_2(
                g, uc, req, comp, assoc)
            b = _bucket_for(agg)
            buckets[b].append(bid)
            member_detail[bid] = _member_detail_v3_2(
                bid, g, comp, uc, vs,
                {"multi_device_required":
                     req["multi_device_required"],
                 "requires_synchronization":
                     req["requires_synchronization"],
                 "min_valid_members_required":
                     comp["min_valid_members_required"],
                 "association_applies": assoc_applies,
                 "completeness": comp,
                 "verdict_gate_reasons": gate_reasons})
            if agg == "CONDITIONAL":
                restrictions[bid] = _association_restriction_v3_2(
                    assoc_applies, assoc)
                for lbl, v in vs.items():
                    if v == "CONDITIONAL":
                        restrictions[bid] += [
                            f"{lbl}: {r}" for r in
                            _member_conditional_restrictions(
                                g, lbl, uc)]
            if gate_reasons:
                restrictions.setdefault(bid, []).extend(
                    f"verdict_gate: {r}" for r in gate_reasons)
        n = len(ordered)
        out[uc] = {
            "granularity": "multi_device_bundle",
            "policy_version": POLICY_VERSION_V3_2,
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "use_case_device_requirements":
                USE_CASE_DEVICE_REQUIREMENTS_V3_2,
            "device_stream_requirements":
                DEVICE_STREAM_REQUIREMENTS,
            "derived_required_devices": REQUIRED_BUNDLE_DEVICES,
            "derived_required_streams": list(
                REQUIRED_BUNDLE_STREAMS),
            "association_evidence": ASSOCIATION_EVIDENCE,
            "selection_contract": selection_contract,
            "aggregation": ("worst_of_gating_member_verdicts "
                            "(required slots for multi-device UCs; "
                            "eligible members for single-device UCs); "
                            "optional/unexpected members never gate; "
                            "association restriction applies only "
                            "when association_applies and evidence "
                            "is not PASS; incomplete mandatory "
                            "bundles, unmet min_valid_members and "
                            "segment-ID ambiguity are "
                            "BLOCKED_NOT_ESTABLISHED"),
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "conditional_restrictions": restrictions,
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "n_bundles": n,
            "bundle_members": member_detail,
        }
    return {"policy_version": POLICY_VERSION_V3_2,
            "granularity": "multi_device_bundle",
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "use_case_device_requirements":
                USE_CASE_DEVICE_REQUIREMENTS_V3_2,
            "device_stream_requirements":
                DEVICE_STREAM_REQUIREMENTS,
            "association_evidence": ASSOCIATION_EVIDENCE,
            "selection_contract": selection_contract,
            "n_bundles": len(ordered),
            "views": out}


def _coverage_records_v3_2(
        passports: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Coverage counters computed from the actual passport records,
    so duplicate/conflicting segment_ids cannot overwrite each
    other's participant/device/activity attribution."""
    subs = Counter(((p.get("scope") or {}).get("participant")
                    or "<missing>") for p in passports)
    devs = Counter(((p.get("scope") or {}).get("device")
                    or "<missing>") for p in passports)

    def _activity_id(p):
        return str((((p.get("dimensions") or {})
                     .get("semantic_observability") or {})
                    .get("details") or {}).get("activity_id"))

    acts = Counter(_activity_id(p) for p in passports)

    def _activity_sort_key(kv):
        try:
            return (0, int(kv[0]))
        except (TypeError, ValueError):
            return (1, kv[0])

    return {"n": len(passports),
            "participants": dict(sorted(subs.items())),
            "devices": dict(sorted(devs.items())),
            "activity_ids": dict(sorted(acts.items(),
                                        key=_activity_sort_key))}


def _device_window_views_v3_2(
        passports: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Granularity A v3.2: per-use-case device-window views with
    duplicate-safe record keys and coverage computed from records.

    Unique passports keep ``segment_id`` as their record key. Exact
    duplicates and conflicting segment_ids receive deterministic
    content-bound record keys so no affected record is overwritten
    in restrictions or coverage."""
    metas = _passport_segment_meta_v3_2(passports)
    status_counts = Counter(m["segment_id_status"] for m in metas)
    affected_records = sorted([{
        "record_key": m["record_key"],
        "segment_id": m["segment_id"],
        "segment_id_status": m["segment_id_status"],
        "content_hash_short": m["content_hash_short"],
    } for m in metas if m["segment_id_status"] != "unique"],
        key=lambda r: r["record_key"])
    views = {}
    for uc in spec.USE_CASES:
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        bucket_passports: Dict[str, List[Dict[str, Any]]] = {
            k: [] for k in buckets}
        restrictions: Dict[str, List[str]] = {}
        reasons = Counter()
        for meta in metas:
            p = meta["passport"]
            record_key = meta["record_key"]
            v = p["use_case_verdicts"][uc]["verdict"]
            b = _bucket_for(v)
            buckets[b].append(record_key)
            bucket_passports[b].append(p)
            if v == "CONDITIONAL":
                restrictions[record_key] = _restrictions_for(p, uc)
            reasons.update(p["use_case_verdicts"][uc]["reason_codes"])
        n = len(metas)
        views[uc] = {
            "granularity": "device_window",
            "policy_version": POLICY_VERSION_V3_2,
            "record_key_semantics": ("segment_id for unique records; "
                                     "content-bound record_key for "
                                     "duplicate/conflicting/absent "
                                     "segment_ids"),
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "conditional_restrictions": restrictions,
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "coverage": {k: _coverage_records_v3_2(v)
                         for k, v in bucket_passports.items()},
            "reason_code_distribution": dict(reasons.most_common()),
            "notes": ("blocked_retained segments remain available for "
                      "reassessment against other use cases; excluded "
                      "segments carry INADMISSIBLE verdicts only; "
                      "duplicate/conflicting segment_ids use "
                      "content-bound record keys"),
        }
    return {"policy_version": POLICY_VERSION_V3_2,
            "granularity": "device_window",
            "record_key_semantics": ("segment_id for unique records; "
                                     "content-bound record_key for "
                                     "duplicate/conflicting/absent "
                                     "segment_ids"),
            "segment_id_status_counts": {
                k: status_counts[k] for k in sorted(status_counts)},
            "affected_segment_id_records": affected_records,
            "views": views}


def build_corpus_views_v3_2(passports: List[Dict[str, Any]]
                            ) -> Dict[str, Any]:
    return {
        "policy_version": POLICY_VERSION_V3_2,
        "supersedes": POLICY_VERSION_V3_1,
        "correction": ("selection topology v3.2: profile-scoped "
                       "association restrictions, content-bound "
                       "isolated segment identities with explicit "
                       "duplicate/collision diagnostics, and "
                       "explicit single-device member coverage"),
        "input": {"n_passports": len(passports),
                  "passport_schema": "3g.2.0"},
        "device_window": _device_window_views_v3_2(passports),
        "temporal_window": temporal_window_views_v3_2(passports),
        "multi_device_bundle": bundle_views_v3_2(passports),
    }


# =====================================================================
# Correction 3A.2 — selection policy v3.2.1 (3g.2.selection.v3.2.1)
#
# v3.2.1 preserves the v3.2 implementation and closes two strict
# input-integrity gaps:
#
#  1. ROW-BOUND VALIDATION IS STRICT. v3.2 reused the historical
#     ``_sample_coverage`` helper, which treated partial/malformed row
#     bounds as merely "unavailable". v3.2.1 uses a dedicated helper:
#     absent/null bounds remain unavailable under the documented
#     compatibility rule, but any partial, non-integer, Boolean, float,
#     negative, non-positive-span or mismatched bound invalidates
#     coverage. ``row_index_basis`` is accepted only when absent
#     (historical parsed-row compatibility) or explicitly
#     ``parsed_row_index``.
#
#  2. SEGMENT IDs MUST BE VALID STRINGS. v3.2 coerced truthy values with
#     ``str(sid)``. v3.2.1 accepts only non-empty, non-whitespace
#     strings; ``None``/missing remain ``absent``; empty, whitespace-only
#     and non-string values are ``invalid_segment_id``. Invalid IDs are
#     never unambiguous and never qualify for ``min_valid_members``.
#
# Content-bound identity keys now use the complete 64-character SHA-256
# digest (v3.2 used 24/16 hex prefixes). Historical v1/v2/v3/v3.1/v3.2
# code and artifacts are unchanged.

POLICY_VERSION_V3_2_1 = "3g.2.selection.v3.2.1"

_SEGMENT_STATUS_RANK_V3_2_1 = {
    "unique": 0,
    "absent": 1,
    "segment_id_duplicate": 2,
    "segment_id_collision": 3,
    "invalid_segment_id": 4,
}

_ABSENT_SEGMENT_LABEL_V3_2_1 = "<absent-segment-id>"
_INVALID_SEGMENT_LABEL_V3_2_1 = "<invalid-segment-id>"


def _strict_int_v3_2_1(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_segment_id_v3_2_1(sid: Any) -> bool:
    return isinstance(sid, str) and bool(sid.strip())


def _segment_id_state_v3_2_1(p: Dict[str, Any]) -> tuple:
    """Return ``(sid_text, status_kind, sid_type)``.

    ``status_kind`` is ``valid`` | ``absent`` | ``invalid``. Only
    ``valid`` string IDs participate in duplicate/collision indexing;
    invalid IDs are still content-hashed and retained."""
    if "segment_id" not in p or p.get("segment_id") is None:
        return None, "absent", None
    sid = p.get("segment_id")
    sid_type = type(sid).__name__
    if _valid_segment_id_v3_2_1(sid):
        return sid, "valid", sid_type
    return None, "invalid", sid_type


def _passport_segment_meta_v3_2_1(
        passports: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strict segment metadata for v3.2.1.

    ``segment_id_status`` is:
      * ``unique`` — one record for a present valid segment_id;
      * ``segment_id_duplicate`` — multiple records, one canonical
        content hash (exact duplicate passport records);
      * ``segment_id_collision`` — multiple distinct content hashes
        for one valid segment_id;
      * ``absent`` — missing/null segment_id;
      * ``invalid_segment_id`` — present but not a non-empty,
        non-whitespace string.

    ``fingerprint`` and affected ``record_key`` values bind identity to
    the COMPLETE canonical-content SHA-256 digest."""
    records: List[Dict[str, Any]] = []
    sid_index: Dict[str, Dict[str, Any]] = {}
    for pos, p in enumerate(passports):
        content_hash = _passport_content_hash_v3_2(p)
        sid_text, kind, sid_type = _segment_id_state_v3_2_1(p)
        if kind == "valid":
            sid_label = sid_text
        elif kind == "absent":
            sid_label = _ABSENT_SEGMENT_LABEL_V3_2_1
        else:
            sid_label = _INVALID_SEGMENT_LABEL_V3_2_1
        meta = {"passport": p, "record_index": pos,
                "segment_id": sid_text,
                "segment_id_kind": kind,
                "segment_id_type": sid_type,
                "segment_id_status": "unique",
                "content_hash": content_hash,
                "content_hash_short": content_hash[:16],
                "fingerprint": f"{sid_label}:sha256:{content_hash}",
                "record_key": sid_text or sid_label}
        records.append(meta)
        if kind == "valid":
            ent = sid_index.setdefault(
                sid_text, {"content_hashes": set(), "count": 0})
            ent["content_hashes"].add(content_hash)
            ent["count"] += 1

    for meta in records:
        kind = meta["segment_id_kind"]
        if kind == "absent":
            meta["segment_id_status"] = "absent"
        elif kind == "invalid":
            meta["segment_id_status"] = "invalid_segment_id"
        else:
            ent = sid_index[meta["segment_id"]]
            if len(ent["content_hashes"]) > 1:
                meta["segment_id_status"] = "segment_id_collision"
            elif ent["count"] > 1:
                meta["segment_id_status"] = "segment_id_duplicate"

    ordinal_index: Dict[tuple, int] = {}
    for meta in records:
        if meta["segment_id_status"] == "unique":
            meta["record_key"] = meta["segment_id"]
            continue
        sid_key = (meta["segment_id"] if meta["segment_id_kind"]
                   == "valid" else
                   (_ABSENT_SEGMENT_LABEL_V3_2_1
                    if meta["segment_id_kind"] == "absent" else
                    _INVALID_SEGMENT_LABEL_V3_2_1))
        ck = (sid_key, meta["content_hash"])
        ordinal = ordinal_index.get(ck, 0)
        ordinal_index[ck] = ordinal + 1
        meta["record_key"] = (
            f"{sid_key}|sha256:{meta['content_hash']}|{ordinal}")
    return records


def _passport_fingerprint_v3_2_1(p: Dict[str, Any],
                                 meta: Dict[str, Any] = None) -> str:
    """Deterministic full-digest content-bound fingerprint."""
    if meta is not None:
        return meta["fingerprint"]
    content_hash = _passport_content_hash_v3_2(p)
    _sid_text, kind, _sid_type = _segment_id_state_v3_2_1(p)
    if kind == "valid":
        sid_label = _sid_text
    elif kind == "absent":
        sid_label = _ABSENT_SEGMENT_LABEL_V3_2_1
    else:
        sid_label = _INVALID_SEGMENT_LABEL_V3_2_1
    return f"{sid_label}:sha256:{content_hash}"


def _worst_segment_status_v3_2_1(statuses: List[str]) -> str:
    return max(statuses,
               key=lambda s: _SEGMENT_STATUS_RANK_V3_2_1.get(s, 1),
               default="unique")


def _temporal_groups_v3_2_1(passports: List[Dict[str, Any]]
                            ) -> Dict[Any, Dict[str, Any]]:
    """v3.2.1 grouping: v3.2 canonical grouping with strict segment-ID
    metadata, full-digest isolated fingerprints and invalid-ID
    diagnostics. Every affected record is retained."""
    metas = _passport_segment_meta_v3_2_1(passports)
    groups: Dict[Any, Dict[str, Any]] = {}
    for meta in metas:
        p = meta["passport"]
        ident = _obs_graph.scope_identity(p)
        cf = _obs_graph.scope_identity_conflicts(p)
        missing = [d for d in _REQUIRED_KNOWN_DIMS
                   if ident.get(d) in (None,
                                       _obs_graph.UNKNOWN_SCOPE_DIM)]
        if missing or cf:
            key = ("__isolated__", meta["fingerprint"])
            isolated = True
        else:
            key = tuple(ident[d] for d in _GROUP_IDENTITY_DIMS) + (
                p["segment"]["window_index"],)
            isolated = False
        g = groups.get(key)
        if g is None:
            g = {"key": key, "identity": dict(ident),
                 "members": {}, "conflicts": {},
                 "isolated": isolated,
                 "isolation_reasons": (
                     (["missing_identity_dims:" + ",".join(missing)]
                      if missing else [])
                     + (["conflicting_identity_dims"] if cf else [])),
                 "passport_meta": {}}
            if isolated:
                g["label"] = f"iso:{meta['fingerprint']}"
                g["ident6"] = tuple(
                    ident[d] for d in _GROUP_IDENTITY_DIMS) + (
                    p["segment"]["window_index"],)
            else:
                g["label"] = _group_label(key)
                g["ident6"] = key
            groups[key] = g
        mk = (ident["device_id"], ident["stream_id"])
        g["members"].setdefault(mk, []).append(p)
        g["passport_meta"][id(p)] = meta
        if cf:
            g["conflicts"][meta["record_key"]] = cf

    for g in groups.values():
        group_metas = list(g["passport_meta"].values())
        statuses = [m["segment_id_status"] for m in group_metas]
        g["segment_id_status"] = _worst_segment_status_v3_2_1(statuses)
        g["segment_id_collisions"] = sorted({
            m["segment_id"] for m in group_metas
            if m["segment_id_status"] == "segment_id_collision"})
        g["segment_id_duplicates"] = sorted({
            m["segment_id"] for m in group_metas
            if m["segment_id_status"] == "segment_id_duplicate"})
        g["invalid_segment_id_count"] = sum(
            1 for m in group_metas
            if m["segment_id_status"] == "invalid_segment_id")
        g["invalid_segment_id_types"] = sorted({
            m["segment_id_type"] for m in group_metas
            if m["segment_id_status"] == "invalid_segment_id"
            and m["segment_id_type"]})
        if g["isolated"]:
            if g["segment_id_collisions"]:
                g["isolation_reasons"].append(
                    "segment_id_collision:"
                    + ",".join(g["segment_id_collisions"]))
            if g["segment_id_duplicates"]:
                g["isolation_reasons"].append(
                    "segment_id_duplicate:"
                    + ",".join(g["segment_id_duplicates"]))
            if g["invalid_segment_id_count"]:
                g["isolation_reasons"].append("invalid_segment_id")
        for mk in g["members"]:
            g["members"][mk].sort(
                key=lambda p: (
                    g["passport_meta"][id(p)]["content_hash"],
                    g["passport_meta"][id(p)]["record_index"]))
    return groups


def _member_segment_diagnostics_v3_2_1(
        group: Dict[str, Any],
        member_passports: List[Dict[str, Any]]) -> Dict[str, Any]:
    metas = [group["passport_meta"][id(p)] for p in member_passports]
    statuses = [m["segment_id_status"] for m in metas]
    invalid_types = sorted({m["segment_id_type"] for m in metas
                            if m["segment_id_status"]
                            == "invalid_segment_id"
                            and m["segment_id_type"]})
    return {
        "segment_id_status": _worst_segment_status_v3_2_1(statuses),
        "segment_id_unambiguous": all(s == "unique"
                                      for s in statuses),
        "segment_id_collisions": sorted({
            m["segment_id"] for m in metas
            if m["segment_id_status"] == "segment_id_collision"}),
        "segment_id_duplicates": sorted({
            m["segment_id"] for m in metas
            if m["segment_id_status"] == "segment_id_duplicate"}),
        "invalid_segment_id_count": sum(
            1 for s in statuses if s == "invalid_segment_id"),
        "invalid_segment_id_types": invalid_types,
        "passport_fingerprints": sorted(m["fingerprint"]
                                        for m in metas),
    }


def _sample_coverage_v3_2_1(member_passports: List[Dict[str, Any]]
                            ) -> Dict[str, Any]:
    """Strict sample/row-bound coverage for v3.2.1.

    ``row_bounds`` remains the coarse state (``unavailable`` /
    ``present`` / ``invalid``); ``row_bounds_state`` gives the exact
    classification. Absent or explicit-null bounds are unavailable under
    the historical compatibility rule; every partial or malformed
    bound is invalid and sets ``coverage_ok=False``."""
    p = member_passports[0]
    seg = p.get("segment", {})
    ns = seg.get("n_samples")
    problems = []
    if not _strict_int_v3_2_1(ns):
        problems.append("n_samples_missing_or_non_integer")
    elif ns <= 0:
        problems.append("n_samples_non_positive")

    rs_present = "row_start" in seg
    re_present = "row_end_exclusive" in seg
    rs = seg.get("row_start")
    re_ = seg.get("row_end_exclusive")

    if not rs_present and not re_present:
        bounds_state = "absent"
        bounds_ok = None
    elif rs_present and re_present and rs is None and re_ is None:
        bounds_state = "null"
        bounds_ok = None
    elif rs_present != re_present:
        bounds_state = "partial"
        bounds_ok = False
        problems.append("row_start_missing" if not rs_present
                        else "row_end_exclusive_missing")
    else:
        bounds_state = "present"
        bounds_ok = True
        if rs is None or re_ is None:
            bounds_ok = False
            bounds_state = "invalid"
            problems.append("row_bound_null")
        else:
            if not _strict_int_v3_2_1(rs) or \
                    not _strict_int_v3_2_1(re_):
                bounds_ok = False
                bounds_state = "invalid"
                problems.append("row_bound_non_integer")
            else:
                if rs < 0:
                    problems.append("row_start_negative")
                    bounds_ok = False
                if re_ <= rs:
                    problems.append("row_end_not_after_start")
                    bounds_ok = False
                if _strict_int_v3_2_1(ns) and ns > 0 and \
                        ns != re_ - rs:
                    problems.append("n_samples_span_mismatch")
                    bounds_ok = False

    basis_present = "row_index_basis" in seg
    basis = seg.get("row_index_basis")
    basis_valid = True
    if basis_present and basis != "parsed_row_index":
        basis_valid = False
        problems.append("row_index_basis_invalid")

    coarse_bounds = {"absent": "unavailable", "null": "unavailable",
                     "partial": "invalid", "invalid": "invalid",
                     "present": "present"}[bounds_state]
    coverage_ok = not problems
    return {"n_samples": ns if _strict_int_v3_2_1(ns) else None,
            "row_start": rs, "row_end_exclusive": re_,
            "row_bounds": coarse_bounds,
            "row_bounds_state": bounds_state,
            "row_bounds_valid": bounds_ok,
            "row_index_basis": basis if basis_present else None,
            "row_index_basis_present": basis_present,
            "row_index_basis_valid": basis_valid,
            "coverage_ok": coverage_ok,
            "problems": problems}


def _bundle_completeness_v3_2_1(group: Dict[str, Any],
                                req: Dict[str, Any]
                                ) -> Dict[str, Any]:
    """v3.2.1 completeness: v3.2 checks with strict row-bound coverage,
    strict segment-ID validation and full-digest identity keys."""
    members = group["members"]
    member_diag = {}
    for (d, s), ps in sorted(members.items()):
        lbl = _member_label(d, s)
        diag = _member_issues(ps)
        diag.update(_member_segment_diagnostics_v3_2_1(group, ps))
        diag["sample_coverage"] = _sample_coverage_v3_2_1(ps)
        diag["role"] = _member_role(d, s, req)
        diag["eligible"] = (diag["role"] in ("required", "optional")
                            and not diag["unknown_device_or_stream"]
                            and not diag["duplicate_or_conflicting"])
        diag["qualifies_for_min_valid_members"] = (
            diag["eligible"]
            and diag["sample_coverage"]["coverage_ok"]
            and diag["segment_id_unambiguous"])
        member_diag[lbl] = diag
    present_devices = sorted({d for (d, _s) in members})
    required_devices = sorted(req["required_devices"])
    optional_devices = sorted(req["optional_devices"])
    missing_devices = [d for d in required_devices
                       if d not in present_devices]
    unexpected_devices = [d for d in present_devices
                          if d not in required_devices
                          and d not in optional_devices]

    contract_errors = _requirement_contract_errors(req)

    missing_required_members = []
    ambiguous_required_members = []
    invalid_required_members = []
    segment_id_ambiguous_required_members = []
    unexpected_streams = {}
    per_member_coverage = {}
    required_member_labels = []

    for dev in required_devices:
        contract = DEVICE_STREAM_REQUIREMENTS.get(dev)
        if contract is None:
            continue
        req_streams = set(contract.get("required_streams", ()))
        opt_streams = set(contract.get("optional_streams", ()))
        present_streams = {s for (d, s) in members if d == dev}
        for s in sorted(req_streams):
            label = _member_label(dev, s)
            required_member_labels.append(label)
            ps = members.get((dev, s))
            if ps is None:
                missing_required_members.append(label)
                continue
            diag = member_diag[label]
            if diag["duplicate_or_conflicting"]:
                ambiguous_required_members.append(label)
                continue
            if not diag["segment_id_unambiguous"]:
                ambiguous_required_members.append(label)
                segment_id_ambiguous_required_members.append(label)
                continue
            if diag["unknown_device_or_stream"]:
                invalid_required_members.append(label)
                continue
            cov = diag["sample_coverage"]
            per_member_coverage[label] = cov
            if not cov["coverage_ok"]:
                invalid_required_members.append(label)
        for s in sorted(present_streams - req_streams - opt_streams):
            unexpected_streams.setdefault(dev, []).append(s)

    for dev in optional_devices:
        if dev in present_devices:
            contract = DEVICE_STREAM_REQUIREMENTS.get(dev, {})
            known = (set(contract.get("required_streams", ()))
                     | set(contract.get("optional_streams", ())))
            for s in sorted({s for (d, s) in members
                             if d == dev} - known):
                unexpected_streams.setdefault(dev, []).append(s)

    coverage_counts = [c["n_samples"] for c in
                       per_member_coverage.values()
                       if c["coverage_ok"]]
    coverage_mismatched = False
    if req.get("equal_sample_coverage_required") and \
            len(coverage_counts) > 1 and \
            len(set(coverage_counts)) > 1:
        coverage_mismatched = True

    min_required = int(req.get("min_valid_members", 0) or 0)
    eligible_members = sorted(
        lbl for lbl, d in member_diag.items() if d["eligible"])
    coverage_valid_members = sorted(
        lbl for lbl, d in member_diag.items()
        if d["eligible"] and d["sample_coverage"]["coverage_ok"])
    qualifying_members = sorted(
        lbl for lbl, d in member_diag.items()
        if d["qualifies_for_min_valid_members"])
    segment_id_ambiguous_members = sorted(
        lbl for lbl, d in member_diag.items()
        if not d["segment_id_unambiguous"])
    invalid_segment_id_members = sorted(
        lbl for lbl, d in member_diag.items()
        if d["segment_id_status"] == "invalid_segment_id")
    segment_id_blocked_qualifiers = sorted(
        lbl for lbl, d in member_diag.items()
        if d["eligible"]
        and d["sample_coverage"]["coverage_ok"]
        and not d["segment_id_unambiguous"])
    n_qualifying = len(qualifying_members)
    min_members_met = (n_qualifying >= min_required
                       if min_required else True)

    if req["multi_device_required"]:
        coverage_map = per_member_coverage
    else:
        coverage_map = {
            lbl: member_diag[lbl]["sample_coverage"]
            for lbl in eligible_members}

    all_segment_collisions = sorted({
        sid for d in member_diag.values()
        for sid in d["segment_id_collisions"]})
    all_segment_duplicates = sorted({
        sid for d in member_diag.values()
        for sid in d["segment_id_duplicates"]})

    identity = _group_identity_status(group["conflicts"],
                                      group["identity"])
    if req["multi_device_required"]:
        complete = (not missing_devices
                    and not missing_required_members
                    and not ambiguous_required_members
                    and not invalid_required_members
                    and not coverage_mismatched
                    and not contract_errors
                    and identity["identity_ok"])
    else:
        complete = (min_members_met
                    and not contract_errors
                    and identity["identity_ok"])

    member_coverage_summary = {}
    if not req["multi_device_required"]:
        member_coverage_summary = {
            lbl: {
                "role": d["role"],
                "eligible": d["eligible"],
                "segment_id_status": d["segment_id_status"],
                "segment_id_unambiguous":
                    d["segment_id_unambiguous"],
                "coverage_ok": d["sample_coverage"]["coverage_ok"],
                "qualifies_for_min_valid_members":
                    d["qualifies_for_min_valid_members"],
            } for lbl, d in sorted(member_diag.items())}

    return {
        "complete": complete,
        "identity": identity,
        "contract_errors": contract_errors,
        "required_devices": required_devices,
        "optional_devices": optional_devices,
        "present_devices": present_devices,
        "missing_devices": missing_devices,
        "unexpected_devices": unexpected_devices,
        "required_members": required_member_labels,
        "missing_required_members": missing_required_members,
        "ambiguous_required_members": ambiguous_required_members,
        "invalid_required_members": invalid_required_members,
        "segment_id_ambiguous_members": segment_id_ambiguous_members,
        "invalid_segment_id_members": invalid_segment_id_members,
        "segment_id_ambiguous_required_members":
            segment_id_ambiguous_required_members,
        "segment_id_blocked_qualifiers":
            segment_id_blocked_qualifiers,
        "segment_id_collisions": all_segment_collisions,
        "segment_id_duplicates": all_segment_duplicates,
        "unexpected_streams": unexpected_streams,
        "member_diagnostics": member_diag,
        "member_coverage_summary": member_coverage_summary,
        "sample_coverage": coverage_map,
        "coverage_mismatched": coverage_mismatched,
        "min_valid_members_required": min_required,
        "eligible_members": eligible_members,
        "coverage_valid_members": coverage_valid_members,
        "qualifying_members": qualifying_members,
        "n_qualifying_members": n_qualifying,
        "min_members_met": min_members_met,
        "n_samples_per_member": {lbl: c["n_samples"] for lbl, c in
                                 coverage_map.items()},
        "row_spans": {lbl: {"row_start": c["row_start"],
                            "row_end_exclusive":
                                c["row_end_exclusive"],
                            "row_bounds": c["row_bounds"],
                            "row_bounds_state":
                                c["row_bounds_state"]}
                      for lbl, c in coverage_map.items()},
        "note": ("v3.2.1: completeness requires every required "
                 "(device,stream) member present exactly once with "
                 "strictly valid sample coverage, known group "
                 "identity and an unambiguous valid string "
                 "segment_id; single-device profiles report coverage "
                 "for every role-eligible member and require "
                 "min_valid_members qualifying members. eligible "
                 "means role eligibility only; qualifying_members is "
                 "the sole min_valid_members qualification signal "
                 "and non-qualifying members are not authorized "
                 "training members merely because the parent bundle "
                 "is selected"),
    }


def _group_verdict_base_v3_2_1(group: Dict[str, Any], uc: str,
                               req: Dict[str, Any],
                               comp: Dict[str, Any],
                               assoc: str,
                               bundle_gates: bool = True
                               ) -> tuple:
    """v3.2.1 shared verdict logic: v3.2 gating plus explicit
    invalid-segment-ID reasons when they contribute to a blocked
    verdict."""
    reasons = []
    assoc_applies = bool(req.get("association_applies", True))
    if bundle_gates and assoc_applies:
        if assoc == "NOT_ASSESSED":
            return "BLOCKED_NOT_ESTABLISHED", \
                ["association_not_assessed"]
        if req["requires_synchronization"] and assoc != "PASS":
            return "BLOCKED_NOT_ESTABLISHED", \
                ["synchronization_required_but_association_warning"]
    ident = comp["identity"]
    if not ident["identity_ok"]:
        if ident["missing_identity_dims"]:
            reasons.append("missing_identity_dims:"
                           + ",".join(ident["missing_identity_dims"]))
        if ident["conflicting_identity_dims"]:
            reasons.append("conflicting_identity_dims:"
                           + ",".join(ident["conflicting_identity_dims"]))
        return "BLOCKED_NOT_ESTABLISHED", reasons
    if comp["contract_errors"]:
        return "BLOCKED_NOT_ESTABLISHED", [
            "invalid_requirement_contract:"
            + ",".join(comp["contract_errors"])]
    if req["multi_device_required"]:
        if bundle_gates and not comp["complete"]:
            if comp["missing_devices"]:
                reasons.append("missing_devices:"
                               + ",".join(comp["missing_devices"]))
            if comp["missing_required_members"]:
                reasons.append("missing_required_members:"
                               + ",".join(
                                   comp["missing_required_members"]))
            if comp["ambiguous_required_members"]:
                reasons.append("ambiguous_required_members:"
                               + ",".join(
                                   comp["ambiguous_required_members"]))
            if comp["invalid_required_members"]:
                reasons.append("invalid_required_members:"
                               + ",".join(
                                   comp["invalid_required_members"]))
            if comp["coverage_mismatched"]:
                reasons.append("sample_coverage_mismatch")
            if comp["segment_id_ambiguous_required_members"]:
                reasons.append(
                    "segment_id_ambiguous_required_members:"
                    + ",".join(
                        comp["segment_id_ambiguous_required_members"]))
                for sid in comp["segment_id_collisions"]:
                    reasons.append(f"segment_id_collision:{sid}")
                for sid in comp["segment_id_duplicates"]:
                    reasons.append(f"segment_id_duplicate:{sid}")
            if comp.get("invalid_segment_id_members"):
                reasons.append("invalid_segment_id_members:"
                               + ",".join(
                                   comp["invalid_segment_id_members"]))
            return "BLOCKED_NOT_ESTABLISHED", reasons
        if not bundle_gates and comp["ambiguous_required_members"]:
            return "BLOCKED_NOT_ESTABLISHED", [
                "ambiguous_required_members:"
                + ",".join(comp["ambiguous_required_members"])]
    elif not comp["min_members_met"]:
        reasons.append(
            f"min_valid_members_unmet:"
            f"{comp['n_qualifying_members']}<"
            f"{comp['min_valid_members_required']}")
        if comp["segment_id_blocked_qualifiers"]:
            reasons.append(
                "segment_id_ambiguous_qualifiers:"
                + ",".join(comp["segment_id_blocked_qualifiers"]))
            for sid in comp["segment_id_collisions"]:
                reasons.append(f"segment_id_collision:{sid}")
            for sid in comp["segment_id_duplicates"]:
                reasons.append(f"segment_id_duplicate:{sid}")
        if comp.get("invalid_segment_id_members"):
            reasons.append("invalid_segment_id_members:"
                           + ",".join(
                               comp["invalid_segment_id_members"]))
        return "BLOCKED_NOT_ESTABLISHED", reasons

    mv = _member_verdicts(group, uc)
    gating = _gating_labels(comp, req)
    gating_vs = [mv[lbl] for lbl in gating if lbl in mv]
    if not gating_vs:
        return "BLOCKED_NOT_ESTABLISHED", ["no_gating_member_evidence"]
    agg = _worst_verdict(gating_vs)
    if bundle_gates and assoc_applies and agg == "ADMISSIBLE" \
            and assoc != "PASS":
        agg = "CONDITIONAL"
    return agg, reasons


def _member_detail_v3_2_1(twid: str, g: Dict[str, Any],
                          comp: Dict[str, Any], uc: str,
                          vs: Dict[str, str],
                          extra: Dict[str, Any]) -> Dict[str, Any]:
    detail = _member_detail_v3_1(twid, g, comp, uc, vs, extra)
    detail.update({
        "segment_id_status": g.get("segment_id_status", "unique"),
        "segment_id_collisions": g.get("segment_id_collisions", []),
        "segment_id_duplicates": g.get("segment_id_duplicates", []),
        "invalid_segment_id_count": g.get(
            "invalid_segment_id_count", 0),
        "invalid_segment_id_types": g.get(
            "invalid_segment_id_types", []),
    })
    return detail


def temporal_window_views_v3_2_1(passports: List[Dict[str, Any]]
                                ) -> Dict[str, Any]:
    """Granularity B v3.2.1: temporal windows with strict segment-ID
    validation and full-digest isolated identities."""
    groups = _temporal_groups_v3_2_1(passports)
    assoc = ASSOCIATION_EVIDENCE["status"]
    ordered = sorted(groups.values(), key=lambda g: g["label"])
    out: Dict[str, Any] = {}
    for uc in spec.USE_CASES:
        req = USE_CASE_DEVICE_REQUIREMENTS_V3_2[uc]
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        member_detail = {}
        for g in ordered:
            twid = f"tw:{g['label']}"
            comp = _bundle_completeness_v3_2_1(g, req)
            vs = _member_verdicts(g, uc)
            agg, reasons = _group_verdict_base_v3_2_1(
                g, uc, req, comp, assoc, bundle_gates=False)
            buckets[_bucket_for(agg)].append(twid)
            member_detail[twid] = _member_detail_v3_2_1(
                twid, g, comp, uc, vs,
                {"verdict_gate_reasons": reasons,
                 "n_members": len(g["members"]),
                 "n_passports": sum(len(ps) for ps in
                                    g["members"].values())})
        n = len(ordered)
        out[uc] = {
            "granularity": "temporal_window",
            "policy_version": POLICY_VERSION_V3_2_1,
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "identity_isolation": ("passports with missing required "
                                   "identity dims or conflicting "
                                   "aliases are isolated per-"
                                   "passport-content full SHA-256 "
                                   "fingerprint; segment_id "
                                   "collisions, duplicates and "
                                   "invalid IDs are explicit and "
                                   "non-qualifying"),
            "aggregation": ("worst_of_gating_member_verdicts; "
                            "identity/ambiguity/segment-ID gates; "
                            "optional/unexpected members never gate"),
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "n_temporal_windows": n,
            "member_verdicts": member_detail,
        }
    return {"policy_version": POLICY_VERSION_V3_2_1,
            "granularity": "temporal_window",
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "identity_isolation": ("per-passport iso:<segment_id-or-"
                                   "invalid/absent-label:sha256:"
                                   "full-digest>; segment_id "
                                   "collisions/duplicates/invalid "
                                   "explicit"),
            "n_temporal_windows": len(ordered),
            "views": out}


def bundle_views_v3_2_1(passports: List[Dict[str, Any]]
                        ) -> Dict[str, Any]:
    """Granularity C v3.2.1: v3.2 bundles with strict input integrity."""
    groups = _temporal_groups_v3_2_1(passports)
    assoc = ASSOCIATION_EVIDENCE["status"]
    ordered = sorted(groups.values(), key=lambda g: g["label"])
    selection_contract = {
        "group_level_selection": (
            "the bundle verdict describes admissibility of the "
            "use-case selection unit only; it does not by itself "
            "authorize every member passport for training"),
        "qualifying_members": (
            "for single-device minimum-member profiles, members "
            "satisfying min_valid_members are listed in "
            "completeness.qualifying_members"),
        "member_authorization": (
            "a downstream consumer must not treat non-qualifying "
            "members as authorized training members merely because "
            "the parent bundle is selected"),
    }
    out: Dict[str, Any] = {}
    for uc in spec.USE_CASES:
        req = USE_CASE_DEVICE_REQUIREMENTS_V3_2[uc]
        assoc_applies = bool(req.get("association_applies", True))
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        restrictions: Dict[str, List[str]] = {}
        member_detail = {}
        for g in ordered:
            bid = f"bundle:{g['label']}"
            comp = _bundle_completeness_v3_2_1(g, req)
            vs = _member_verdicts(g, uc)
            agg, gate_reasons = _group_verdict_base_v3_2_1(
                g, uc, req, comp, assoc)
            b = _bucket_for(agg)
            buckets[b].append(bid)
            member_detail[bid] = _member_detail_v3_2_1(
                bid, g, comp, uc, vs,
                {"multi_device_required":
                     req["multi_device_required"],
                 "requires_synchronization":
                     req["requires_synchronization"],
                 "min_valid_members_required":
                     comp["min_valid_members_required"],
                 "association_applies": assoc_applies,
                 "completeness": comp,
                 "verdict_gate_reasons": gate_reasons})
            if agg == "CONDITIONAL":
                restrictions[bid] = _association_restriction_v3_2(
                    assoc_applies, assoc)
                for lbl, v in vs.items():
                    if v == "CONDITIONAL":
                        restrictions[bid] += [
                            f"{lbl}: {r}" for r in
                            _member_conditional_restrictions(
                                g, lbl, uc)]
            if gate_reasons:
                restrictions.setdefault(bid, []).extend(
                    f"verdict_gate: {r}" for r in gate_reasons)
        n = len(ordered)
        out[uc] = {
            "granularity": "multi_device_bundle",
            "policy_version": POLICY_VERSION_V3_2_1,
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "use_case_device_requirements":
                USE_CASE_DEVICE_REQUIREMENTS_V3_2,
            "device_stream_requirements":
                DEVICE_STREAM_REQUIREMENTS,
            "derived_required_devices": REQUIRED_BUNDLE_DEVICES,
            "derived_required_streams": list(
                REQUIRED_BUNDLE_STREAMS),
            "association_evidence": ASSOCIATION_EVIDENCE,
            "selection_contract": selection_contract,
            "aggregation": ("worst_of_gating_member_verdicts "
                            "(required slots for multi-device UCs; "
                            "eligible members for single-device UCs); "
                            "optional/unexpected members never gate; "
                            "association restriction applies only "
                            "when association_applies and evidence "
                            "is not PASS; incomplete mandatory "
                            "bundles, unmet min_valid_members, "
                            "strict-invalid row bounds and "
                            "segment-ID ambiguity/invalidity are "
                            "BLOCKED_NOT_ESTABLISHED"),
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "conditional_restrictions": restrictions,
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "n_bundles": n,
            "bundle_members": member_detail,
        }
    return {"policy_version": POLICY_VERSION_V3_2_1,
            "granularity": "multi_device_bundle",
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "use_case_device_requirements":
                USE_CASE_DEVICE_REQUIREMENTS_V3_2,
            "device_stream_requirements":
                DEVICE_STREAM_REQUIREMENTS,
            "association_evidence": ASSOCIATION_EVIDENCE,
            "selection_contract": selection_contract,
            "n_bundles": len(ordered),
            "views": out}


def _device_window_views_v3_2_1(
        passports: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Granularity A v3.2.1: strict segment-ID validation, full-digest
    record keys and record-based coverage."""
    metas = _passport_segment_meta_v3_2_1(passports)
    status_counts = Counter(m["segment_id_status"] for m in metas)
    affected_records = sorted([{
        "record_key": m["record_key"],
        "segment_id": m["segment_id"],
        "segment_id_status": m["segment_id_status"],
        "segment_id_type": m["segment_id_type"],
        "content_hash_short": m["content_hash_short"],
        "content_hash": m["content_hash"],
    } for m in metas if m["segment_id_status"] != "unique"],
        key=lambda r: r["record_key"])
    views = {}
    for uc in spec.USE_CASES:
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        bucket_passports: Dict[str, List[Dict[str, Any]]] = {
            k: [] for k in buckets}
        restrictions: Dict[str, List[str]] = {}
        reasons = Counter()
        for meta in sorted(metas, key=lambda m: m["record_key"]):
            p = meta["passport"]
            record_key = meta["record_key"]
            v = p["use_case_verdicts"][uc]["verdict"]
            b = _bucket_for(v)
            buckets[b].append(record_key)
            bucket_passports[b].append(p)
            if v == "CONDITIONAL":
                restrictions[record_key] = _restrictions_for(p, uc)
            reasons.update(p["use_case_verdicts"][uc]["reason_codes"])
        n = len(metas)
        views[uc] = {
            "granularity": "device_window",
            "policy_version": POLICY_VERSION_V3_2_1,
            "record_key_semantics": ("segment_id for unique valid "
                                     "string records; full-digest "
                                     "content-bound record_key for "
                                     "duplicate/conflicting/absent/"
                                     "invalid segment_ids"),
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "conditional_restrictions": restrictions,
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "coverage": {k: _coverage_records_v3_2(v)
                         for k, v in bucket_passports.items()},
            "reason_code_distribution": dict(reasons.most_common()),
            "notes": ("blocked_retained segments remain available for "
                      "reassessment against other use cases; excluded "
                      "segments carry INADMISSIBLE verdicts only; "
                      "duplicate/conflicting/invalid segment_ids use "
                      "content-bound record keys"),
        }
    return {"policy_version": POLICY_VERSION_V3_2_1,
            "granularity": "device_window",
            "record_key_semantics": ("segment_id for unique valid "
                                     "string records; full-digest "
                                     "content-bound record_key for "
                                     "duplicate/conflicting/absent/"
                                     "invalid segment_ids"),
            "segment_id_status_counts": {
                k: status_counts[k] for k in sorted(status_counts)},
            "affected_segment_id_records": affected_records,
            "views": views}


def build_corpus_views_v3_2_1(passports: List[Dict[str, Any]]
                              ) -> Dict[str, Any]:
    return {
        "policy_version": POLICY_VERSION_V3_2_1,
        "supersedes": POLICY_VERSION_V3_2,
        "correction": ("selection topology v3.2.1: strict row-bound "
                       "validation, strict valid-string segment IDs "
                       "and full-SHA-256 content-bound identity keys"),
        "input": {"n_passports": len(passports),
                  "passport_schema": "3g.2.0"},
        "device_window": _device_window_views_v3_2_1(passports),
        "temporal_window": temporal_window_views_v3_2_1(passports),
        "multi_device_bundle": bundle_views_v3_2_1(passports),
    }
# =====================================================================
# Correction 3A.3 — selection policy v3.2.2 (3g.2.selection.v3.2.2)
#
# v3.2.2 preserves the v3.2.1 implementation and closes the reproduced
# record-key namespace collision plus two explicit consumer contracts:
#
#  1. RECORD KEYS USE DISJOINT TYPED NAMESPACES. Unique valid segment
#     IDs become ``sid:v1:<base64url(segment_id)>``; duplicate,
#     conflicting, absent and invalid records become
#     ``record:v1:<full-sha256>:<ordinal>``. A user-supplied segment_id
#     can never occupy the generated ``record:v1`` namespace. Every
#     record_key is globally unique; construction fails closed via
#     ``SelectionValidationError`` if uniqueness cannot be established.
#     The original segment_id is preserved separately.
#
#  2. STRICT CANONICAL JSON FINGERPRINTS. v3.2.1 used
#     ``json.dumps(..., default=str)``. v3.2.2 accepts only JSON-native
#     values, uses sorted keys/compact separators/``allow_nan=False``
#     and rejects sets, tuples, arbitrary objects, non-string dict keys,
#     NaN and infinity with ``SelectionValidationError``. Historical
#     fingerprint functions are unchanged.
#
#  3. ROW-BOUND COVERAGE BASIS. v3.2.1 absent/null bounds remain
#     unavailable under the documented compatibility policy; v3.2.2 adds
#     ``coverage_basis`` = ``sample_count_only`` /
#     ``sample_count_and_row_span`` / ``invalid`` so consumers can
#     distinguish sample-count qualification from validated row spans.
#     ``row_bounds_valid=None`` remains distinct from ``True``.
#
# Historical v1/v2/v3/v3.1/v3.2/v3.2.1 code and artifacts are unchanged.

class SelectionValidationError(ValueError):
    """Raised when a passport cannot be serialized under the strict
    v3.2.2 canonical JSON contract, when segment/record identity cannot
    be validated, or when record-key uniqueness cannot be established.
    Construction fails closed rather than publishing ambiguous output."""


POLICY_VERSION_V3_2_2 = "3g.2.selection.v3.2.2"

_SEGMENT_STATUS_RANK_V3_2_2 = {
    "unique": 0,
    "absent": 1,
    "segment_id_duplicate": 2,
    "segment_id_collision": 3,
    "invalid_segment_id": 4,
}

_ABSENT_SEGMENT_LABEL_V3_2_2 = "<absent-segment-id>"
_INVALID_SEGMENT_LABEL_V3_2_2 = "<invalid-segment-id>"


def _strict_int_v3_2_2(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_segment_id_v3_2_2(sid: Any) -> bool:
    return isinstance(sid, str) and bool(sid.strip())


def _segment_id_state_v3_2_2(p: Dict[str, Any]) -> tuple:
    """Return ``(sid_text, status_kind, sid_type)``.

    ``status_kind`` is ``valid`` | ``absent`` | ``invalid``. Only
    ``valid`` string IDs participate in duplicate/collision indexing;
    invalid IDs are still content-hashed and retained."""
    if "segment_id" not in p or p.get("segment_id") is None:
        return None, "absent", None
    sid = p.get("segment_id")
    sid_type = type(sid).__name__
    if _valid_segment_id_v3_2_2(sid):
        return sid, "valid", sid_type
    return None, "invalid", sid_type


def _validate_json_native_v3_2_2(value: Any, path: str = "$") -> None:
    """Strict JSON-native validation for the v3.2.2 fingerprint contract.

    Accepts only null, Boolean, string, integer, finite float, lists of
    supported values, and dictionaries with string keys and supported
    values. Rejects sets, tuples, arbitrary objects, non-string dict
    keys, NaN/infinity and every other unsupported type with a typed
    ``SelectionValidationError``. ``default=str`` is never used."""
    if value is None or isinstance(value, bool) or isinstance(value, str):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SelectionValidationError(
                f"non-finite float at {path}")
        return
    if isinstance(value, list):
        for i, item in enumerate(value):
            _validate_json_native_v3_2_2(item, f"{path}[{i}]")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise SelectionValidationError(
                    f"non-string dict key {k!r} at {path}")
            _validate_json_native_v3_2_2(v, f"{path}.{k}")
        return
    raise SelectionValidationError(
        f"unsupported JSON value {type(value).__name__} at {path}")


def _canonical_passport_json_v3_2_2(p: Dict[str, Any]) -> str:
    """Canonical JSON for v3.2.2 fingerprints: sorted keys, compact
    separators, ``allow_nan=False`` and NO ``default=str``."""
    _validate_json_native_v3_2_2(p)
    return json.dumps(p, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def _passport_content_hash_v3_2_2(p: Dict[str, Any]) -> str:
    return hashlib.sha256(
        _canonical_passport_json_v3_2_2(p).encode("utf-8")).hexdigest()


def _b64url_segment_id_v3_2_2(sid: str) -> str:
    """Injective base64url encoding of a valid UTF-8 segment ID."""
    return base64.urlsafe_b64encode(sid.encode("utf-8")).decode("ascii")


def _passport_segment_meta_v3_2_2(
        passports: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """v3.2.2 segment metadata with disjoint record-key namespaces.

    ``segment_id_status`` is:
      * ``unique`` — one record for a present valid segment_id;
      * ``segment_id_duplicate`` — multiple records, one canonical
        content hash (exact duplicate passport records);
      * ``segment_id_collision`` — multiple distinct content hashes
        for one valid segment_id;
      * ``absent`` — missing/null segment_id;
      * ``invalid_segment_id`` — present but not a non-empty,
        non-whitespace string.

    ``record_key`` is globally unique and namespace-separated:
      * unique valid string IDs -> ``sid:v1:<base64url(segment_id)>``;
      * duplicate/conflicting/absent/invalid records ->
        ``record:v1:<full-sha256>:<ordinal>``.
    A user-supplied segment_id can therefore never occupy the generated
    ``record:v1`` namespace. The original segment_id is preserved in
    ``segment_id``/``segment_id_input``. An explicit uniqueness
    assertion fails closed if any collision remains."""
    records: List[Dict[str, Any]] = []
    sid_index: Dict[str, Dict[str, Any]] = {}
    for pos, p in enumerate(passports):
        content_hash = _passport_content_hash_v3_2_2(p)
        sid_text, kind, sid_type = _segment_id_state_v3_2_2(p)
        if kind == "valid":
            sid_label = sid_text
        elif kind == "absent":
            sid_label = _ABSENT_SEGMENT_LABEL_V3_2_2
        else:
            sid_label = _INVALID_SEGMENT_LABEL_V3_2_2
        meta = {"passport": p, "record_index": pos,
                "segment_id": sid_text,
                "segment_id_kind": kind,
                "segment_id_type": sid_type,
                "segment_id_input": (p.get("segment_id")
                                     if kind == "invalid" else None),
                "segment_id_status": "unique",
                "content_hash": content_hash,
                "content_hash_short": content_hash[:16],
                "fingerprint": f"{sid_label}:sha256:{content_hash}",
                "record_key": None}
        records.append(meta)
        if kind == "valid":
            ent = sid_index.setdefault(
                sid_text, {"content_hashes": set(), "count": 0})
            ent["content_hashes"].add(content_hash)
            ent["count"] += 1

    for meta in records:
        kind = meta["segment_id_kind"]
        if kind == "absent":
            meta["segment_id_status"] = "absent"
        elif kind == "invalid":
            meta["segment_id_status"] = "invalid_segment_id"
        else:
            ent = sid_index[meta["segment_id"]]
            if len(ent["content_hashes"]) > 1:
                meta["segment_id_status"] = "segment_id_collision"
            elif ent["count"] > 1:
                meta["segment_id_status"] = "segment_id_duplicate"

    ordinal_index: Dict[str, int] = {}
    for meta in records:
        if meta["segment_id_status"] == "unique":
            meta["record_key"] = (
                "sid:v1:" + _b64url_segment_id_v3_2_2(
                    meta["segment_id"]))
            continue
        ordinal = ordinal_index.get(meta["content_hash"], 0)
        ordinal_index[meta["content_hash"]] = ordinal + 1
        meta["record_key"] = (
            f"record:v1:{meta['content_hash']}:{ordinal}")

    record_keys = [m["record_key"] for m in records]
    if len(record_keys) != len(set(record_keys)):
        raise SelectionValidationError(
            "v3.2.2 record_key uniqueness assertion failed: "
            f"{len(record_keys)} records produced "
            f"{len(set(record_keys))} distinct record_keys")
    return records


def _passport_fingerprint_v3_2_2(p: Dict[str, Any],
                                 meta: Dict[str, Any] = None) -> str:
    """Deterministic full-digest content-bound fingerprint."""
    if meta is not None:
        return meta["fingerprint"]
    content_hash = _passport_content_hash_v3_2_2(p)
    _sid_text, kind, _sid_type = _segment_id_state_v3_2_2(p)
    if kind == "valid":
        sid_label = _sid_text
    elif kind == "absent":
        sid_label = _ABSENT_SEGMENT_LABEL_V3_2_2
    else:
        sid_label = _INVALID_SEGMENT_LABEL_V3_2_2
    return f"{sid_label}:sha256:{content_hash}"


def _worst_segment_status_v3_2_2(statuses: List[str]) -> str:
    return max(statuses,
               key=lambda s: _SEGMENT_STATUS_RANK_V3_2_2.get(s, 1),
               default="unique")


def _temporal_groups_v3_2_2(passports: List[Dict[str, Any]]
                            ) -> Dict[Any, Dict[str, Any]]:
    """v3.2.2 grouping: v3.2 canonical grouping with strict segment-ID
    metadata, full-digest isolated fingerprints and invalid-ID
    diagnostics. Every affected record is retained."""
    metas = _passport_segment_meta_v3_2_2(passports)
    groups: Dict[Any, Dict[str, Any]] = {}
    for meta in metas:
        p = meta["passport"]
        ident = _obs_graph.scope_identity(p)
        cf = _obs_graph.scope_identity_conflicts(p)
        missing = [d for d in _REQUIRED_KNOWN_DIMS
                   if ident.get(d) in (None,
                                       _obs_graph.UNKNOWN_SCOPE_DIM)]
        if missing or cf:
            key = ("__isolated__", meta["fingerprint"])
            isolated = True
        else:
            key = tuple(ident[d] for d in _GROUP_IDENTITY_DIMS) + (
                p["segment"]["window_index"],)
            isolated = False
        g = groups.get(key)
        if g is None:
            g = {"key": key, "identity": dict(ident),
                 "members": {}, "conflicts": {},
                 "isolated": isolated,
                 "isolation_reasons": (
                     (["missing_identity_dims:" + ",".join(missing)]
                      if missing else [])
                     + (["conflicting_identity_dims"] if cf else [])),
                 "passport_meta": {}}
            if isolated:
                g["label"] = f"iso:{meta['fingerprint']}"
                g["ident6"] = tuple(
                    ident[d] for d in _GROUP_IDENTITY_DIMS) + (
                    p["segment"]["window_index"],)
            else:
                g["label"] = _group_label(key)
                g["ident6"] = key
            groups[key] = g
        mk = (ident["device_id"], ident["stream_id"])
        p_occurrence = dict(p)
        g["members"].setdefault(mk, []).append(p_occurrence)
        g["passport_meta"][id(p_occurrence)] = meta
        if cf:
            g["conflicts"][meta["record_key"]] = cf

    for g in groups.values():
        group_metas = list(g["passport_meta"].values())
        statuses = [m["segment_id_status"] for m in group_metas]
        g["segment_id_status"] = _worst_segment_status_v3_2_2(statuses)
        g["segment_id_collisions"] = sorted({
            m["segment_id"] for m in group_metas
            if m["segment_id_status"] == "segment_id_collision"})
        g["segment_id_duplicates"] = sorted({
            m["segment_id"] for m in group_metas
            if m["segment_id_status"] == "segment_id_duplicate"})
        g["invalid_segment_id_count"] = sum(
            1 for m in group_metas
            if m["segment_id_status"] == "invalid_segment_id")
        g["invalid_segment_id_types"] = sorted({
            m["segment_id_type"] for m in group_metas
            if m["segment_id_status"] == "invalid_segment_id"
            and m["segment_id_type"]})
        if g["isolated"]:
            if g["segment_id_collisions"]:
                g["isolation_reasons"].append(
                    "segment_id_collision:"
                    + ",".join(g["segment_id_collisions"]))
            if g["segment_id_duplicates"]:
                g["isolation_reasons"].append(
                    "segment_id_duplicate:"
                    + ",".join(g["segment_id_duplicates"]))
            if g["invalid_segment_id_count"]:
                g["isolation_reasons"].append("invalid_segment_id")
        for mk in g["members"]:
            g["members"][mk].sort(
                key=lambda p: (
                    g["passport_meta"][id(p)]["content_hash"],
                    g["passport_meta"][id(p)]["record_index"]))
    return groups


def _member_segment_diagnostics_v3_2_2(
        group: Dict[str, Any],
        member_passports: List[Dict[str, Any]]) -> Dict[str, Any]:
    metas = [group["passport_meta"][id(p)] for p in member_passports]
    statuses = [m["segment_id_status"] for m in metas]
    invalid_types = sorted({m["segment_id_type"] for m in metas
                            if m["segment_id_status"]
                            == "invalid_segment_id"
                            and m["segment_id_type"]})
    return {
        "segment_id_status": _worst_segment_status_v3_2_2(statuses),
        "segment_id_unambiguous": all(s == "unique"
                                      for s in statuses),
        "segment_id_collisions": sorted({
            m["segment_id"] for m in metas
            if m["segment_id_status"] == "segment_id_collision"}),
        "segment_id_duplicates": sorted({
            m["segment_id"] for m in metas
            if m["segment_id_status"] == "segment_id_duplicate"}),
        "invalid_segment_id_count": sum(
            1 for s in statuses if s == "invalid_segment_id"),
        "invalid_segment_id_types": invalid_types,
        "record_keys": sorted(m["record_key"] for m in metas),
        "passport_fingerprints": sorted(m["fingerprint"]
                                        for m in metas),
    }


def _sample_coverage_v3_2_2(member_passports: List[Dict[str, Any]]
                            ) -> Dict[str, Any]:
    """v3.2.2 sample/row-bound coverage.

    Same validation semantics as v3.2.1, plus an explicit
    ``coverage_basis`` that distinguishes sample-count-only
    qualification from validated row-span coverage:

      * ``invalid`` — malformed/inconsistent sample or row evidence;
      * ``sample_count_only`` — valid positive ``n_samples`` while row
        bounds are unavailable (absent or explicit null);
      * ``sample_count_and_row_span`` — valid sample count AND valid
        row span.

    ``coverage_ok=True`` never implies that a row span was validated;
    ``row_bounds_valid=None`` remains distinct from ``True``."""
    p = member_passports[0]
    seg = p.get("segment", {})
    ns = seg.get("n_samples")
    problems = []
    if not _strict_int_v3_2_2(ns):
        problems.append("n_samples_missing_or_non_integer")
    elif ns <= 0:
        problems.append("n_samples_non_positive")

    rs_present = "row_start" in seg
    re_present = "row_end_exclusive" in seg
    rs = seg.get("row_start")
    re_ = seg.get("row_end_exclusive")

    if not rs_present and not re_present:
        bounds_state = "absent"
        bounds_ok = None
    elif rs_present and re_present and rs is None and re_ is None:
        bounds_state = "null"
        bounds_ok = None
    elif rs_present != re_present:
        bounds_state = "partial"
        bounds_ok = False
        problems.append("row_start_missing" if not rs_present
                        else "row_end_exclusive_missing")
    else:
        bounds_state = "present"
        bounds_ok = True
        if rs is None or re_ is None:
            bounds_ok = False
            bounds_state = "invalid"
            problems.append("row_bound_null")
        else:
            if not _strict_int_v3_2_2(rs) or \
                    not _strict_int_v3_2_2(re_):
                bounds_ok = False
                bounds_state = "invalid"
                problems.append("row_bound_non_integer")
            else:
                if rs < 0:
                    problems.append("row_start_negative")
                    bounds_ok = False
                if re_ <= rs:
                    problems.append("row_end_not_after_start")
                    bounds_ok = False
                if _strict_int_v3_2_2(ns) and ns > 0 and \
                        ns != re_ - rs:
                    problems.append("n_samples_span_mismatch")
                    bounds_ok = False

    basis_present = "row_index_basis" in seg
    basis = seg.get("row_index_basis")
    basis_valid = True
    if basis_present and basis != "parsed_row_index":
        basis_valid = False
        problems.append("row_index_basis_invalid")

    coarse_bounds = {"absent": "unavailable", "null": "unavailable",
                     "partial": "invalid", "invalid": "invalid",
                     "present": "present"}[bounds_state]
    coverage_ok = not problems
    if coverage_ok:
        if bounds_state in ("absent", "null"):
            coverage_basis = "sample_count_only"
        else:
            coverage_basis = "sample_count_and_row_span"
    else:
        coverage_basis = "invalid"
    return {"n_samples": ns if _strict_int_v3_2_2(ns) else None,
            "row_start": rs, "row_end_exclusive": re_,
            "row_bounds": coarse_bounds,
            "row_bounds_state": bounds_state,
            "row_bounds_valid": bounds_ok,
            "coverage_basis": coverage_basis,
            "row_index_basis": basis if basis_present else None,
            "row_index_basis_present": basis_present,
            "row_index_basis_valid": basis_valid,
            "coverage_ok": coverage_ok,
            "problems": problems}


def _bundle_completeness_v3_2_2(group: Dict[str, Any],
                                req: Dict[str, Any]
                                ) -> Dict[str, Any]:
    """v3.2.2 completeness: v3.2 checks with strict row-bound coverage,
    strict segment-ID validation and full-digest identity keys."""
    members = group["members"]
    member_diag = {}
    for (d, s), ps in sorted(members.items()):
        lbl = _member_label(d, s)
        diag = _member_issues(ps)
        diag.update(_member_segment_diagnostics_v3_2_2(group, ps))
        diag["sample_coverage"] = _sample_coverage_v3_2_2(ps)
        diag["role"] = _member_role(d, s, req)
        diag["eligible"] = (diag["role"] in ("required", "optional")
                            and not diag["unknown_device_or_stream"]
                            and not diag["duplicate_or_conflicting"])
        diag["qualifies_for_min_valid_members"] = (
            diag["eligible"]
            and diag["sample_coverage"]["coverage_ok"]
            and diag["segment_id_unambiguous"])
        member_diag[lbl] = diag
    present_devices = sorted({d for (d, _s) in members})
    required_devices = sorted(req["required_devices"])
    optional_devices = sorted(req["optional_devices"])
    missing_devices = [d for d in required_devices
                       if d not in present_devices]
    unexpected_devices = [d for d in present_devices
                          if d not in required_devices
                          and d not in optional_devices]

    contract_errors = _requirement_contract_errors(req)

    missing_required_members = []
    ambiguous_required_members = []
    invalid_required_members = []
    segment_id_ambiguous_required_members = []
    unexpected_streams = {}
    per_member_coverage = {}
    required_member_labels = []

    for dev in required_devices:
        contract = DEVICE_STREAM_REQUIREMENTS.get(dev)
        if contract is None:
            continue
        req_streams = set(contract.get("required_streams", ()))
        opt_streams = set(contract.get("optional_streams", ()))
        present_streams = {s for (d, s) in members if d == dev}
        for s in sorted(req_streams):
            label = _member_label(dev, s)
            required_member_labels.append(label)
            ps = members.get((dev, s))
            if ps is None:
                missing_required_members.append(label)
                continue
            diag = member_diag[label]
            if diag["duplicate_or_conflicting"]:
                ambiguous_required_members.append(label)
                continue
            if not diag["segment_id_unambiguous"]:
                ambiguous_required_members.append(label)
                segment_id_ambiguous_required_members.append(label)
                continue
            if diag["unknown_device_or_stream"]:
                invalid_required_members.append(label)
                continue
            cov = diag["sample_coverage"]
            per_member_coverage[label] = cov
            if not cov["coverage_ok"]:
                invalid_required_members.append(label)
        for s in sorted(present_streams - req_streams - opt_streams):
            unexpected_streams.setdefault(dev, []).append(s)

    for dev in optional_devices:
        if dev in present_devices:
            contract = DEVICE_STREAM_REQUIREMENTS.get(dev, {})
            known = (set(contract.get("required_streams", ()))
                     | set(contract.get("optional_streams", ())))
            for s in sorted({s for (d, s) in members
                             if d == dev} - known):
                unexpected_streams.setdefault(dev, []).append(s)

    coverage_counts = [c["n_samples"] for c in
                       per_member_coverage.values()
                       if c["coverage_ok"]]
    coverage_mismatched = False
    if req.get("equal_sample_coverage_required") and \
            len(coverage_counts) > 1 and \
            len(set(coverage_counts)) > 1:
        coverage_mismatched = True

    min_required = int(req.get("min_valid_members", 0) or 0)
    eligible_members = sorted(
        lbl for lbl, d in member_diag.items() if d["eligible"])
    coverage_valid_members = sorted(
        lbl for lbl, d in member_diag.items()
        if d["eligible"] and d["sample_coverage"]["coverage_ok"])
    qualifying_members = sorted(
        lbl for lbl, d in member_diag.items()
        if d["qualifies_for_min_valid_members"])
    segment_id_ambiguous_members = sorted(
        lbl for lbl, d in member_diag.items()
        if not d["segment_id_unambiguous"])
    invalid_segment_id_members = sorted(
        lbl for lbl, d in member_diag.items()
        if d["segment_id_status"] == "invalid_segment_id")
    segment_id_blocked_qualifiers = sorted(
        lbl for lbl, d in member_diag.items()
        if d["eligible"]
        and d["sample_coverage"]["coverage_ok"]
        and not d["segment_id_unambiguous"])
    n_qualifying = len(qualifying_members)
    min_members_met = (n_qualifying >= min_required
                       if min_required else True)

    if req["multi_device_required"]:
        coverage_map = per_member_coverage
    else:
        coverage_map = {
            lbl: member_diag[lbl]["sample_coverage"]
            for lbl in eligible_members}

    all_segment_collisions = sorted({
        sid for d in member_diag.values()
        for sid in d["segment_id_collisions"]})
    all_segment_duplicates = sorted({
        sid for d in member_diag.values()
        for sid in d["segment_id_duplicates"]})

    identity = _group_identity_status(group["conflicts"],
                                      group["identity"])
    if req["multi_device_required"]:
        complete = (not missing_devices
                    and not missing_required_members
                    and not ambiguous_required_members
                    and not invalid_required_members
                    and not coverage_mismatched
                    and not contract_errors
                    and identity["identity_ok"])
    else:
        complete = (min_members_met
                    and not contract_errors
                    and identity["identity_ok"])

    member_coverage_summary = {}
    if not req["multi_device_required"]:
        member_coverage_summary = {
            lbl: {
                "role": d["role"],
                "eligible": d["eligible"],
                "segment_id_status": d["segment_id_status"],
                "segment_id_unambiguous":
                    d["segment_id_unambiguous"],
                "coverage_ok": d["sample_coverage"]["coverage_ok"],
                "qualifies_for_min_valid_members":
                    d["qualifies_for_min_valid_members"],
            } for lbl, d in sorted(member_diag.items())}

    return {
        "complete": complete,
        "identity": identity,
        "contract_errors": contract_errors,
        "required_devices": required_devices,
        "optional_devices": optional_devices,
        "present_devices": present_devices,
        "missing_devices": missing_devices,
        "unexpected_devices": unexpected_devices,
        "required_members": required_member_labels,
        "missing_required_members": missing_required_members,
        "ambiguous_required_members": ambiguous_required_members,
        "invalid_required_members": invalid_required_members,
        "segment_id_ambiguous_members": segment_id_ambiguous_members,
        "invalid_segment_id_members": invalid_segment_id_members,
        "segment_id_ambiguous_required_members":
            segment_id_ambiguous_required_members,
        "segment_id_blocked_qualifiers":
            segment_id_blocked_qualifiers,
        "segment_id_collisions": all_segment_collisions,
        "segment_id_duplicates": all_segment_duplicates,
        "unexpected_streams": unexpected_streams,
        "member_diagnostics": member_diag,
        "member_coverage_summary": member_coverage_summary,
        "sample_coverage": coverage_map,
        "coverage_mismatched": coverage_mismatched,
        "min_valid_members_required": min_required,
        "eligible_members": eligible_members,
        "coverage_valid_members": coverage_valid_members,
        "qualifying_members": qualifying_members,
        "n_qualifying_members": n_qualifying,
        "min_members_met": min_members_met,
        "n_samples_per_member": {lbl: c["n_samples"] for lbl, c in
                                 coverage_map.items()},
        "row_spans": {lbl: {"row_start": c["row_start"],
                            "row_end_exclusive":
                                c["row_end_exclusive"],
                            "row_bounds": c["row_bounds"],
                            "row_bounds_state":
                                c["row_bounds_state"]}
                      for lbl, c in coverage_map.items()},
        "note": ("v3.2.2: completeness requires every required "
                 "(device,stream) member present exactly once with "
                 "strictly valid sample coverage, known group "
                 "identity and an unambiguous valid string "
                 "segment_id; single-device profiles report coverage "
                 "for every role-eligible member and require "
                 "min_valid_members qualifying members. eligible "
                 "means role eligibility only; qualifying_members is "
                 "the sole min_valid_members qualification signal "
                 "and non-qualifying members are not authorized "
                 "training members merely because the parent bundle "
                 "is selected"),
    }


def _group_verdict_base_v3_2_2(group: Dict[str, Any], uc: str,
                               req: Dict[str, Any],
                               comp: Dict[str, Any],
                               assoc: str,
                               bundle_gates: bool = True
                               ) -> tuple:
    """v3.2.2 shared verdict logic: v3.2 gating plus explicit
    invalid-segment-ID reasons when they contribute to a blocked
    verdict."""
    reasons = []
    assoc_applies = bool(req.get("association_applies", True))
    if bundle_gates and assoc_applies:
        if assoc == "NOT_ASSESSED":
            return "BLOCKED_NOT_ESTABLISHED", \
                ["association_not_assessed"]
        if req["requires_synchronization"] and assoc != "PASS":
            return "BLOCKED_NOT_ESTABLISHED", \
                ["synchronization_required_but_association_warning"]
    ident = comp["identity"]
    if not ident["identity_ok"]:
        if ident["missing_identity_dims"]:
            reasons.append("missing_identity_dims:"
                           + ",".join(ident["missing_identity_dims"]))
        if ident["conflicting_identity_dims"]:
            reasons.append("conflicting_identity_dims:"
                           + ",".join(ident["conflicting_identity_dims"]))
        return "BLOCKED_NOT_ESTABLISHED", reasons
    if comp["contract_errors"]:
        return "BLOCKED_NOT_ESTABLISHED", [
            "invalid_requirement_contract:"
            + ",".join(comp["contract_errors"])]
    if req["multi_device_required"]:
        if bundle_gates and not comp["complete"]:
            if comp["missing_devices"]:
                reasons.append("missing_devices:"
                               + ",".join(comp["missing_devices"]))
            if comp["missing_required_members"]:
                reasons.append("missing_required_members:"
                               + ",".join(
                                   comp["missing_required_members"]))
            if comp["ambiguous_required_members"]:
                reasons.append("ambiguous_required_members:"
                               + ",".join(
                                   comp["ambiguous_required_members"]))
            if comp["invalid_required_members"]:
                reasons.append("invalid_required_members:"
                               + ",".join(
                                   comp["invalid_required_members"]))
            if comp["coverage_mismatched"]:
                reasons.append("sample_coverage_mismatch")
            if comp["segment_id_ambiguous_required_members"]:
                reasons.append(
                    "segment_id_ambiguous_required_members:"
                    + ",".join(
                        comp["segment_id_ambiguous_required_members"]))
                for sid in comp["segment_id_collisions"]:
                    reasons.append(f"segment_id_collision:{sid}")
                for sid in comp["segment_id_duplicates"]:
                    reasons.append(f"segment_id_duplicate:{sid}")
            if comp.get("invalid_segment_id_members"):
                reasons.append("invalid_segment_id_members:"
                               + ",".join(
                                   comp["invalid_segment_id_members"]))
            return "BLOCKED_NOT_ESTABLISHED", reasons
        if not bundle_gates and comp["ambiguous_required_members"]:
            return "BLOCKED_NOT_ESTABLISHED", [
                "ambiguous_required_members:"
                + ",".join(comp["ambiguous_required_members"])]
    elif not comp["min_members_met"]:
        reasons.append(
            f"min_valid_members_unmet:"
            f"{comp['n_qualifying_members']}<"
            f"{comp['min_valid_members_required']}")
        if comp["segment_id_blocked_qualifiers"]:
            reasons.append(
                "segment_id_ambiguous_qualifiers:"
                + ",".join(comp["segment_id_blocked_qualifiers"]))
            for sid in comp["segment_id_collisions"]:
                reasons.append(f"segment_id_collision:{sid}")
            for sid in comp["segment_id_duplicates"]:
                reasons.append(f"segment_id_duplicate:{sid}")
        if comp.get("invalid_segment_id_members"):
            reasons.append("invalid_segment_id_members:"
                           + ",".join(
                               comp["invalid_segment_id_members"]))
        return "BLOCKED_NOT_ESTABLISHED", reasons

    mv = _member_verdicts(group, uc)
    gating = _gating_labels(comp, req)
    gating_vs = [mv[lbl] for lbl in gating if lbl in mv]
    if not gating_vs:
        return "BLOCKED_NOT_ESTABLISHED", ["no_gating_member_evidence"]
    agg = _worst_verdict(gating_vs)
    if bundle_gates and assoc_applies and agg == "ADMISSIBLE" \
            and assoc != "PASS":
        agg = "CONDITIONAL"
    return agg, reasons


def _member_detail_v3_2_2(twid: str, g: Dict[str, Any],
                          comp: Dict[str, Any], uc: str,
                          vs: Dict[str, str],
                          extra: Dict[str, Any]) -> Dict[str, Any]:
    detail = _member_detail_v3_1(twid, g, comp, uc, vs, extra)
    detail.update({
        "segment_id_status": g.get("segment_id_status", "unique"),
        "segment_id_collisions": g.get("segment_id_collisions", []),
        "segment_id_duplicates": g.get("segment_id_duplicates", []),
        "invalid_segment_id_count": g.get(
            "invalid_segment_id_count", 0),
        "invalid_segment_id_types": g.get(
            "invalid_segment_id_types", []),
        "member_record_keys": {
            lbl: diag.get("record_keys", [])
            for lbl, diag in sorted(
                comp["member_diagnostics"].items())},
    })
    return detail


def temporal_window_views_v3_2_2(passports: List[Dict[str, Any]]
                                ) -> Dict[str, Any]:
    """Granularity B v3.2.2: temporal windows with strict segment-ID
    validation and full-digest isolated identities."""
    groups = _temporal_groups_v3_2_2(passports)
    assoc = ASSOCIATION_EVIDENCE["status"]
    ordered = sorted(groups.values(), key=lambda g: g["label"])
    out: Dict[str, Any] = {}
    for uc in spec.USE_CASES:
        req = USE_CASE_DEVICE_REQUIREMENTS_V3_2[uc]
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        member_detail = {}
        for g in ordered:
            twid = f"tw:{g['label']}"
            comp = _bundle_completeness_v3_2_2(g, req)
            vs = _member_verdicts(g, uc)
            agg, reasons = _group_verdict_base_v3_2_2(
                g, uc, req, comp, assoc, bundle_gates=False)
            buckets[_bucket_for(agg)].append(twid)
            member_detail[twid] = _member_detail_v3_2_2(
                twid, g, comp, uc, vs,
                {"verdict_gate_reasons": reasons,
                 "n_members": len(g["members"]),
                 "n_passports": sum(len(ps) for ps in
                                    g["members"].values())})
        n = len(ordered)
        out[uc] = {
            "granularity": "temporal_window",
            "policy_version": POLICY_VERSION_V3_2_2,
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "identity_isolation": ("passports with missing required "
                                   "identity dims or conflicting "
                                   "aliases are isolated per-"
                                   "passport-content full SHA-256 "
                                   "fingerprint; segment_id "
                                   "collisions, duplicates and "
                                   "invalid IDs are explicit and "
                                   "non-qualifying"),
            "aggregation": ("worst_of_gating_member_verdicts; "
                            "identity/ambiguity/segment-ID gates; "
                            "optional/unexpected members never gate"),
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "n_temporal_windows": n,
            "member_verdicts": member_detail,
        }
    return {"policy_version": POLICY_VERSION_V3_2_2,
            "granularity": "temporal_window",
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "identity_isolation": ("per-passport iso:<segment_id-or-"
                                   "invalid/absent-label:sha256:"
                                   "full-digest>; segment_id "
                                   "collisions/duplicates/invalid "
                                   "explicit"),
            "n_temporal_windows": len(ordered),
            "views": out}


def bundle_views_v3_2_2(passports: List[Dict[str, Any]]
                        ) -> Dict[str, Any]:
    """Granularity C v3.2.2: v3.2 bundles with strict input integrity."""
    groups = _temporal_groups_v3_2_2(passports)
    assoc = ASSOCIATION_EVIDENCE["status"]
    ordered = sorted(groups.values(), key=lambda g: g["label"])
    selection_contract = {
        "group_level_selection": (
            "the bundle verdict describes admissibility of the "
            "use-case selection unit only; it does not by itself "
            "authorize every member passport for training"),
        "qualifying_members": (
            "for single-device minimum-member profiles, members "
            "satisfying min_valid_members are listed in "
            "completeness.qualifying_members"),
        "member_authorization": (
            "a downstream consumer must not treat non-qualifying "
            "members as authorized training members merely because "
            "the parent bundle is selected"),
        "coverage_basis_semantics": (
            "sample_coverage[*].coverage_basis distinguishes "
            "sample_count_only from sample_count_and_row_span; "
            "coverage_ok=True does not imply validated row bounds"),
    }
    out: Dict[str, Any] = {}
    for uc in spec.USE_CASES:
        req = USE_CASE_DEVICE_REQUIREMENTS_V3_2[uc]
        assoc_applies = bool(req.get("association_applies", True))
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        restrictions: Dict[str, List[str]] = {}
        member_detail = {}
        for g in ordered:
            bid = f"bundle:{g['label']}"
            comp = _bundle_completeness_v3_2_2(g, req)
            vs = _member_verdicts(g, uc)
            agg, gate_reasons = _group_verdict_base_v3_2_2(
                g, uc, req, comp, assoc)
            b = _bucket_for(agg)
            buckets[b].append(bid)
            member_detail[bid] = _member_detail_v3_2_2(
                bid, g, comp, uc, vs,
                {"multi_device_required":
                     req["multi_device_required"],
                 "requires_synchronization":
                     req["requires_synchronization"],
                 "min_valid_members_required":
                     comp["min_valid_members_required"],
                 "association_applies": assoc_applies,
                 "completeness": comp,
                 "verdict_gate_reasons": gate_reasons})
            if agg == "CONDITIONAL":
                restrictions[bid] = _association_restriction_v3_2(
                    assoc_applies, assoc)
                for lbl, v in vs.items():
                    if v == "CONDITIONAL":
                        restrictions[bid] += [
                            f"{lbl}: {r}" for r in
                            _member_conditional_restrictions(
                                g, lbl, uc)]
            if gate_reasons:
                restrictions.setdefault(bid, []).extend(
                    f"verdict_gate: {r}" for r in gate_reasons)
        n = len(ordered)
        out[uc] = {
            "granularity": "multi_device_bundle",
            "policy_version": POLICY_VERSION_V3_2_2,
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "use_case_device_requirements":
                USE_CASE_DEVICE_REQUIREMENTS_V3_2,
            "device_stream_requirements":
                DEVICE_STREAM_REQUIREMENTS,
            "derived_required_devices": REQUIRED_BUNDLE_DEVICES,
            "derived_required_streams": list(
                REQUIRED_BUNDLE_STREAMS),
            "association_evidence": ASSOCIATION_EVIDENCE,
            "selection_contract": selection_contract,
            "aggregation": ("worst_of_gating_member_verdicts "
                            "(required slots for multi-device UCs; "
                            "eligible members for single-device UCs); "
                            "optional/unexpected members never gate; "
                            "association restriction applies only "
                            "when association_applies and evidence "
                            "is not PASS; incomplete mandatory "
                            "bundles, unmet min_valid_members, "
                            "strict-invalid row bounds and "
                            "segment-ID ambiguity/invalidity are "
                            "BLOCKED_NOT_ESTABLISHED"),
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "conditional_restrictions": restrictions,
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "n_bundles": n,
            "bundle_members": member_detail,
        }
    return {"policy_version": POLICY_VERSION_V3_2_2,
            "granularity": "multi_device_bundle",
            "membership_granularity": "device_id+stream_id",
            "grouping_key": ["dataset_id", "dataset_version",
                             "session_id", "participant_id",
                             "embodiment_id", "window_index"],
            "use_case_device_requirements":
                USE_CASE_DEVICE_REQUIREMENTS_V3_2,
            "device_stream_requirements":
                DEVICE_STREAM_REQUIREMENTS,
            "association_evidence": ASSOCIATION_EVIDENCE,
            "selection_contract": selection_contract,
            "n_bundles": len(ordered),
            "views": out}


def _device_window_views_v3_2_2(
        passports: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Granularity A v3.2.2: disjoint record-key namespaces, strict
    canonical fingerprints and record-based coverage."""
    metas = _passport_segment_meta_v3_2_2(passports)
    status_counts = Counter(m["segment_id_status"] for m in metas)
    record_references = sorted([{
        "record_key": m["record_key"],
        "segment_id": m["segment_id"],
        "segment_id_kind": m["segment_id_kind"],
        "segment_id_type": m["segment_id_type"],
        "segment_id_input": m["segment_id_input"],
        "segment_id_status": m["segment_id_status"],
        "content_hash": m["content_hash"],
    } for m in metas], key=lambda r: r["record_key"])
    affected_records = [r for r in record_references
                        if r["segment_id_status"] != "unique"]
    views = {}
    for uc in spec.USE_CASES:
        buckets: Dict[str, List[str]] = {
            "selected": [], "conditional": [],
            "blocked_retained": [], "excluded": []}
        bucket_passports: Dict[str, List[Dict[str, Any]]] = {
            k: [] for k in buckets}
        restrictions: Dict[str, List[str]] = {}
        reasons = Counter()
        for meta in sorted(metas, key=lambda m: m["record_key"]):
            p = meta["passport"]
            record_key = meta["record_key"]
            v = p["use_case_verdicts"][uc]["verdict"]
            b = _bucket_for(v)
            buckets[b].append(record_key)
            bucket_passports[b].append(p)
            if v == "CONDITIONAL":
                restrictions[record_key] = _restrictions_for(p, uc)
            reasons.update(p["use_case_verdicts"][uc]["reason_codes"])
        n = len(metas)
        views[uc] = {
            "granularity": "device_window",
            "policy_version": POLICY_VERSION_V3_2_2,
            "record_key_semantics": ("sid:v1:<base64url(segment_id)> for "
                                     "unique valid string records; "
                                     "record:v1:<full-sha256>:<ordinal> "
                                     "for duplicate/conflicting/absent/"
                                     "invalid records; namespaces are "
                                     "disjoint and every record_key is "
                                     "globally unique"),
            "buckets": {k: {"count": len(v), "ids": v}
                        for k, v in buckets.items()},
            "conditional_restrictions": restrictions,
            "retention_fractions": {
                k: (len(v) / n if n else 0.0)
                for k, v in buckets.items()},
            "coverage": {k: _coverage_records_v3_2(v)
                         for k, v in bucket_passports.items()},
            "reason_code_distribution": dict(reasons.most_common()),
            "notes": ("blocked_retained segments remain available for "
                      "reassessment against other use cases; excluded "
                      "segments carry INADMISSIBLE verdicts only; "
                      "record_keys are namespace-separated and "
                      "globally unique; record_references preserves the "
                      "original segment_id separately"),
        }
    return {"policy_version": POLICY_VERSION_V3_2_2,
            "granularity": "device_window",
            "record_key_semantics": ("sid:v1:<base64url(segment_id)> for "
                                     "unique valid string records; "
                                     "record:v1:<full-sha256>:<ordinal> "
                                     "for duplicate/conflicting/absent/"
                                     "invalid records; namespaces are "
                                     "disjoint and every record_key is "
                                     "globally unique"),
            "segment_id_status_counts": {
                k: status_counts[k] for k in sorted(status_counts)},
            "record_references": record_references,
            "affected_segment_id_records": affected_records,
            "views": views}


def build_corpus_views_v3_2_2(passports: List[Dict[str, Any]]
                              ) -> Dict[str, Any]:
    return {
        "policy_version": POLICY_VERSION_V3_2_2,
        "supersedes": POLICY_VERSION_V3_2_1,
        "correction": ("selection topology v3.2.2: disjoint "
                       "sid:v1/record:v1 record-key namespaces with a "
                       "fail-closed uniqueness assertion, strict "
                       "JSON-native canonical fingerprints without "
                       "default=str, explicit coverage_basis row-bound "
                       "semantics, and preserved v3.2.1 strict "
                       "validation"),
        "record_key_namespace": {
            "unique_valid_segment_id":
                "sid:v1:<base64url-encoded UTF-8 segment_id>",
            "duplicate_conflicting_absent_invalid":
                "record:v1:<full-sha256>:<ordinal>",
            "guarantee": ("namespaces are disjoint; a user-supplied "
                          "segment_id cannot occupy the generated "
                          "record:v1 namespace; every record_key is "
                          "globally unique or construction fails closed"),
            "segment_id_preserved": ("original segment_id remains in "
                                     "meta.segment_id / "
                                     "device_window.record_references"),
        },
        "fingerprint_contract": {
            "canonical_json": ("json.dumps(passport, sort_keys=True, "
                               "separators=(',', ':'), allow_nan=False)"),
            "accepted_types": ["null", "Boolean", "string", "integer",
                               "finite float", "list", "dict(str keys)"],
            "rejected_types": ["set", "tuple", "arbitrary objects",
                               "non-string dict keys", "NaN", "infinity"],
            "default_str": "not used; unsupported values raise "
                           "SelectionValidationError",
        },
        "coverage_basis_semantics": {
            "sample_count_only": ("valid positive n_samples; row bounds "
                                  "unavailable (absent or explicit "
                                  "null); coverage_ok=True does NOT "
                                  "imply a validated row span"),
            "sample_count_and_row_span": ("valid sample count and valid "
                                          "row span"),
            "invalid": "malformed or inconsistent sample/row evidence",
            "row_bounds_valid_null_distinct": ("row_bounds_valid=None is "
                                               "distinct from True"),
        },
        "input": {"n_passports": len(passports),
                  "passport_schema": "3g.2.0"},
        "device_window": _device_window_views_v3_2_2(passports),
        "temporal_window": temporal_window_views_v3_2_2(passports),
        "multi_device_bundle": bundle_views_v3_2_2(passports),
    }


