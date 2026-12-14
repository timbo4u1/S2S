"""Milestone 3G.3 — Observed Sequence Graph (G_obs).

G_obs records chronological ordering evidence ONLY. An edge means "v
was acquired after u under the documented timeline" — never physical
action composability. Built exclusively from 3G.2 passport v2
artifacts; passports are referenced by segment_id, never modified.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Tuple

from experiments.cross_embodiment.milestone_3g import spec as g2spec
from experiments.cross_embodiment.milestone_3g.milestone_3g3 import \
    spec3g3


def _is_skipped(p: Dict[str, Any]) -> bool:
    det = p["dimensions"]["physical_validity"].get("details", {})
    return det.get("reason") == "INVALID_INPUT_PRESENT"


def _activity(p: Dict[str, Any]) -> Dict[str, Any]:
    sem = p["dimensions"]["semantic_observability"]["details"]
    return {"activity_id": sem.get("activity_id"),
            "activity_name_mapped": sem.get("activity_name_mapped"),
            "activity_purity": sem.get("activity_purity"),
            "provenance": "protocol_label_warning_grade"}


def segment_node(p: Dict[str, Any]) -> Dict[str, Any]:
    """G_obs node for one device-window passport."""
    seg = p["segment"]
    return {
        "node_id": f"sn:{p['segment_id']}",
        "node_kind": "evidence_segment",
        "passport_ref": p["segment_id"],
        "passport_version": p.get("passport_version"),
        "scope": {
            "dataset": p["scope"].get("dataset", "unknown"),
            "participant": p["scope"].get("participant", "unknown"),
            "session": p["scope"].get("session", "unknown"),
            "device": p["scope"].get("device", "unknown"),
            "stream": p["scope"].get("stream", "unknown"),
        },
        "temporal": {
            "window_index": seg["window_index"],
            "row_start": seg["row_start"],
            "row_end_exclusive": seg["row_end_exclusive"],
            "n_samples": seg["n_samples"],
            "t_start_s": seg["t_start_s"],
            "t_end_s": seg["t_end_s"],
            "duration_s": round(seg["t_end_s"] - seg["t_start_s"], 6),
        },
        "ordering_evidence": {
            "timestamp_source": "shared_col0_merged_100hz",
            "association_status": "WARNING",
            "temporal_integrity_status":
                p["dimensions"]["temporal_integrity"]["status"],
        },
        "activity_label": _activity(p),
        "physical_validity_status":
            p["dimensions"]["physical_validity"]["status"],
        "engine_tier_reference":
            p["dimensions"]["physical_validity"]["details"].get(
                "engine_tier_reference"),
        "continuity": p.get("continuity", {}),
        "source": {
            "artifact": p["source"]["artifact"],
            "artifact_sha256": p["source"]["sha256"],
        },
        "limitations": [
            "chronology only; no action-composability claim",
            "merged ~100 Hz timeline; per-device true rates differ "
            "<0.4%",
        ],
    }


def gap_node(run: List[Dict[str, Any]],
             position: int) -> Dict[str, Any]:
    """G_obs GAP_NODE aggregating one run of consecutive invalid
    windows. A gap node is evidence of MISSING observation — never of
    motion or action."""
    first, last = run[0], run[-1]
    return {
        "node_id": (f"gap:{first['scope'].get('participant', 'unknown')}:"
                    f"{first['scope'].get('device', 'unknown')}:"
                    f"w{first['segment']['window_index']:05d}-"
                    f"w{last['segment']['window_index']:05d}"),
        "node_kind": "gap_node",
        "scope": {
            "dataset": first["scope"].get("dataset", "unknown"),
            "participant": first["scope"].get("participant", "unknown"),
            "session": first["scope"].get("session", "unknown"),
            "device": first["scope"].get("device", "unknown"),
            "stream": first["scope"].get("stream", "unknown"),
        },
        "stream_position": position,
        "gap": {
            "n_windows": len(run),
            "first_window_index":
                first["segment"]["window_index"],
            "last_window_index":
                last["segment"]["window_index"],
            "t_start_s": first["segment"]["t_start_s"],
            "t_end_s": last["segment"]["t_end_s"],
            "elapsed_s": round(last["segment"]["t_end_s"]
                               - first["segment"]["t_start_s"], 6),
            "reason": "INVALID_INPUT_PRESENT (NaN in accel/gyro; "
                      "engine not run)",
            "member_passport_refs": [p["segment_id"] for p in run],
        },
        "evidence_meaning": ("missing observation interval; NOT "
                             "evidence of motion, action, or "
                             "continuity"),
    }


def _gap_class(n_windows: int, elapsed_s: float) -> str:
    if n_windows <= spec3g3.GAP_CLASS_SHORT_MAX_WINDOWS:
        return "SHORT"
    if n_windows <= spec3g3.GAP_CLASS_MEDIUM_MAX_WINDOWS \
            and elapsed_s <= spec3g3.GAP_CLASS_LONG_MIN_SECONDS:
        return "MEDIUM"
    return "LONG"


def observed_edge(src: Dict[str, Any], dst: Dict[str, Any],
                  skipped_between: int,
                  elapsed_gap_s: float) -> Dict[str, Any]:
    """One G_obs edge: chronological ordering only."""
    if skipped_between == 0:
        cls = spec3g3.ADJACENT_CONTIGUOUS
        gap_class = None
    else:
        cls = spec3g3.ADJACENT_ACROSS_GAP
        gap_class = _gap_class(skipped_between, elapsed_gap_s)
    return {
        "edge_id": (f"oe:{src['segment_id']}->{dst['segment_id']}"),
        "edge_kind": "observed_sequence",
        "src": src["segment_id"],
        "dst": dst["segment_id"],
        "scope": {
            "participant": src["scope"]["participant"],
            "session": src["scope"]["session"],
            "device": src["scope"]["device"],
        },
        "semantics": ("recorded chronological ordering only; NOT "
                      "evidence of physical action composability"),
        "temporal": {
            "adjacency_class": cls,
            "gap_class": gap_class,
            "windows_skipped_between": int(skipped_between),
            "elapsed_timestamp_gap_s": round(elapsed_gap_s, 6),
            "bridges_gap": bool(skipped_between > 0),
            "temporal_continuity": ("CONTIGUOUS" if skipped_between == 0
                                    else "LIMITED"),
            "timestamp_association": "WARNING",
        },
        "evidence_refs": [
            "passport:continuity",
            "passport:segment.t_start_s/t_end_s",
            "audit:merged_100hz_caveat",
        ],
        "reason_codes": [
            f"OBS:{cls}"
            + (f":GAP_{gap_class}" if gap_class else ""),
        ],
        "limitations": ([
            f"ordering across {skipped_between} invalid window(s) / "
            f"{elapsed_gap_s:.2f} s; not continuously observed motion",
        ] if skipped_between else
            ["merged ~100 Hz timeline; per-device true rates differ "
             "<0.4%"]),
    }


def build_g_obs(passports: Iterable[Dict[str, Any]]
                ) -> Dict[str, Any]:
    """Build the Observed Sequence Graph from v2 passports.

    Streams are grouped by (participant, device); every passport is a
    segment node; maximal runs of invalid windows become GAP_NODEs.
    Edges connect consecutive ASSESSED windows only, classified per
    spec3g3. No edge crosses participant/session/device boundaries.
    """
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = \
        defaultdict(list)
    for p in passports:
        groups[(p["scope"]["participant"],
                p["scope"]["device"])].append(p)

    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    n_gap_nodes = 0

    for (subj, dev), plist in sorted(groups.items()):
        plist.sort(key=lambda p: p["segment"]["window_index"])
        pos = 0
        prev_assessed = None   # last assessed passport in this stream
        skip_run: List[Dict[str, Any]] = []

        for p in plist:
            if _is_skipped(p):
                skip_run.append(p)
                continue
            # flush pending gap run as a GAP_NODE before this segment
            if skip_run:
                nodes.append(gap_node(skip_run, pos))
                pos += 1
                n_gap_nodes += 1
                skip_run = []
            node = segment_node(p)
            node["stream_position"] = pos
            pos += 1
            nodes.append(node)
            if prev_assessed is not None:
                skipped = (p["segment"]["window_index"]
                           - prev_assessed["segment"]["window_index"] - 1)
                gap_s = (p["segment"]["t_start_s"]
                         - prev_assessed["segment"]["t_end_s"])
                edges.append(observed_edge(prev_assessed, p,
                                           skipped, gap_s))
            prev_assessed = p
        if skip_run:
            nodes.append(gap_node(skip_run, pos))
            n_gap_nodes += 1

    return {
        "graph_spec_version": spec3g3.GRAPH_SPEC_VERSION,
        "edge_artifact_version": spec3g3.EDGE_ARTIFACT_VERSION,
        "graph_kind": "observed_sequence",
        "semantics": ("chronological ordering evidence only; edges do "
                      "not assert physical action composability"),
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "n_gap_nodes": n_gap_nodes,
        "n_streams": len(groups),
        "nodes": nodes,
        "edges": edges,
    }


# --- Phase-2 hardened edge classification -------------------------
# An edge may be ADJACENT_CONTIGUOUS only when ALL of the following
# hold: no invalid windows skipped, original source rows are
# consecutive across the boundary, the boundary timestamp interval is
# within the documented jitter band, and neither endpoint window
# carries internal temporal anomalies. Anything less is
# ADJACENT_ACROSS_GAP with explicit reason codes — chronology is
# preserved either way, but "contiguous" is never inferred from
# window-count adjacency alone.

HARDENED_SPEC_VERSION = "3g.3.1-phase2"


def _src_rows(p: Dict[str, Any]):
    seg = p.get("segment", {})
    if seg.get("source_row_index_basis") == "source_row_index":
        return (seg.get("source_row_start"),
                seg.get("source_row_end_inclusive"))
    return (None, None)


def _temporal_anomaly_count(p: Dict[str, Any]) -> int:
    det = p.get("dimensions", {}).get(
        "temporal_integrity", {}).get("details", {})
    return int(sum(det.get(k, 0) for k in (
        "n_duplicate", "n_reversal", "n_sub_nominal", "n_off_nominal",
        "n_long_gap")))


def _boundary_dt(src: Dict[str, Any], dst: Dict[str, Any]):
    try:
        return float(dst["segment"]["t_start_s"]
                     - src["segment"]["t_end_s"])
    except (KeyError, TypeError):
        return None


def _timing_ok(boundary_dt) -> Optional[bool]:
    if boundary_dt is None:
        return None
    from experiments.cross_embodiment.milestone_3g import temporal_audit
    return bool(temporal_audit.DT_MIN_S <= boundary_dt
                <= temporal_audit.DT_MAX_S)


def observed_edge_hardened(src: Dict[str, Any], dst: Dict[str, Any],
                           skipped_between: int,
                           elapsed_gap_s: float) -> Dict[str, Any]:
    """G_obs edge with source-row + timestamp evidence."""
    e = observed_edge(src, dst, skipped_between, elapsed_gap_s)
    e["edge_semantics_version"] = HARDENED_SPEC_VERSION

    s0, s1 = _src_rows(src)
    d0, _d1 = _src_rows(dst)
    src_row_gap = None
    if None not in (s1, d0):
        src_row_gap = int(d0) - int(s1) - 1  # dropped rows between
    rows_consecutive = (src_row_gap == 0) if src_row_gap is not None \
        else None
    bdt = _boundary_dt(src, dst)
    timing_ok = _timing_ok(bdt)
    anomalies = (_temporal_anomaly_count(src)
                 + _temporal_anomaly_count(dst))

    contiguous = (skipped_between == 0
                  and rows_consecutive is True
                  and timing_ok is True
                  and anomalies == 0)
    if contiguous:
        cls = spec3g3.ADJACENT_CONTIGUOUS
        gap_class = None
        continuity = "CONTIGUOUS"
    else:
        cls = spec3g3.ADJACENT_ACROSS_GAP
        gap_class = _gap_class(skipped_between, elapsed_gap_s)
        continuity = "LIMITED"
    e["temporal"].update({
        "adjacency_class": cls,
        "gap_class": gap_class,
        "temporal_continuity": continuity,
        "boundary_interval_s": (round(bdt, 6)
                                if bdt is not None else None),
        "boundary_interval_within_jitter": timing_ok,
        "source_row_gap_between_windows": src_row_gap,
        "source_rows_consecutive": rows_consecutive,
        "endpoint_temporal_anomalies": int(anomalies),
    })
    reasons = [f"OBS:{cls}"]
    if gap_class:
        reasons[0] += f":GAP_{gap_class}"
    if skipped_between == 0 and not contiguous:
        if rows_consecutive is False:
            reasons.append("SOURCE_ROW_DISCONTINUITY")
        if timing_ok is False:
            reasons.append("BOUNDARY_TIMING_ANOMALY")
        if anomalies:
            reasons.append(f"ENDPOINT_TEMPORAL_ANOMALIES:{anomalies}")
        if rows_consecutive is None or timing_ok is None:
            reasons.append("TEMPORAL_EVIDENCE_INCOMPLETE")
    e["reason_codes"] = reasons
    e["limitations"] = list(e.get("limitations", []))
    if not contiguous:
        e["limitations"].append(
            "not continuously observed: adjacency does not rest on "
            "contiguous source rows and in-band timestamps")
    return e


def build_g_obs_hardened(passports: Iterable[Dict[str, Any]]
                         ) -> Dict[str, Any]:
    """G_obs built with Phase-2 temporal evidence.

    Same topology as build_g_obs (grouping, gap nodes, edge set) but
    edge classification uses source-row provenance, boundary
    timestamps and endpoint interval audits. Passports lacking the
    new fields yield TEMPORAL_EVIDENCE_INCOMPLETE edges — never
    silently contiguous.
    """
    g = build_g_obs(passports)  # topology + nodes + gap nodes
    # rebuild edges with hardened classification: replicate grouping
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = \
        defaultdict(list)
    for p in passports:
        groups[(p["scope"]["participant"],
                p["scope"]["device"])].append(p)
    edges: List[Dict[str, Any]] = []
    for (_subj, _dev), plist in sorted(groups.items()):
        plist.sort(key=lambda p: p["segment"]["window_index"])
        prev = None
        for p in plist:
            if _is_skipped(p):
                continue
            if prev is not None:
                skipped = (p["segment"]["window_index"]
                           - prev["segment"]["window_index"] - 1)
                gap_s = (p["segment"]["t_start_s"]
                         - prev["segment"]["t_end_s"])
                edges.append(observed_edge_hardened(prev, p,
                                                    skipped, gap_s))
            prev = p
    g["edges"] = edges
    g["graph_spec_version"] = HARDENED_SPEC_VERSION
    g["n_edges"] = len(edges)
    g["semantics"] += ("; Phase-2: ADJACENT_CONTIGUOUS requires "
                       "consecutive source rows, in-band boundary "
                       "timestamps and anomaly-free endpoints")
    return g


# --- Phase 4: scope-hardened G_obs (v2) --------------------------------
# Same edge semantics as v3 (chronology only); the difference is
# identity: streams are grouped by (dataset, session, participant,
# device) so no edge can ever join across dataset/session/participant/
# device boundaries, and every edge carries the full scope tuple.

G_OBS_SPEC_VERSION_V2 = "3g.3.2"
EDGE_ARTIFACT_VERSION_V2 = "temporal_edges_v2"
UNKNOWN_SCOPE_DIM = "unknown"

# Full scope-identity dimensions (Phase-4 requirement C). Any
# dimension genuinely absent from the passport is represented
# explicitly as "unknown" — never invented, never silently combined.
SCOPE_IDENTITY_DIMS = ("dataset_id", "dataset_version", "session_id",
                       "participant_id", "embodiment_id",
                       "device_id", "stream_id")


def scope_identity(p: Dict[str, Any]) -> Dict[str, str]:
    """Extract the 7-dimension scope identity from a passport or
    graph node. Missing dimensions become explicit "unknown"."""
    scope = p.get("scope", {})
    emb = p.get("embodiment", {}) or {}
    node_scope = scope if "dataset" in scope else {}
    return {
        "dataset_id": scope.get("dataset")
        or node_scope.get("dataset") or UNKNOWN_SCOPE_DIM,
        "dataset_version": (scope.get("dataset_version")
                            or p.get("dataset_version")
                            or UNKNOWN_SCOPE_DIM),
        "session_id": scope.get("session") or UNKNOWN_SCOPE_DIM,
        "participant_id": scope.get("participant")
        or scope.get("participant_id") or UNKNOWN_SCOPE_DIM,
        "embodiment_id": (emb.get("type") or scope.get("embodiment")
                          or UNKNOWN_SCOPE_DIM),
        "device_id": scope.get("device") or UNKNOWN_SCOPE_DIM,
        "stream_id": scope.get("stream") or UNKNOWN_SCOPE_DIM,
    }


def _group_key(p: Dict[str, Any]) -> Tuple[str, ...]:
    ident = scope_identity(p)
    return tuple(ident[d] for d in SCOPE_IDENTITY_DIMS)


def scope_identity_conflicts(p: Dict[str, Any]) -> List[str]:
    """Detect CONTRADICTORY identity aliases on a passport (audit
    correction 2). Where two alias forms of the same dimension are
    both present and differ, the passport's identity is ambiguous —
    it must not silently join a stream. Returns the conflicting
    dimension names (empty list = no conflict)."""
    scope = p.get("scope", {}) or {}
    emb = p.get("embodiment", {}) or {}
    pairs = (
        ("dataset_id", scope.get("dataset"), scope.get("dataset_id")),
        ("dataset_version", scope.get("dataset_version"),
         p.get("dataset_version")),
        ("session_id", scope.get("session"), scope.get("session_id")),
        ("participant_id", scope.get("participant"),
         scope.get("participant_id")),
        ("embodiment_id", emb.get("type"), scope.get("embodiment")),
        ("device_id", scope.get("device"), scope.get("device_id")),
        ("stream_id", scope.get("stream"), scope.get("stream_id")),
    )
    return [name for name, a, b in pairs
            if a is not None and b is not None and a != b]


def observed_edge_v2(src: Dict[str, Any], dst: Dict[str, Any],
                     skipped_between: int,
                     elapsed_gap_s: float) -> Dict[str, Any]:
    """v2 edge: UNIFIED classification — the same hardened temporal
    rules as ``observed_edge_hardened`` (source-row continuity,
    boundary-timestamp band, anomaly-free endpoints) plus the full
    7-dimension scope identity. Correction 2: v2 no longer uses the
    weaker window-count-only ``observed_edge`` classification."""
    e = observed_edge_hardened(src, dst, skipped_between,
                               elapsed_gap_s)
    si = scope_identity(src)
    # scope compatibility is structural: grouping guarantees equality,
    # but assert every identity dimension so a future caller cannot
    # bypass the invariant
    di = scope_identity(dst)
    for k in SCOPE_IDENTITY_DIMS:
        assert si[k] == di[k], \
            f"scope mismatch on {k}: {si[k]!r} != {di[k]!r}"
    e["scope"] = dict(si)
    e["edge_semantics_version"] = G_OBS_SPEC_VERSION_V2
    return e


def build_g_obs_v2(passports: Iterable[Dict[str, Any]]
                   ) -> Dict[str, Any]:
    """Authoritative G_obs (audit correction 2).

    Identity: streams grouped by the full 7-dimension scope key;
    edges require every stream-identity dimension known (dataset_version
    exempt) and no contradictory identity aliases. Chronology:
    edge classification delegates to ``observed_edge_hardened`` — the
    same source-row/boundary-timestamp/anomaly rules as the Phase-2
    hardened path. Passports lacking source-row or per-window anomaly
    provenance yield non-contiguous edges (fail closed), never
    silently contiguous."""
    groups: Dict[Tuple[str, ...], List[Dict[str, Any]]] = \
        defaultdict(list)
    conflicted_ids = set()
    for p in passports:
        groups[_group_key(p)].append(p)
        if scope_identity_conflicts(p):
            conflicted_ids.add(p.get("segment_id"))

    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    n_gap_nodes = 0
    n_edges_suppressed = 0
    n_edges_suppressed_conflict = 0
    # An edge asserts that two windows are consecutive observations of
    # the SAME stream. That claim requires every stream-identity
    # dimension to be actually known — two records that merely share
    # "unknown" must never be joined into a cross-session (or
    # cross-participant/device/dataset/embodiment) edge. dataset_version
    # is exempt: it is a compatibility attribute, not stream identity,
    # and is legitimately "unknown" for corpora without versioned
    # releases (e.g. PAMAP2).
    edge_identity_dims = tuple(d for d in SCOPE_IDENTITY_DIMS
                               if d != "dataset_version")
    for _ident in sorted(groups):
        plist = groups[_ident]
        plist.sort(key=lambda p: p["segment"]["window_index"])
        edges_allowed = all(
            scope_identity(plist[0])[d] != UNKNOWN_SCOPE_DIM
            for d in edge_identity_dims)
        pos = 0
        prev_assessed = None
        skip_run: List[Dict[str, Any]] = []
        for p in plist:
            if _is_skipped(p):
                skip_run.append(p)
                continue
            if skip_run:
                nodes.append(gap_node(skip_run, pos))
                pos += 1
                n_gap_nodes += 1
                skip_run = []
            node = segment_node(p)
            node["stream_position"] = pos
            pos += 1
            nodes.append(node)
            if prev_assessed is not None:
                skipped = (p["segment"]["window_index"]
                           - prev_assessed["segment"]["window_index"]
                           - 1)
                gap_s = (p["segment"]["t_start_s"]
                         - prev_assessed["segment"]["t_end_s"])
                conflict = (prev_assessed.get("segment_id") in
                            conflicted_ids or
                            p.get("segment_id") in conflicted_ids)
                if edges_allowed and not conflict:
                    edges.append(observed_edge_v2(prev_assessed, p,
                                                  skipped, gap_s))
                else:
                    n_edges_suppressed += 1
                    if conflict:
                        n_edges_suppressed_conflict += 1
            prev_assessed = p
        if skip_run:
            nodes.append(gap_node(skip_run, pos))
            n_gap_nodes += 1

    return {
        "graph_spec_version": G_OBS_SPEC_VERSION_V2,
        "edge_artifact_version": EDGE_ARTIFACT_VERSION_V2,
        "graph_kind": "observed_sequence",
        "grouping_key": list(SCOPE_IDENTITY_DIMS),
        "semantics": ("chronological ordering evidence only; edges do "
                      "not assert physical action composability; no "
                      "edge crosses dataset/session/participant/"
                      "device boundaries; ADJACENT_CONTIGUOUS requires "
                      "consecutive source rows, in-band boundary "
                      "timestamps and anomaly-free endpoints"),
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "n_gap_nodes": n_gap_nodes,
        "n_streams": len(groups),
        "edge_identity_requirement": ("edges require known "
                                      "dataset_id/session_id/"
                                      "participant_id/embodiment_id/"
                                      "device_id/stream_id; "
                                      "dataset_version exempt"),
        "n_edges_suppressed_unknown_identity": n_edges_suppressed,
        "n_edges_suppressed_identity_conflict":
            n_edges_suppressed_conflict,
        "nodes": nodes,
        "edges": edges,
    }


def graph_summary(g: Dict[str, Any]) -> Dict[str, Any]:
    from collections import Counter
    cls = Counter(e["temporal"]["adjacency_class"] for e in g["edges"])
    gaps = Counter(e["temporal"]["gap_class"] for e in g["edges"]
                   if e["temporal"]["gap_class"])
    per_device = Counter(n["scope"]["device"] for n in g["nodes"]
                         if n["node_kind"] == "evidence_segment")
    return {
        "n_nodes": g["n_nodes"],
        "n_edges": g["n_edges"],
        "n_gap_nodes": g["n_gap_nodes"],
        "n_streams": g["n_streams"],
        "adjacency_class_counts": dict(cls),
        "gap_class_counts": dict(gaps),
        "segment_nodes_per_device": dict(per_device),
    }
