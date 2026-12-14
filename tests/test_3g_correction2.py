"""Audit Correction 2 — unified observed graph tests.

Verifies that build_g_obs_v2 applies BOTH the Phase-4 identity rules
AND the Phase-2 hardened temporal rules (source-row continuity,
boundary timestamps, endpoint anomalies) — the divergence where v2
used window-count adjacency alone is closed. Synthetic fixtures only;
PAMAP2 regression is covered by the runner + existing suites.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g.milestone_3g3 import (
    action_graph, obs_graph, spec3g3)

CONDS = spec3g3.TRANSITION_CONDITIONS
_NA_PROFILE = {
    "profile_id": "test_all_not_assessed_v1",
    "profile_version": "test/condprof_v1",
    "conditions": {c: "NOT_ASSESSED" for c in CONDS}}
spec3g3.CONDITION_PROFILES[_NA_PROFILE["profile_id"]] = _NA_PROFILE


def _passport(sid, subj="subjA", dev="hand", widx=0,
              session="sess1", dataset="dsX", stream="acc+gyro",
              embodiment="human_wearable", act=4,
              t_start=0.0, t_end=2.55,
              src_start=None, src_end=None, src_basis=None,
              anomalies=None, skipped=False,
              extra_scope=None, drop_last_alias=False):
    """Minimal passport carrying the fields the unified classifier
    reads: segment.source_row_* and temporal_integrity anomaly counts."""
    dims = {d: {"status": "PASS", "details": {}}
            for d in ("provenance", "temporal_integrity",
                      "physical_validity", "semantic_observability",
                      "compositional_evidence")}
    dims["semantic_observability"]["details"] = {
        "activity_id": act, "activity_name_mapped": "walking",
        "activity_purity": 1.0}
    det = {}
    if anomalies:
        det.update(anomalies)
    dims["temporal_integrity"]["details"] = det
    if skipped:
        dims["physical_validity"]["details"]["reason"] = \
            "INVALID_INPUT_PRESENT"
    seg = {
        "window_index": widx,
        "row_start": widx * 256, "row_end_exclusive": widx * 256 + 256,
        "n_samples": 256, "t_start_s": t_start, "t_end_s": t_end,
    }
    if src_basis is not None or src_start is not None:
        seg["source_row_index_basis"] = src_basis or "source_row_index"
        seg["source_row_start"] = src_start
        seg["source_row_end_inclusive"] = src_end
    scope = {"dataset": dataset, "participant": subj,
             "session": session, "device": dev,
             "placement": "wrist", "stream": stream,
             "segment_kind": "window"}
    if extra_scope:
        scope.update(extra_scope)
    return {
        "segment_id": sid, "passport_version": "3g.2.0",
        "scope": scope,
        "embodiment": {"type": embodiment},
        "segment": seg,
        "dimensions": dims,
        "use_case_verdicts": {},
        "continuity": {},
        "source": {"artifact": f"{subj}.dat", "sha256": "0" * 64},
    }


def _pair(**kw):
    """Two consecutive windows of ONE stream with fully populated
    temporal evidence (consecutive source rows, clean anomalies,
    in-band boundary dt)."""
    a = _passport("pamap2:s:w00000", widx=0, t_start=0.0, t_end=2.55,
                  src_start=0, src_end=255, **kw)
    b = _passport("pamap2:s:w00001", widx=1, t_start=2.56, t_end=5.11,
                  src_start=256, src_end=511, **kw)
    return a, b


def _edge(g):
    assert len(g["edges"]) == 1, f"expected 1 edge, got {len(g['edges'])}"
    return g["edges"][0]


# ---------- A. source-row continuity ----------

def test_consecutive_source_rows_contiguous():
    a, b = _pair()
    e = _edge(obs_graph.build_g_obs_v2([a, b]))
    assert e["temporal"]["adjacency_class"] == \
        spec3g3.ADJACENT_CONTIGUOUS
    assert e["temporal"]["temporal_continuity"] == "CONTIGUOUS"


def test_missing_source_row_breaks_contiguity():
    a, b = _pair()
    b["segment"]["source_row_start"] = 257  # row 256 dropped
    e = _edge(obs_graph.build_g_obs_v2([a, b]))
    assert e["temporal"]["adjacency_class"] == \
        spec3g3.ADJACENT_ACROSS_GAP
    assert "SOURCE_ROW_DISCONTINUITY" in e["reason_codes"]
    assert e["temporal"]["source_row_gap_between_windows"] == 1


def test_dropped_malformed_row_inside_span_recorded():
    """A malformed row dropped INSIDE a window's source span is
    recorded on the passport; boundary continuity is decided by the
    boundary source rows (Phase-2 semantics, unchanged)."""
    a, b = _pair()
    b["segment"]["dropped_rows_inside_span"] = 1
    e = _edge(obs_graph.build_g_obs_v2([a, b]))
    assert e["temporal"]["source_rows_consecutive"] is True
    assert b["segment"]["dropped_rows_inside_span"] == 1


def test_parsed_adjacency_does_not_override_source_gap():
    """row_start/row_end (parsed) are adjacent but source rows are
    not — must NOT be contiguous."""
    a, b = _pair()
    b["segment"]["row_start"] = 256  # parsed-adjacent
    b["segment"]["source_row_start"] = 300  # source-discontinuous
    e = _edge(obs_graph.build_g_obs_v2([a, b]))
    assert e["temporal"]["adjacency_class"] == \
        spec3g3.ADJACENT_ACROSS_GAP


def test_missing_source_row_provenance_fails_closed():
    a, b = _pair()
    for p in (a, b):
        for k in ("source_row_index_basis", "source_row_start",
                  "source_row_end_inclusive"):
            p["segment"].pop(k, None)
    e = _edge(obs_graph.build_g_obs_v2([a, b]))
    assert e["temporal"]["adjacency_class"] == \
        spec3g3.ADJACENT_ACROSS_GAP
    assert "TEMPORAL_EVIDENCE_INCOMPLETE" in e["reason_codes"]
    assert e["temporal"]["source_rows_consecutive"] is None


# ---------- B. temporal integrity ----------

def test_duplicate_timestamp_anomaly_blocks():
    a, b = _pair(anomalies=None)
    b["dimensions"]["temporal_integrity"]["details"]["n_duplicate"] = 2
    e = _edge(obs_graph.build_g_obs_v2([a, b]))
    assert e["temporal"]["adjacency_class"] == \
        spec3g3.ADJACENT_ACROSS_GAP
    assert any(r.startswith("ENDPOINT_TEMPORAL_ANOMALIES")
               for r in e["reason_codes"])


def test_timestamp_reversal_anomaly_blocks():
    a, b = _pair()
    a["dimensions"]["temporal_integrity"]["details"][
        "n_reversal"] = 1
    e = _edge(obs_graph.build_g_obs_v2([a, b]))
    assert e["temporal"]["adjacency_class"] == \
        spec3g3.ADJACENT_ACROSS_GAP


def test_off_nominal_boundary_interval_blocks():
    a, b = _pair()
    b["segment"]["t_start_s"] = 2.60  # dt = 0.05 > DT_MAX 0.0125
    e = _edge(obs_graph.build_g_obs_v2([a, b]))
    assert e["temporal"]["adjacency_class"] == \
        spec3g3.ADJACENT_ACROSS_GAP
    assert "BOUNDARY_TIMING_ANOMALY" in e["reason_codes"]


def test_boundary_interval_below_band_blocks():
    a, b = _pair()
    b["segment"]["t_start_s"] = 2.551  # dt = 0.001 < DT_MIN 0.0075
    e = _edge(obs_graph.build_g_obs_v2([a, b]))
    assert e["temporal"]["adjacency_class"] == \
        spec3g3.ADJACENT_ACROSS_GAP


def test_anomalous_endpoint_blocks():
    a, b = _pair()
    a["dimensions"]["temporal_integrity"]["details"][
        "n_long_gap"] = 1
    e = _edge(obs_graph.build_g_obs_v2([a, b]))
    assert e["temporal"]["adjacency_class"] == \
        spec3g3.ADJACENT_ACROSS_GAP
    assert e["temporal"]["endpoint_temporal_anomalies"] == 1


def test_full_interval_counts_not_median_only():
    """Median dt can look fine while off-nominal interval counts are
    non-zero — the classifier must use the counts, not a median."""
    a, b = _pair()
    # details carry ONLY off-nominal counts; no median field consulted
    b["dimensions"]["temporal_integrity"]["details"] = {
        "window_dt_median_s": 0.01,   # median looks perfect
        "n_off_nominal": 3}
    e = _edge(obs_graph.build_g_obs_v2([a, b]))
    assert e["temporal"]["adjacency_class"] == \
        spec3g3.ADJACENT_ACROSS_GAP


# ---------- C. identity ----------

def _unknown_dim_tests():
    cases = [
        ("session", {"session": None}),
        ("participant", {"participant": None}),
        ("device", {"device": None}),
        ("stream", {"stream": None}),
    ]
    return cases


def test_unknown_session_blocks_edge():
    a, b = _pair()
    a["scope"]["session"] = b["scope"]["session"] = None
    g = obs_graph.build_g_obs_v2([a, b])
    assert g["n_edges"] == 0
    assert g["n_edges_suppressed_unknown_identity"] == 1


def test_unknown_participant_blocks_edge():
    a, b = _pair()
    a["scope"]["participant"] = b["scope"]["participant"] = None
    assert obs_graph.build_g_obs_v2([a, b])["n_edges"] == 0


def test_unknown_embodiment_blocks_edge():
    a, b = _pair()
    a["embodiment"]["type"] = b["embodiment"]["type"] = None
    assert obs_graph.build_g_obs_v2([a, b])["n_edges"] == 0


def test_unknown_device_blocks_edge():
    a, b = _pair()
    a["scope"]["device"] = b["scope"]["device"] = None
    assert obs_graph.build_g_obs_v2([a, b])["n_edges"] == 0


def test_unknown_stream_blocks_edge():
    a, b = _pair()
    a["scope"]["stream"] = b["scope"]["stream"] = None
    assert obs_graph.build_g_obs_v2([a, b])["n_edges"] == 0


def test_dataset_version_unknown_exempt():
    """dataset_version may legitimately be 'unknown' — edges still
    form when every OTHER identity dim is known."""
    a, b = _pair()
    # no dataset_version anywhere -> "unknown"; edge must still form
    e = _edge(obs_graph.build_g_obs_v2([a, b]))
    assert e["scope"]["dataset_version"] == "unknown"
    assert e["temporal"]["adjacency_class"] == \
        spec3g3.ADJACENT_CONTIGUOUS


def test_conflicting_identity_aliases_block_edge():
    a, b = _pair()
    a["scope"]["participant_id"] = "subjB"   # conflicts w/ participant
    b["scope"]["participant_id"] = "subjB"
    g = obs_graph.build_g_obs_v2([a, b])
    assert g["n_edges"] == 0
    assert g["n_edges_suppressed_identity_conflict"] == 1
    assert obs_graph.scope_identity_conflicts(a) == ["participant_id"]


def test_different_sessions_not_joined():
    a, b = _pair()
    b["scope"]["session"] = "sess2"
    assert obs_graph.build_g_obs_v2([a, b])["n_edges"] == 0


def test_different_participants_not_joined():
    a, b = _pair()
    b["scope"]["participant"] = "subjB"
    assert obs_graph.build_g_obs_v2([a, b])["n_edges"] == 0


def test_valid_known_identity_control():
    a, b = _pair()
    g = obs_graph.build_g_obs_v2([a, b])
    assert g["n_edges"] == 1
    e = _edge(g)
    assert e["scope"]["dataset_id"] == "dsX"
    assert e["scope"]["session_id"] == "sess1"
    assert e["scope"]["participant_id"] == "subjA"
    assert e["scope"]["device_id"] == "hand"
    assert e["scope"]["stream_id"] == "acc+gyro"
    assert e["scope"]["embodiment_id"] == "human_wearable"


# ---------- D. graph semantics ----------

def test_gap_edge_keeps_gap_classification():
    a, _ = _pair()
    # insert a skipped window between a and c
    skip = _passport("pamap2:s:w00001", widx=1, skipped=True,
                     t_start=2.56, t_end=5.11,
                     src_start=256, src_end=511)
    c = _passport("pamap2:s:w00002", widx=2, act=5,
                  t_start=7.66, t_end=10.21,
                  src_start=768, src_end=1023)
    g = obs_graph.build_g_obs_v2([a, skip, c])
    assert len(g["edges"]) == 1
    e = g["edges"][0]
    assert e["temporal"]["adjacency_class"] == \
        spec3g3.ADJACENT_ACROSS_GAP
    assert e["temporal"]["bridges_gap"] is True
    assert e["temporal"]["gap_class"] in ("SHORT", "MEDIUM", "LONG")
    assert g["n_gap_nodes"] == 1


def test_gap_edge_not_contiguous():
    a, _ = _pair()
    skip = _passport("pamap2:s:w00001", widx=1, skipped=True,
                     t_start=2.56, t_end=5.11)
    c = _passport("pamap2:s:w00002", widx=2,
                  t_start=7.66, t_end=10.21)
    e = _edge(obs_graph.build_g_obs_v2([a, skip, c]))
    assert e["temporal"]["temporal_continuity"] == "LIMITED"
    assert e["temporal"]["adjacency_class"] != \
        spec3g3.ADJACENT_CONTIGUOUS


def test_no_cross_session_edges():
    a, b = _pair(session="sess1")
    c = _passport("pamap2:s:w00002", widx=2, session="sess2",
                  t_start=5.11, t_end=7.66,
                  src_start=512, src_end=767)
    g = obs_graph.build_g_obs_v2([a, b, c])
    assert g["n_edges"] == 1  # only a->b within sess1


def test_public_entry_points_share_classification():
    """build_g_obs_hardened and build_g_obs_v2 must classify the SAME
    edge identically (continuity rules unified); v2 adds scope."""
    a, b = _pair()
    gh = obs_graph.build_g_obs_hardened([a, b])
    gv = obs_graph.build_g_obs_v2([a, b])
    eh = gh["edges"][0]
    ev = gv["edges"][0]
    for k in ("adjacency_class", "temporal_continuity",
              "source_rows_consecutive", "boundary_interval_s",
              "endpoint_temporal_anomalies"):
        assert eh["temporal"][k] == ev["temporal"][k], k
    # v2 edge carries the 7-dim identity; hardened carries 3-dim
    assert set(ev["scope"]) == set(spec3g3_SCOPE())


def spec3g3_SCOPE():
    return obs_graph.SCOPE_IDENTITY_DIMS


def test_deterministic_rebuild_identical():
    a, b = _pair()
    g1 = obs_graph.build_g_obs_v2([a, b])
    g2 = obs_graph.build_g_obs_v2([a, b])
    assert g1["edges"] == g2["edges"]
    assert g1["nodes"] == g2["nodes"]


def test_g_act_not_supported_by_chronology_alone():
    """A contiguous G_obs edge is chronology only — G_act still needs
    the full evidence gate (empty store -> no edges)."""
    from experiments.cross_embodiment.milestone_3g.milestone_3g3 \
        import evidence as ev
    a, b = _pair(act=4)
    b["segment"]["window_index"] = 1
    b["dimensions"]["semantic_observability"]["details"][
        "activity_id"] = 5
    g = obs_graph.build_g_obs_v2([a, b])
    assert g["edges"][0]["temporal"]["adjacency_class"] == \
        spec3g3.ADJACENT_CONTIGUOUS
    store = ev.make_evidence_store([])
    cands = action_graph.build_candidates_v2(
        g, {c: "NOT_ASSESSED" for c in CONDS}, evidence_store=store)
    assert cands
    res = action_graph.build_g_act_v2(
        cands, evidence_store=store, source_verifier=None,
        condition_profile=_NA_PROFILE,
        g_obs=g)
    assert res["n_edges"] == 0
