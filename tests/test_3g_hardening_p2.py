"""Phase 2 hardening tests — source-row provenance, timestamp
integrity, and hardened graph continuity."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g import (pamap2,
                                                     temporal_audit)
from experiments.cross_embodiment.milestone_3g.milestone_3g3 import \
    obs_graph


def _write_dat(path: Path, rows: list):
    """rows: list of either 54-float lists or raw strings."""
    with open(path, "w") as f:
        for r in rows:
            f.write((r if isinstance(r, str) else " ".join(
                f"{x:.6f}" for x in r)) + "\n")


def _row(ts=0.0, aid=1):
    r = [0.0] * 54
    r[0] = ts
    r[1] = aid
    return r


def _subject(tmp_path, name="subject900.dat", n=600, drop_at=None,
             ts_fn=None):
    rows = []
    for i in range(n):
        ts = ts_fn(i) if ts_fn else i * 0.01
        rows.append(_row(ts))
    if drop_at is not None:
        rows[drop_at] = "1 2 3"  # malformed: wrong field count
    p = tmp_path / name
    _write_dat(p, rows)
    return p


# ---------- source-row provenance ----------

def test_source_row_indices_stable(tmp_path):
    p = _subject(tmp_path, drop_at=100)
    sd = pamap2.load_subject(p)
    assert sd.n_source_rows == 600
    assert sd.n_rows_valid == 599
    assert sd.n_rows_dropped_malformed == 1
    # parsed row 100 corresponds to source row 101
    assert sd.source_row_indices[100] == 101
    assert sd.source_row_indices[99] == 99
    # dropped row recorded with reason + position
    assert len(sd.dropped_rows) == 1
    d = sd.dropped_rows[0]
    assert d.source_row_index == 100
    assert d.reason == "wrong_field_count"
    assert d.n_fields == 3


def test_blank_and_non_numeric_drops(tmp_path):
    rows = [_row(i * 0.01) for i in range(10)]
    rows[3] = ""                     # blank line
    rows[5] = " ".join(["x"] * 54)   # non-numeric
    rows[7] = "1 2 3"                # wrong count
    p = tmp_path / "subject901.dat"
    _write_dat(p, rows)
    sd = pamap2.load_subject(p)
    assert sd.n_source_rows == 10
    assert sd.n_rows_valid == 7
    reasons = {d.source_row_index: d.reason for d in sd.dropped_rows}
    assert reasons == {3: "blank_line", 5: "non_numeric",
                       7: "wrong_field_count"}
    assert list(sd.source_row_indices) == [0, 1, 2, 4, 6, 8, 9]


def test_window_source_rows_mapping(tmp_path):
    p = _subject(tmp_path, n=600, drop_at=300)
    sd = pamap2.load_subject(p)
    # window covering parsed rows 256..511 includes the dropped row
    info = pamap2.window_source_rows(sd, 256, 512)
    assert info["source_row_start"] == 256
    assert info["source_row_end_inclusive"] == 512
    assert info["dropped_rows_inside_span"] == 1
    assert info["consecutive_source_rows"] is False
    # clean window
    info2 = pamap2.window_source_rows(sd, 0, 256)
    assert info2["consecutive_source_rows"] is True
    assert info2["source_row_span"] == 256


def test_parsed_index_never_source_reference(tmp_path):
    p = _subject(tmp_path, n=600, drop_at=10)
    sd = pamap2.load_subject(p)
    # passport segment marks the basis explicitly
    from experiments.cross_embodiment.milestone_3g import passport
    pw = passport.base_passport("pamap2:subject900:hand:w00001",
                                sd, "hand", 256, 512, 1)
    seg = pw["segment"]
    assert seg["row_index_basis"] == "parsed_row_index"
    assert seg["source_row_index_basis"] == "source_row_index"
    # source row of parsed row 256 is 257 (one drop before it)
    assert seg["source_row_start"] == 257
    assert pw["source"]["source_id"] == "pamap2:subject900"
    assert pw["source"]["n_source_rows"] == 600


# ---------- timestamp interval audit ----------

def test_duplicate_and_reversal_detection():
    ts = np.array([0.0, 0.01, 0.01, 0.02, 0.015, 0.03])
    a = temporal_audit.analyze_intervals(ts)
    assert a["duplicates"] == 1
    assert a["reversals"] == 1
    assert a["off_nominal"] is True


def test_isolated_long_interval_caught():
    """Negative test: a 10 ms median must NOT conceal a local gap."""
    ts = np.concatenate([
        np.arange(0, 1.0, 0.01),
        np.array([1.0 + 0.5]),          # single 0.5 s jump
        np.arange(1.5 + 0.01, 3.0, 0.01)])
    a = temporal_audit.analyze_intervals(ts)
    assert abs(a["median_dt_s"] - 0.01) < 0.001  # median looks perfect
    assert a["n_long_gap"] == 1
    assert a["max_dt_s"] > 0.4
    assert a["off_nominal"] is True
    # window-level assessment also catches it
    w = temporal_audit.assess_window_temporal(ts)
    assert w["status"] == "WARNING"
    assert any(r.startswith("LONG_GAP") for r in w["reasons"])


def test_sub_nominal_and_off_nominal_intervals():
    ts = np.array([0.0, 0.004, 0.014, 0.024, 0.05, 0.06])
    w = temporal_audit.assess_window_temporal(ts)
    assert w["status"] == "WARNING"
    assert any("SUB_NOMINAL" in r for r in w["reasons"])
    assert any("OFF_NOMINAL" in r or "LONG_GAP" in r
               for r in w["reasons"])


def test_clean_window_passes():
    ts = np.arange(0, 2.56, 0.01)
    w = temporal_audit.assess_window_temporal(ts)
    assert w["status"] == "PASS"
    assert w["reasons"] == []


def test_nonconsecutive_source_rows_flagged(tmp_path):
    p = _subject(tmp_path, n=600, drop_at=300)
    sd = pamap2.load_subject(p)
    s, e = 256, 512
    src = pamap2.window_source_rows(sd, s, e)
    w = temporal_audit.assess_window_temporal(
        sd.timestamps_s[s:e], src)
    assert w["status"] == "WARNING"
    assert any(r.startswith("NON_CONSECUTIVE_SOURCE_ROWS")
               for r in w["reasons"])


def test_timestamp_gap_with_consecutive_source_rows(tmp_path):
    """Source rows consecutive but timestamps gapped -> still
    WARNING (temporal anomaly is independent of row adjacency)."""
    ts_fn = lambda i: i * 0.01 if i < 300 else \
        (i - 1) * 0.01 + 2.0  # +2 s jump at row 300, rows consecutive
    p = _subject(tmp_path, n=600, ts_fn=ts_fn)
    sd = pamap2.load_subject(p)
    s, e = 256, 512
    src = pamap2.window_source_rows(sd, s, e)
    assert src["consecutive_source_rows"] is True
    w = temporal_audit.assess_window_temporal(
        sd.timestamps_s[s:e], src)
    assert w["status"] == "WARNING"
    assert any(r.startswith("LONG_GAP") for r in w["reasons"])


# ---------- graph continuity ----------

def _passport(sid, widx, s, e, t0, t1, skipped=False, src_rows=None,
              anomalies=0):
    dims = {d: {"status": "PASS", "details": {}}
            for d in ("provenance", "temporal_integrity",
                      "physical_validity", "semantic_observability",
                      "compositional_evidence", "uncertainty_missingness")}
    dims["physical_validity"]["details"] = (
        {"reason": "INVALID_INPUT_PRESENT"} if skipped else {})
    dims["temporal_integrity"]["details"] = {
        "n_duplicate": 0, "n_reversal": 0, "n_sub_nominal": 0,
        "n_off_nominal": 0, "n_long_gap": anomalies}
    seg = {"row_index_basis": "parsed_row_index",
           "row_start": s, "row_end_exclusive": e,
           "window_index": widx, "n_samples": e - s,
           "t_start_s": t0, "t_end_s": t1}
    if src_rows:
        seg.update({"source_row_index_basis": "source_row_index",
                    "source_row_start": src_rows[0],
                    "source_row_end_inclusive": src_rows[1],
                    "consecutive_source_rows":
                        src_rows[1] - src_rows[0] + 1 == e - s})
    return {"segment_id": sid, "passport_version": "3g.2.0",
            "scope": {"dataset": "pamap2", "participant": "subjT",
                      "session": "protocol", "device": "hand",
                      "stream": "x"},
            "segment": seg, "source": {"artifact": "x.dat",
                                       "sha256": "0" * 64},
            "dimensions": dims, "continuity": {}}


def test_hardened_edge_contiguous_requires_full_evidence():
    a = _passport("pamap2:subjT:hand:w00000", 0, 0, 256, 0.0, 2.55,
                  src_rows=(0, 255))
    b = _passport("pamap2:subjT:hand:w00001", 1, 256, 512, 2.56, 5.11,
                  src_rows=(256, 511))
    e = obs_graph.observed_edge_hardened(a, b, 0, 0.01)
    assert e["temporal"]["adjacency_class"] == "ADJACENT_CONTIGUOUS"
    assert e["temporal"]["temporal_continuity"] == "CONTIGUOUS"


def test_hardened_edge_source_row_gap_not_contiguous():
    a = _passport("pamap2:subjT:hand:w00000", 0, 0, 256, 0.0, 2.55,
                  src_rows=(0, 255))
    # dst parsed start 256 but source start 258 (2 dropped rows)
    b = _passport("pamap2:subjT:hand:w00001", 1, 256, 512, 2.56, 5.11,
                  src_rows=(258, 513))
    e = obs_graph.observed_edge_hardened(a, b, 0, 0.01)
    assert e["temporal"]["adjacency_class"] == \
        "ADJACENT_ACROSS_GAP"
    assert "SOURCE_ROW_DISCONTINUITY" in e["reason_codes"]
    assert e["temporal"]["source_row_gap_between_windows"] == 2
    assert "not continuously observed" in \
        " ".join(e["limitations"])


def test_hardened_edge_boundary_timing_anomaly():
    a = _passport("pamap2:subjT:hand:w00000", 0, 0, 256, 0.0, 2.55,
                  src_rows=(0, 255))
    b = _passport("pamap2:subjT:hand:w00001", 1, 256, 512, 3.06, 5.61,
                  src_rows=(256, 511))  # 0.51 s boundary gap
    e = obs_graph.observed_edge_hardened(a, b, 0, 0.51)
    assert e["temporal"]["adjacency_class"] == \
        "ADJACENT_ACROSS_GAP"
    assert "BOUNDARY_TIMING_ANOMALY" in e["reason_codes"]


def test_hardened_edge_endpoint_anomalies():
    a = _passport("pamap2:subjT:hand:w00000", 0, 0, 256, 0.0, 2.55,
                  src_rows=(0, 255), anomalies=2)
    b = _passport("pamap2:subjT:hand:w00001", 1, 256, 512, 2.56, 5.11,
                  src_rows=(256, 511))
    e = obs_graph.observed_edge_hardened(a, b, 0, 0.01)
    assert e["temporal"]["adjacency_class"] == \
        "ADJACENT_ACROSS_GAP"
    assert any(r.startswith("ENDPOINT_TEMPORAL_ANOMALIES")
               for r in e["reason_codes"])


def test_hardened_edge_missing_evidence_not_contiguous():
    """Legacy passport without source-row/timing evidence can never
    be silently contiguous under the hardened classifier."""
    a = _passport("pamap2:subjT:hand:w00000", 0, 0, 256, 0.0, 2.55)
    b = _passport("pamap2:subjT:hand:w00001", 1, 256, 512, 2.56, 5.11)
    e = obs_graph.observed_edge_hardened(a, b, 0, 0.01)
    assert e["temporal"]["adjacency_class"] == \
        "ADJACENT_ACROSS_GAP"
    assert "TEMPORAL_EVIDENCE_INCOMPLETE" in e["reason_codes"]


def test_hardened_edge_across_invalid_windows_unchanged():
    a = _passport("pamap2:subjT:hand:w00000", 0, 0, 256, 0.0, 2.55,
                  src_rows=(0, 255))
    b = _passport("pamap2:subjT:hand:w00003", 3, 768, 1024, 7.68, 10.23,
                  src_rows=(768, 1023))
    e = obs_graph.observed_edge_hardened(a, b, 2, 5.13)
    assert e["temporal"]["adjacency_class"] == \
        "ADJACENT_ACROSS_GAP"
    assert e["temporal"]["gap_class"] in ("SHORT", "MEDIUM", "LONG")


def test_no_promotion_of_chronology_to_composability():
    a = _passport("pamap2:subjT:hand:w00000", 0, 0, 256, 0.0, 2.55,
                  src_rows=(0, 255))
    b = _passport("pamap2:subjT:hand:w00001", 1, 256, 512, 2.56, 5.11,
                  src_rows=(256, 511))
    g = obs_graph.build_g_obs_hardened([a, b])
    assert len(g["edges"]) == 1
    e = g["edges"][0]
    assert "NOT" in e["semantics"]
    assert "chronological" in e["semantics"]
    # G_obs edges are never action transitions
    assert e["edge_kind"] == "observed_sequence"


def test_stream_isolation_preserved():
    """Edges never cross participant/session/device boundaries even
    under the hardened builder."""
    a = _passport("pamap2:subjA:hand:w00000", 0, 0, 256, 0.0, 2.55,
                  src_rows=(0, 255))
    b = _passport("pamap2:subjB:hand:w00000", 0, 0, 256, 0.0, 2.55,
                  src_rows=(0, 255))
    c = _passport("pamap2:subjA:chest:w00000", 0, 0, 256, 0.0, 2.55,
                  src_rows=(0, 255))
    b["scope"]["participant"] = "subjB"
    c["scope"]["device"] = "chest"
    g = obs_graph.build_g_obs_hardened([a, b, c])
    assert g["n_edges"] == 0
