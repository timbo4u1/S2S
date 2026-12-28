"""Multi-file LeRobot v3 shard compatibility tests (milestone 8.2.8.4.5).

Exercises the REAL adapter (lerobot_v3.build_profile) and diagnostics
(signal_diagnostics.diagnose_lerobot_v3) on deterministic synthetic
datasets spread across multiple ``data/chunk-XXX/file-YYY.parquet``
shards, including an episode whose rows span a shard boundary.

Requires pyarrow; skipped otherwise.
"""
import json
import sys
from pathlib import Path

import pytest

pyarrow = pytest.importorskip("pyarrow")
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import test_episode_identity as tei  # noqa: E402
from s2s_admission import lerobot_v3 as lv  # noqa: E402
from s2s_admission import signal_diagnostics as sd  # noqa: E402


# ---------------------------------------------------------------------------
# multi-shard fixture writer
# ---------------------------------------------------------------------------

def _write_split_dataset(root, rows, episode_spans, file_of_row,
                         drop_columns=(), write_order=None):
    """Write a LeRobot v3 dataset whose rows are distributed across
    multiple data files.

    ``file_of_row``: callable(row) -> (chunk_index, file_index) giving
    the shard each row belongs to. ``episode_spans``: (episode_index,
    from_index, to_index) declared global ranges. Episode metadata
    ``data/chunk_index``/``data/file_index`` records the shard holding
    the episode's FIRST row (LeRobot v3 convention for episodes that
    may span files)."""
    root = Path(root)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    feats = {
        "episode_index": {"dtype": "int64", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
        "timestamp": {"dtype": "float64", "shape": [1]},
        "observation.state": {"dtype": "float32", "shape": [2]},
        "action": {"dtype": "float32", "shape": [2]},
    }
    n = len(rows)
    info = {
        "codebase_version": "v3.0",
        "robot_type": "synthetic",
        "dataset_id": "multishard_test",
        "total_episodes": len(episode_spans),
        "total_frames": n,
        "total_tasks": 1,
        "fps": 10,
        "chunks_size": 1000,
        "data_path": "data/chunk-{chunk_index:03d}/"
                     "file-{file_index:03d}.parquet",
        "video_path": None,
        "features": feats,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))

    # group rows by shard, preserving global order within each shard
    by_file = {}
    for r in rows:
        key = file_of_row(r)
        by_file.setdefault(key, []).append(r)

    def _table(rs):
        cols = {}
        for k in rs[0]:
            if k in drop_columns:
                continue
            vals = [x.get(k) for x in rs]
            if isinstance(vals[0], list):
                cols[k] = pa.array(
                    vals, pa.list_(pa.float64(), len(vals[0])))
            else:
                cols[k] = pa.array(vals)
        return pa.table(cols)

    order = write_order or sorted(by_file)
    for chunk, file in order:
        d = root / "data" / f"chunk-{chunk:03d}"
        d.mkdir(parents=True, exist_ok=True)
        pq.write_table(_table(by_file[(chunk, file)]),
                       d / f"file-{file:03d}.parquet")

    ep_rows = []
    for eidx, frm, to in episode_spans:
        first_row = rows[frm]
        c, f = file_of_row(first_row)
        ep_rows.append({
            "episode_index": eidx,
            "length": to - frm,
            "dataset_from_index": frm,
            "dataset_to_index": to,
            "data/chunk_index": c,
            "data/file_index": f,
            "tasks": [0],
        })
    ep_cols = {k: [r[k] for r in ep_rows] for k in ep_rows[0]}
    pq.write_table(pa.table(ep_cols),
                   root / "meta" / "episodes" / "chunk-000"
                   / "file-000.parquet")
    return root


def _two_shard_corpus(tmp_path, corruption=None, drop_columns=(),
                      n_eps=(10, 10, 8), split_at=16, write_order=None):
    """28-row corpus (10+10+8) split at global row 16: episode 1 spans
    the file boundary. file-000 = rows 0..15, file-001 = rows 16..27."""
    rows, truth = tei._base_rows(n_eps)
    spans = tei._episode_spans(truth)
    if corruption:
        tei._apply_corruption(rows, truth, corruption[0],
                              **corruption[1])
    root = _write_split_dataset(
        tmp_path / "ds", rows, spans,
        file_of_row=lambda r: (0, 0 if r["index"] < split_at else 1),
        drop_columns=drop_columns, write_order=write_order)
    return root, truth


def _single_file_corpus(tmp_path, n_eps=(10, 10, 8)):
    return tei._corpus(tmp_path, n_eps=n_eps)


def _verdicts(report):
    return {e["episode_index"]: e["verdict"]
            for e in report["episodes"]}


# ---------------------------------------------------------------------------
# C1-C4: clean multi-shard behavior
# ---------------------------------------------------------------------------

def test_c1_clean_two_shard_passes(tmp_path):
    root, truth = _two_shard_corpus(tmp_path)
    profile, report = lv.build_profile(root, out_dir=tmp_path / "p")
    assert all(v == "ADMISSIBLE" for v in _verdicts(report).values())
    assert report["structural_consistency"]["status"] == "consistent"
    assert report["row_accounting"]["total_rows_in_data_files"] == 28
    assert report["row_accounting"]["rows_in_selected_episode_ranges"] \
        == 28
    # episode 1 spans the shard boundary -> two contributing shards
    ep1 = [e for e in report["episodes"] if e["episode_index"] == 1][0]
    assert len(ep1["data_shards"]) == 2
    assert ep1["data_shards"][0]["row_range"] == [10, 16]
    assert ep1["data_shards"][1]["row_range"] == [16, 20]
    # content extract contains all 10 rows of the spanning episode
    content = (tmp_path / "p" / "content"
               / "lerobot_ep_000001.jsonl").read_text().strip()
    assert len(content.splitlines()) == 10


def test_c2_episodes_distributed_across_files(tmp_path):
    root, truth = _two_shard_corpus(tmp_path)
    _p, report = lv.build_profile(root)
    for e in report["episodes"]:
        assert e["actual_rows"] == e["declared_length"]
    # episode->shard mapping: ep0 file-000, ep1 spans, ep2 file-001
    eps = {e["episode_index"]: e for e in report["episodes"]}
    assert eps[0]["data_shards"][0]["path"].endswith("file-000.parquet")
    assert eps[2]["data_shards"][0]["path"].endswith("file-001.parquet")
    assert len(eps[1]["data_shards"]) == 2


def test_c3_global_indices_continue_across_boundary(tmp_path):
    root, truth = _two_shard_corpus(tmp_path)
    _p, report = lv.build_profile(root)
    # no duplicate/range/position problems anywhere
    for e in report["episodes"]:
        codes = [p["code"] for p in e["integrity_problems"]]
        assert "duplicate_global_index" not in codes
        assert "global_index_range_mismatch" not in codes
        assert "global_index_position_mismatch" not in codes
    sc = report["structural_consistency"]
    assert sc["status"] == "consistent"
    assert not any(p["code"] == "duplicate_global_index_values"
                   for p in sc["dataset_problems"])


def test_c4_discovery_order_does_not_matter(tmp_path):
    # write file-001 BEFORE file-000 on disk
    root_a, _ = _two_shard_corpus(tmp_path / "a")
    root_b, _ = _two_shard_corpus(
        tmp_path / "b", write_order=[(0, 1), (0, 0)])
    _pa, ra = lv.build_profile(root_a)
    _pb, rb = lv.build_profile(root_b)
    assert _verdicts(ra) == _verdicts(rb)
    assert ra["structural_consistency"]["status"] == \
        rb["structural_consistency"]["status"]
    for ea, eb in zip(ra["episodes"], rb["episodes"]):
        assert ea["actual_rows"] == eb["actual_rows"]
        assert [d["path"] for d in ea["data_shards"]] == \
            [d["path"] for d in eb["data_shards"]]


# ---------------------------------------------------------------------------
# C5-C7: corruption detection across shards
# ---------------------------------------------------------------------------

def test_c5_duplicate_global_index_across_shards(tmp_path):
    rows, truth = tei._base_rows((10, 10, 8))
    spans = tei._episode_spans(truth)
    # row at global 16 (first row of file-001) reuses index 15 ->
    # duplicate across the shard boundary AND position mismatch
    rows[16]["index"] = 15
    root = _write_split_dataset(
        tmp_path / "ds", rows, spans,
        file_of_row=lambda r: (0, 0 if r["index"] < 16 else 1))
    _p, report = lv.build_profile(root)
    codes = {p["code"] for e in report["episodes"]
             for p in e["integrity_problems"]}
    assert "duplicate_global_index" in codes or \
        "global_index_position_mismatch" in codes or \
        "global_index_range_mismatch" in codes
    assert report["structural_consistency"]["status"] == "inconsistent"
    assert any(p["code"] == "duplicate_global_index_values"
               for p in report["structural_consistency"]
               ["dataset_problems"])
    # the mismatch report must identify shard, shard-local row,
    # expected global index, actual index value and episode
    pos_problems = [p for e in report["episodes"]
                    for p in e["integrity_problems"]
                    if p["code"] == "global_index_position_mismatch"]
    assert pos_problems, "expected global_index_position_mismatch"
    p = pos_problems[0]
    assert p["rows"] >= 1
    m = p["mismatches"][0]
    for key in ("shard", "shard_row", "expected_global_index",
                "actual_index", "episode_index"):
        assert key in m, key
    assert m["shard"].startswith("data/chunk-") \
        and m["shard"].endswith(".parquet")
    assert isinstance(m["shard_row"], int)
    assert m["actual_index"] != m["expected_global_index"]


def test_c6_missing_index_column_explicit(tmp_path):
    # index column absent entirely: coverage must be reported as
    # unavailable, never silently assumed
    root, truth = _two_shard_corpus(tmp_path, drop_columns=("index",))
    _p, report = lv.build_profile(root)
    ra = report["row_accounting"]
    assert ra["index_column_files"] == 0
    assert ra["unique_index_values_observed"] == 0
    assert report["episode_identity"]["status"] == "NOT_VERIFIABLE"
    # episode row scans still reconcile by position
    for e in report["episodes"]:
        assert e["actual_rows"] == e["declared_length"]


def test_c7_wrong_episode_assignment_detected(tmp_path):
    # relabel the episode_index column of every file-001 row to ep 0
    rows, truth = tei._base_rows((10, 10, 8))
    spans = tei._episode_spans(truth)
    for r in rows:
        if r["index"] >= 16:
            r["episode_index"] = 0
    root = _write_split_dataset(
        tmp_path / "ds", rows, spans,
        file_of_row=lambda r: (0, 0 if r["index"] < 16 else 1))
    _p, report = lv.build_profile(root)
    assert report["structural_consistency"]["status"] == "inconsistent"
    codes = {p["code"] for e in report["episodes"]
             for p in e["integrity_problems"]}
    assert "episode_index_mismatch" in codes
    # declared ep1/ep2 now have no rows claiming them
    assert report["structural_consistency"][
        "declared_episodes_without_data_rows"]


# ---------------------------------------------------------------------------
# C8-C9: sidecar behavior across shards
# ---------------------------------------------------------------------------

def test_c8_valid_sidecar_across_shards(tmp_path):
    root, truth = _two_shard_corpus(tmp_path)
    anchor = tei._anchor(tmp_path / "a.json", root, truth)
    _p, report = lv.build_profile(root, episode_identity_anchor=anchor)
    ident = report["episode_identity"]
    assert ident["status"] == "VERIFIED"
    assert ident["rows_checked"] == len(truth) == 28
    assert ident["rows_mismatched"] == 0


def test_c9_no_sidecar_not_verifiable(tmp_path):
    root, truth = _two_shard_corpus(tmp_path)
    _p, report = lv.build_profile(root)
    assert report["episode_identity"]["status"] == "NOT_VERIFIABLE"
    # verdicts unaffected
    assert all(v == "ADMISSIBLE" for v in _verdicts(report).values())


def test_c8b_sidecar_detects_cross_shard_relabel(tmp_path):
    # corruption lives entirely in file-001; sidecar must still catch it
    rows, truth = tei._base_rows((10, 10, 8))
    spans = tei._episode_spans(truth)
    for r in rows:
        if r["index"] >= 20:  # episode 2 rows, all in file-001
            r["episode_index"] = 1
    root = _write_split_dataset(
        tmp_path / "ds", rows, spans,
        file_of_row=lambda r: (0, 0 if r["index"] < 16 else 1))
    anchor = tei._anchor(tmp_path / "a.json", root, truth)
    _p, report = lv.build_profile(root, episode_identity_anchor=anchor)
    ident = report["episode_identity"]
    assert ident["status"] == "MISMATCH"
    assert ident["rows_mismatched"] == 8
    # warning-only: verdicts identical to anchor-free run
    _p2, report2 = lv.build_profile(root)
    assert _verdicts(report) == _verdicts(report2)


# ---------------------------------------------------------------------------
# C10-C12: max_rows across shard boundaries (diagnose path)
# ---------------------------------------------------------------------------

def _diag(root, **kw):
    return sd.diagnose_lerobot_v3(root, **kw)


def test_c10_max_rows_within_first_shard(tmp_path):
    root, _ = _two_shard_corpus(tmp_path)
    rep = _diag(root, max_rows=10, batch_size=4)
    assert rep["coverage"] == "SAMPLED"
    assert rep["rows_scanned"] == 10
    assert rep["truncated"] is True
    assert rep["row_accounting"]["scan_truncated"] is True
    assert rep["row_accounting"]["configured_max_rows"] == 10
    # only episode 0's rows were scanned; episodes 1-2 unseen
    assert rep["episodes_total"] == 1


def test_c11_max_rows_crosses_shard_boundary(tmp_path):
    root, _ = _two_shard_corpus(tmp_path)
    rep = _diag(root, max_rows=18, batch_size=4)
    assert rep["coverage"] == "SAMPLED"
    assert rep["rows_scanned"] == 18  # 16 rows file-000 + 2 of file-001
    acct = rep["row_accounting"]
    assert acct["scan_truncated"] is True
    # determinism: repeated bounded scan identical
    rep2 = _diag(root, max_rows=18, batch_size=4)
    assert rep2["rows_scanned"] == rep["rows_scanned"]
    assert rep2["channels"] == rep["channels"]


def test_c12_max_rows_exceeds_total(tmp_path):
    root, _ = _two_shard_corpus(tmp_path)
    rep = _diag(root, max_rows=100, batch_size=8)
    assert rep["coverage"] == "FULL_SCAN"
    assert rep["rows_scanned"] == 28
    assert rep["truncated"] is False


# ---------------------------------------------------------------------------
# Part D: single-file vs two-shard equivalence
# ---------------------------------------------------------------------------

def test_d_single_vs_multi_equivalent(tmp_path):
    root1, truth = _single_file_corpus(tmp_path / "single")
    root2, _ = _two_shard_corpus(tmp_path / "multi")

    p1, r1 = lv.build_profile(root1, out_dir=tmp_path / "p1")
    p2, r2 = lv.build_profile(root2, out_dir=tmp_path / "p2")

    # substantive profile fields identical
    for e1, e2 in zip(p1["episodes"], p2["episodes"]):
        assert e1["n_steps"] == e2["n_steps"]
        assert e1["evidence"]["action_integrity"] == \
            e2["evidence"]["action_integrity"]
        assert e1["evidence"]["observation_integrity"] == \
            e2["evidence"]["observation_integrity"]
        assert e1["eligibility"] == e2["eligibility"]
        # content extracts are row-identical -> same hash
        assert e1["content_sha256"] == e2["content_sha256"]
    assert p1["action_contract"] == p2["action_contract"]
    assert p1["modalities"] == p2["modalities"]

    # report-level substantive fields identical
    assert _verdicts(r1) == _verdicts(r2)
    assert r1["structural_consistency"]["status"] == \
        r2["structural_consistency"]["status"] == "consistent"
    assert r1["episode_identity"]["status"] == \
        r2["episode_identity"]["status"] == "NOT_VERIFIABLE"
    for k in ("total_rows_in_data_files", "declared_episode_rows",
              "rows_in_selected_episode_ranges",
              "rows_with_valid_episode_index",
              "rows_null_episode_index",
              "rows_invalid_episode_index",
              "rows_unassigned_episode_index",
              "unique_index_values_observed"):
        assert r1["row_accounting"][k] == r2["row_accounting"][k], k

    # expected file-layout differences only: shard paths/counts
    assert r1["row_accounting"]["data_files"] == 1
    assert r2["row_accounting"]["data_files"] == 2
    assert any(len(e["data_shards"]) > 1 for e in r2["episodes"])

    # signal diagnostics identical for equivalent data
    d1 = _diag(root1, batch_size=8)
    d2 = _diag(root2, batch_size=8)
    assert d1["channels"] == d2["channels"]
    assert d1["episode_channels"] == d2["episode_channels"]
    assert d1["coverage"] == d2["coverage"] == "FULL_SCAN"

    # sidecar: per-layout fingerprints differ (episode metadata records
    # the start shard), but each verifies against its own layout
    a1 = tei._anchor(tmp_path / "a1.json", root1, truth)
    a2 = tei._anchor(tmp_path / "a2.json", root2, truth)
    _, rr1 = lv.build_profile(root1, episode_identity_anchor=a1)
    _, rr2 = lv.build_profile(root2, episode_identity_anchor=a2)
    assert rr1["episode_identity"]["status"] == "VERIFIED"
    assert rr2["episode_identity"]["status"] == "VERIFIED"
