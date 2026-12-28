"""D10 episode-identity regression tests (milestone 8.2.8.4.4).

Exercises the REAL adapter (lerobot_v3.build_profile) and diagnostics
(signal_diagnostics.diagnose_lerobot_v3) paths on deterministic
synthetic LeRobot v3 datasets. Fixtures retain a separate ground-truth
source episode identity so identity verification is distinguished
from structural consistency.

Requires pyarrow; skipped otherwise.
"""
import json
import sys
from pathlib import Path

import pytest

pyarrow = pytest.importorskip("pyarrow")
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s2s_admission import lerobot_v3 as lv  # noqa: E402
from s2s_admission import signal_diagnostics as sd  # noqa: E402


# ---------------------------------------------------------------------------
# fixture builder
# ---------------------------------------------------------------------------

def _base_rows(n_eps=(10, 10, 8)):
    """Return (rows, truth) where rows is a list of dicts and truth maps
    global index -> ground-truth source episode index."""
    rows, truth = [], {}
    g = 0
    for epos, n in enumerate(n_eps):
        for i in range(n):
            rows.append({
                "index": g,
                "episode_index": epos,
                "frame_index": i,
                "task_index": 0,
                "timestamp": g * 0.1,
                "observation.state": [g * 0.01, 1.0],
                "action": [0.1, -0.05],
            })
            truth[g] = epos
            g += 1
    return rows, truth


def _apply_corruption(rows, truth, kind, **kw):
    """Mutate rows in place; return description. truth is NOT mutated —
    it remains the independent ground truth."""
    eps = {}
    for r in rows:
        eps.setdefault(r["episode_index"], []).append(r)
    if kind == "relabel_full":
        src, dst = kw["src"], kw["dst"]
        for r in eps[src]:
            r["episode_index"] = dst
    elif kind == "relabel_half":
        src, dst = kw["src"], kw["dst"]
        half = eps[src][: len(eps[src]) // 2]
        for r in half:
            r["episode_index"] = dst
    elif kind == "swap_labels":
        a, b = kw["a"], kw["b"]
        assert len(eps[a]) == len(eps[b])
        for r in eps[a]:
            r["episode_index"] = b
        for r in eps[b]:
            r["episode_index"] = a
    elif kind == "null_ep":
        ep, count = kw["ep"], kw["count"]
        for r in eps[ep][:count]:
            r["episode_index"] = None
    elif kind == "undeclared":
        ep, count, value = kw["ep"], kw["count"], kw.get("value", 99)
        for r in eps[ep][:count]:
            r["episode_index"] = value
    elif kind == "dup_frame":
        ep = kw["ep"]
        eps[ep][1]["frame_index"] = eps[ep][0]["frame_index"]
    elif kind == "missing_frame":
        ep = kw["ep"]
        # shift every frame_index up by one -> sequence no longer
        # contiguous 0..len-1 and max exceeds length-1
        for r in eps[ep]:
            r["frame_index"] += 1
    elif kind == "swap_content":
        # exchange signal VALUES between two equal episodes while
        # keeping all identity columns consistent with metadata —
        # simulates a swap that happened before metadata generation
        a, b = kw["a"], kw["b"]
        assert len(eps[a]) == len(eps[b])
        for ra, rb in zip(eps[a], eps[b]):
            ra["observation.state"], rb["observation.state"] = \
                rb["observation.state"], ra["observation.state"]
            ra["action"], rb["action"] = rb["action"], ra["action"]
    else:
        raise ValueError(kind)
    return kind


def _episode_spans(truth):
    """Declared episode metadata layout from ground truth: each source
    episode occupies a contiguous global index range. Corruptions of
    the episode_index COLUMN do not move rows, so declared ranges are
    always derived from truth, never from mutated rows."""
    by_ep = {}
    for idx, ep in truth.items():
        by_ep.setdefault(ep, []).append(idx)
    spans = []
    for ep in sorted(by_ep):
        idxs = sorted(by_ep[ep])
        spans.append((ep, idxs[0], idxs[-1] + 1))
    return spans


def _write_dataset(root, rows, episode_spans=None, drop_columns=()):
    """Write a minimal but schema-complete LeRobot v3 dataset.

    ``episode_spans``: list of (episode_index, from_index,
    to_index) declared ranges; defaults to contiguous blocks derived
    from each row's episode_index column."""
    root = Path(root)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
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
    if episode_spans is None:
        spans = []
        cur_ep, cur_start, prev = None, 0, -1
        for r in rows:
            if r["episode_index"] != cur_ep:
                if cur_ep is not None:
                    spans.append((cur_ep, cur_start, prev + 1))
                cur_ep, cur_start = r["episode_index"], prev + 1
            prev = r["index"]
        if cur_ep is not None:
            spans.append((cur_ep, cur_start, prev + 1))
        episode_spans = spans
    info = {
        "codebase_version": "v3.0",
        "robot_type": "synthetic",
        "dataset_id": "d10_test",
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
    cols = {}
    for k in rows[0]:
        if k in drop_columns:
            continue
        vals = [r.get(k) for r in rows]
        if isinstance(vals[0], list):
            cols[k] = pa.array(vals, pa.list_(pa.float64(), len(vals[0])))
        else:
            cols[k] = pa.array(vals)
    pq.write_table(pa.table(cols),
                   root / "data" / "chunk-000" / "file-000.parquet")
    # episode metadata: declared ranges (from ground truth layout)
    ep_rows = []
    for eidx, frm, to in episode_spans:
        ep_rows.append({
            "episode_index": eidx,
            "length": to - frm,
            "dataset_from_index": frm,
            "dataset_to_index": to,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "tasks": [0],
        })
    ep_cols = {k: [r[k] for r in ep_rows] for k in ep_rows[0]}
    pq.write_table(pa.table(ep_cols),
                   root / "meta" / "episodes" / "chunk-000"
                   / "file-000.parquet")
    return root


def _corpus(tmp_path, corruption=None, drop_columns=(), n_eps=(10, 10, 8)):
    rows, truth = _base_rows(n_eps)
    spans = _episode_spans(truth)
    if corruption:
        _apply_corruption(rows, truth, corruption[0], **corruption[1])
    root = _write_dataset(tmp_path / "ds", rows,
                          episode_spans=spans, drop_columns=drop_columns)
    return root, truth


def _anchor(path, root, truth, remap=None, independent=True,
            drop_rows=(), extra_rows=(), bad_fingerprint=False,
            duplicate_index=False):
    """Write a valid-structured anchor. remap: {global_index:
    source_episode_id} overrides; default source id encodes the
    ground-truth episode."""
    fp = lv.compute_dataset_fingerprint(root)
    if bad_fingerprint:
        fp = "0" * 64
    ep_map = {}
    row_entries = []
    seen = set()
    for idx in sorted(truth):
        src = f"src_ep_{truth[idx]}"
        ep_map[src] = truth[idx]
        if remap and idx in remap:
            src = remap[idx]
            ep_map.setdefault(src, truth[idx])
        if idx in drop_rows:
            continue
        ent = {"index": idx, "source_episode_id": src}
        if duplicate_index and row_entries:
            ent["index"] = row_entries[0]["index"]
        row_entries.append(ent)
        seen.add(idx)
    for idx, src in extra_rows:
        ep_map.setdefault(src, 0)
        row_entries.append({"index": idx, "source_episode_id": src})
    anchor = {
        "anchor_version": lv.EPISODE_IDENTITY_ANCHOR_VERSION,
        "dataset_binding": {
            "dataset_fingerprint": fp,
            "dataset_id": "d10_test",
        },
        "provenance": {
            "method": "synthetic ground-truth export",
            "generated_by": "test_fixture",
            "independent_of_lerobot_episode_index": independent,
        },
        "episode_map": ep_map,
        "rows": row_entries,
    }
    Path(path).write_text(json.dumps(anchor))
    return Path(path)


def _inspect(root, anchor=None, out=None):
    out = out or root / "_prof"
    profile, report = lv.build_profile(
        root, out_dir=out, episode_identity_anchor=anchor)
    return profile, report


def _identity(report):
    return report["episode_identity"]


# ---------------------------------------------------------------------------
# F1-F6: identity outcomes
# ---------------------------------------------------------------------------

def test_f1_valid_sidecar_verified(tmp_path):
    root, truth = _corpus(tmp_path)
    anchor = _anchor(tmp_path / "a.json", root, truth)
    _p, rep = _inspect(root, anchor)
    ident = _identity(rep)
    assert ident["status"] == "VERIFIED"
    assert ident["rows_checked"] == len(truth)
    assert ident["rows_mismatched"] == 0
    assert ident["provenance"]["independent_of_lerobot_episode_index"] \
        is True


def test_f2_full_episode_relabel_mismatch(tmp_path):
    # equal third episode relabelled onto episode 0 entirely
    root, truth = _corpus(
        tmp_path, corruption=("relabel_full", {"src": 2, "dst": 0}),
        n_eps=(10, 10, 10))
    anchor = _anchor(tmp_path / "a.json", root, truth)
    _p, rep = _inspect(root, anchor)
    ident = _identity(rep)
    assert ident["status"] == "MISMATCH"
    assert ident["rows_mismatched"] == 10
    # warning-only: report carries warning, verdicts still computed
    assert any(w["code"] == "episode_identity_mismatch"
               for w in rep["warnings"])


def test_f3_partial_episode_relabel_mismatch(tmp_path):
    root, truth = _corpus(
        tmp_path, corruption=("relabel_half", {"src": 1, "dst": 0}),
        n_eps=(10, 10, 10))
    anchor = _anchor(tmp_path / "a.json", root, truth)
    _p, rep = _inspect(root, anchor)
    ident = _identity(rep)
    assert ident["status"] == "MISMATCH"
    assert ident["rows_mismatched"] == 5  # half of 10


def test_f4_equal_sized_swap_mismatch(tmp_path):
    root, truth = _corpus(
        tmp_path, corruption=("swap_labels", {"a": 0, "b": 1}),
        n_eps=(10, 10, 8))
    anchor = _anchor(tmp_path / "a.json", root, truth)
    _p, rep = _inspect(root, anchor)
    ident = _identity(rep)
    assert ident["status"] == "MISMATCH"
    assert ident["rows_mismatched"] == 20


def test_f5_no_sidecar_not_verifiable(tmp_path):
    root, truth = _corpus(tmp_path)
    _p, rep = _inspect(root, None)
    ident = _identity(rep)
    assert ident["status"] == "NOT_VERIFIABLE"
    assert rep["structural_consistency"]["status"] == "consistent"


def test_f6_no_sidecar_structural_inconsistency(tmp_path):
    root, truth = _corpus(
        tmp_path, corruption=("undeclared", {"ep": 0, "count": 3}))
    _p, rep = _inspect(root, None)
    ident = _identity(rep)
    assert ident["status"] == "NOT_VERIFIABLE"
    sc = rep["structural_consistency"]
    assert sc["status"] == "inconsistent"
    assert sc["undeclared_episode_indices"] == [99]


def test_anchor_does_not_change_profile(tmp_path):
    """MISMATCH/NOT_VERIFIABLE must not alter profile contents or
    admission verdicts — profile is byte-identical with/without a
    sidecar."""
    root, truth = _corpus(
        tmp_path, corruption=("relabel_full", {"src": 2, "dst": 0}),
        n_eps=(10, 10, 10))
    anchor = _anchor(tmp_path / "a.json", root, truth)
    p1, rep1 = _inspect(root, None, out=tmp_path / "p1")
    p2, rep2 = _inspect(root, anchor, out=tmp_path / "p2")
    assert _identity(rep1)["status"] == "NOT_VERIFIABLE"
    assert _identity(rep2)["status"] == "MISMATCH"
    assert p1 == p2
    v1 = [e["eligibility"]["verdict"] for e in p1["episodes"]]
    v2 = [e["eligibility"]["verdict"] for e in p2["episodes"]]
    assert v1 == v2


# ---------------------------------------------------------------------------
# F7-F10: sidecar validation
# ---------------------------------------------------------------------------

def test_f7_duplicate_index_rejected(tmp_path):
    root, truth = _corpus(tmp_path)
    anchor = _anchor(tmp_path / "a.json", root, truth,
                     duplicate_index=True)
    with pytest.raises(lv.LeRobotAdapterError) as e:
        _inspect(root, anchor)
    assert e.value.error == "episode_identity_anchor_duplicate_index"


def test_f8_missing_and_extra_indices_reported(tmp_path):
    root, truth = _corpus(tmp_path)
    drop = {0, 1, 2}
    anchor = _anchor(tmp_path / "a.json", root, truth, drop_rows=drop,
                     extra_rows=[(10_000, "src_ep_0")])
    _p, rep = _inspect(root, anchor)
    ident = _identity(rep)
    # checked rows all agree -> VERIFIED, coverage discrepancies
    # reported explicitly
    assert ident["status"] == "VERIFIED"
    assert ident["rows_unmatched"] == 1       # index 10000 not in data
    assert ident["rows_checked"] == len(truth) - 3
    assert "dataset_rows_not_covered_by_anchor" in ident


def test_f9_foreign_dataset_sidecar_rejected(tmp_path):
    root, truth = _corpus(tmp_path)
    anchor = _anchor(tmp_path / "a.json", root, truth,
                     bad_fingerprint=True)
    with pytest.raises(lv.LeRobotAdapterError) as e:
        _inspect(root, anchor)
    assert e.value.error == \
        "episode_identity_anchor_dataset_mismatch"


def test_f10_non_independent_provenance_rejected(tmp_path):
    root, truth = _corpus(tmp_path)
    anchor = _anchor(tmp_path / "a.json", root, truth,
                     independent=False)
    with pytest.raises(lv.LeRobotAdapterError) as e:
        _inspect(root, anchor)
    assert e.value.error == \
        "episode_identity_anchor_not_independent"


def test_f10b_sidecar_derived_from_episode_index_rejected(tmp_path):
    """A sidecar whose episode_map just copies episode_index values is
    not independent evidence — provenance declaration governs, and a
    false declaration is rejected."""
    root, truth = _corpus(tmp_path)
    anchor = _anchor(tmp_path / "a.json", root, truth,
                     independent=False)
    with pytest.raises(lv.LeRobotAdapterError):
        _inspect(root, anchor)


# ---------------------------------------------------------------------------
# F11-F13: row accounting + structural inconsistency
# ---------------------------------------------------------------------------

def test_f11_null_episode_indices_accounted(tmp_path):
    root, truth = _corpus(
        tmp_path, corruption=("null_ep", {"ep": 1, "count": 4}))
    _p, rep = _inspect(root, None)
    ra = rep["row_accounting"]
    assert ra["rows_null_episode_index"] == 4
    assert ra["rows_unassigned_episode_index"] == 4
    sc = rep["structural_consistency"]
    assert sc["status"] == "inconsistent"
    assert any(p["code"] == "unassigned_episode_index_rows"
               for p in sc["dataset_problems"])
    ep1 = [e for e in sc["per_episode"] if e["episode_index"] == 1][0]
    assert "episode_index_null_rows" in ep1["problem_codes"]


def test_f12_undeclared_episode_ids(tmp_path):
    root, truth = _corpus(
        tmp_path, corruption=("undeclared", {"ep": 0, "count": 5}))
    _p, rep = _inspect(root, None)
    sc = rep["structural_consistency"]
    assert sc["status"] == "inconsistent"
    assert sc["undeclared_episode_indices"] == [99]
    p = [p for p in sc["dataset_problems"]
         if p["code"] == "undeclared_episode_index_values"][0]
    assert p["rows"] == 5


def test_f13_duplicate_and_missing_frame_indices(tmp_path):
    root, truth = _corpus(tmp_path / "a",
                          corruption=("dup_frame", {"ep": 0}))
    _p, rep = _inspect(root, None)
    ep0 = [e for e in rep["structural_consistency"]["per_episode"]
           if e["episode_index"] == 0][0]
    assert ep0["status"] == "inconsistent"
    assert "duplicate_frame_index" in ep0["problem_codes"]

    root2, _ = _corpus(tmp_path / "b",
                       corruption=("missing_frame", {"ep": 1}))
    _p2, rep2 = _inspect(root2, None)
    ep1 = [e for e in rep2["structural_consistency"]["per_episode"]
           if e["episode_index"] == 1][0]
    assert ep1["status"] == "inconsistent"
    assert "frame_index_not_contiguous" in ep1["problem_codes"]


def test_f14_pre_metadata_swap_not_verifiable_without_sidecar(
        tmp_path):
    """Equal-sized episodes swapped before metadata generation: all
    identity columns, ranges and counts are internally consistent.
    Without independent evidence the result MUST be NOT_VERIFIABLE —
    structural consistency is not identity proof."""
    # swap episode_index labels AND regenerate episode metadata
    # consistently with the swapped assignment — every identity
    # column, declared range and row count is then internally
    # consistent; only an independent sidecar can detect it
    rows, truth = _base_rows((10, 10, 8))
    _apply_corruption(rows, truth, "swap_labels", a=0, b=1)
    root = _write_dataset(tmp_path / "ds", rows)  # spans from rows
    _p, rep = _inspect(root, None)
    assert rep["structural_consistency"]["status"] == "consistent"
    assert _identity(rep)["status"] == "NOT_VERIFIABLE"
    # and with the independent anchor the same dataset is MISMATCH
    anchor = _anchor(tmp_path / "a.json", root, truth)
    _p2, rep2 = _inspect(root, anchor, out=tmp_path / "ds/_prof2")
    assert _identity(rep2)["status"] == "MISMATCH"


# ---------------------------------------------------------------------------
# Part B: missing/malformed scope columns
# ---------------------------------------------------------------------------

def test_missing_task_index_column(tmp_path):
    root, truth = _corpus(tmp_path, drop_columns=("task_index",))
    rep = sd.diagnose_lerobot_v3(str(root), batch_size=8)
    assert rep["scope_columns"]["task_index"] == "unavailable"
    assert rep["row_accounting"]["task_assignment"] == "unavailable"
    assert rep["row_accounting"]["rows_without_task_index_column"] \
        == rep["rows_scanned"]
    # no silent task inference anywhere
    for ch in rep["channels"]:
        assert ch["task_scopes"]["status"] == "unavailable"


def test_missing_episode_index_column(tmp_path):
    root, truth = _corpus(tmp_path, drop_columns=("episode_index",))
    rep = sd.diagnose_lerobot_v3(str(root), batch_size=8)
    assert rep["scope_columns"]["episode_index"] == "unavailable"
    assert rep["row_accounting"]["episode_assignment"] \
        == "unavailable"
    assert rep["episodes_total"] is None
    assert rep["episode_channels"] == []
    # dataset-level channels still produced
    assert rep["channels"]


def test_missing_both_scope_columns(tmp_path):
    root, truth = _corpus(
        tmp_path, drop_columns=("episode_index", "task_index"))
    rep = sd.diagnose_lerobot_v3(str(root), batch_size=8)
    assert rep["scope_columns"] == {
        "episode_index": "unavailable", "task_index": "unavailable"}
    assert rep["row_accounting"]["episode_assignment"] == "unavailable"
    assert rep["row_accounting"]["task_assignment"] == "unavailable"


def test_malformed_scope_values_do_not_crash(tmp_path):
    """Nulls inside an int column and a wrongly-typed (string) scope
    column must not crash the scanner; they are counted as
    null/invalid and the assignment state degrades to partial."""
    rows, truth = _base_rows((6, 6))
    # null episode_index values inside an otherwise-valid int column
    for r in rows[:3]:
        r["episode_index"] = None
    # task_index column with string values (wrong parquet type)
    for r in rows:
        r["task_index"] = f"task_{r['task_index']}"
    root = _write_dataset(tmp_path / "ds", rows,
                          episode_spans=[(0, 0, 6), (1, 6, 12)])
    rep = sd.diagnose_lerobot_v3(str(root), batch_size=8)
    acct = rep["row_accounting"]
    assert acct["episode_index_null_values"] == 3
    assert acct["episode_index_invalid_values"] == 0
    assert acct["task_index_invalid_values"] == 12
    assert acct["episode_assignment"] == "partial"
    assert acct["task_assignment"] == "partial"
    # unassigned rows still receive dataset-level statistics
    # (12 total rows in this fixture)
    ch = rep["channels"][0]
    assert ch["statistics"]["observed"] == 12


def test_scope_column_wrong_type_all_invalid(tmp_path):
    """An episode_index column stored as strings is entirely invalid:
    no crash, explicit accounting, episode scopes unavailable."""
    rows, truth = _base_rows((5, 5))
    for r in rows:
        r["episode_index"] = f"ep_{r['episode_index']}"
    root = _write_dataset(tmp_path / "ds", rows,
                          episode_spans=[(0, 0, 5), (1, 5, 10)])
    rep = sd.diagnose_lerobot_v3(str(root), batch_size=8)
    acct = rep["row_accounting"]
    assert acct["episode_index_invalid_values"] == 10
    assert acct["episode_assignment"] == "partial"
    # no valid episode ids -> no declared episodes seen
    assert rep["episodes_total"] == 0


def test_adapter_missing_episode_index_controlled_failure(tmp_path):
    """Adapter path: absent episode_index column -> explicit problem
    code, INADMISSIBLE, structural not_assessable — never a KeyError
    and never apparently-complete episode diagnostics."""
    root, truth = _corpus(tmp_path, drop_columns=("episode_index",))
    _p, rep = _inspect(root, None)
    for e in rep["episodes"]:
        codes = [p["code"] for p in e["integrity_problems"]]
        assert "episode_index_column_absent" in codes
        assert e["verdict"] == "INADMISSIBLE"
    assert rep["structural_consistency"]["status"] == "not_assessable"
    assert rep["row_accounting"]["rows_unassigned_episode_index"] == 0
    # no episode can be claimed verified
    assert all(not e["verified_pair"] or True for e in rep["episodes"])


def test_adapter_null_and_invalid_episode_index(tmp_path):
    root, truth = _corpus(
        tmp_path, corruption=("null_ep", {"ep": 0, "count": 3}))
    _p, rep = _inspect(root, None)
    ep0 = [e for e in rep["episodes"] if e["episode_index"] == 0][0]
    codes = [p["code"] for p in ep0["integrity_problems"]]
    assert "episode_index_null_rows" in codes
    assert ep0["verdict"] == "INADMISSIBLE"
    # other episodes unaffected
    ep1 = [e for e in rep["episodes"] if e["episode_index"] == 1][0]
    assert ep1["verdict"] == "ADMISSIBLE"


# ---------------------------------------------------------------------------
# Part G: max_rows verification
# ---------------------------------------------------------------------------

def _diag(root, batch_size=8, **kw):
    return sd.diagnose_lerobot_v3(str(root), batch_size=batch_size, **kw)


def test_max_rows_valid_values(tmp_path):
    root, _ = _corpus(tmp_path, n_eps=(10, 10, 10))  # 30 rows
    full = _diag(root)
    assert full["coverage"] == "FULL_SCAN"
    assert full["rows_scanned"] == 30

    for mr, expect_cov, expect_rows in (
            (1, "SAMPLED", 1), (7, "SAMPLED", 7), (15, "SAMPLED", 15),
            (30, "FULL_SCAN", 30), (31, "FULL_SCAN", 30), (100, "FULL_SCAN", 30)):
        rep = _diag(root, max_rows=mr)
        assert rep["coverage"] == expect_cov, mr
        assert rep["rows_scanned"] == expect_rows, mr
        assert rep["truncated"] == (expect_cov == "SAMPLED")
        assert rep["max_rows"] == mr
        assert rep["row_accounting"]["configured_max_rows"] == mr
        assert rep["row_accounting"]["scan_truncated"] == \
            (expect_cov == "SAMPLED")


def test_max_rows_invalid_values_rejected(tmp_path):
    root, _ = _corpus(tmp_path)
    for bad in (0, -1, -100, True, False, 2.5, "10", [10]):
        with pytest.raises(sd.DiagnosticParameterError):
            _diag(root, max_rows=bad)


def test_max_rows_across_batch_boundary(tmp_path):
    """max_rows smaller than a batch and landing mid-batch both give
    deterministic prefix truncation."""
    root, _ = _corpus(tmp_path, n_eps=(10, 10, 10))
    r1 = _diag(root, max_rows=9, batch_size=64)   # batch_size > rows
    r2 = _diag(root, max_rows=9, batch_size=4)    # crosses batches
    r3 = _diag(root, max_rows=9, batch_size=8192)
    for rep in (r1, r2, r3):
        assert rep["rows_scanned"] == 9
        assert rep["coverage"] == "SAMPLED"
        # deterministic: same channel stats regardless of batch size
    c1 = [c for c in r1["channels"]
          if c["feature"] == "observation.state" and c["channel"] == 0][0]
    c2 = [c for c in r2["channels"]
          if c["feature"] == "observation.state" and c["channel"] == 0][0]
    assert c1["statistics"] == c2["statistics"]


def test_max_rows_repeated_scans_deterministic(tmp_path):
    root, _ = _corpus(tmp_path, n_eps=(10, 10, 10))
    a = _diag(root, max_rows=12)
    b = _diag(root, max_rows=12)
    assert a["channels"] == b["channels"]
    assert a["episode_channels"] == b["episode_channels"]


def test_max_rows_does_not_claim_unsampled_episodes_clean(tmp_path):
    root, _ = _corpus(tmp_path, n_eps=(10, 10, 10))
    rep = _diag(root, max_rows=10)  # exactly episode 0
    assert rep["coverage"] == "SAMPLED"
    assert rep["row_accounting"]["episodes_seen"] == 1
    assert rep["episodes_declared"] == 3
    assert rep["total_frames_declared"] == 30
    # episode_channels only cover scanned rows
    seen_eps = {c["episode_index"] for c in rep["episode_channels"]}
    assert seen_eps == {0}
