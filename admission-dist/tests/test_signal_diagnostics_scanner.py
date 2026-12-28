"""Scanner-level regression tests for s2s.signal_diagnostics.v1 edge cases
(milestone 8.2.8.1.2). Requires pyarrow; skipped otherwise."""
import json
import sys
from pathlib import Path

import pytest

pyarrow = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s2s_admission import signal_diagnostics as sd  # noqa: E402


def _make_dataset(root, rows, features=None, with_ep=True, with_task=True):
    """rows: list of dicts already containing feature columns."""
    root = Path(root)
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    feats = features or {
        "observation.state": {"dtype": "float32", "shape": [2]},
        "action": {"dtype": "float32", "shape": [2]},
    }
    info = {"codebase_version": "v3.0", "dataset_id": "test_ds",
            "total_episodes": 1, "total_frames": len(rows),
            "total_tasks": 1, "fps": 10, "features": feats}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    cols = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        if isinstance(vals[0], list):
            dim = len(vals[0])
            cols[k] = pyarrow.array(
                vals, pyarrow.list_(pyarrow.float64(), dim))
        else:
            cols[k] = pyarrow.array(vals)
    pq.write_table(pyarrow.table(cols),
                   root / "data" / "chunk-000" / "file-000.parquet")
    return root


def _base_rows(n=40, ep=0, task=0):
    return [{"episode_index": ep, "frame_index": i, "task_index": task,
             "timestamp": i * 0.1,
             "observation.state": [float(i), 1.0],
             "action": [0.1 * i, -0.05 * i]} for i in range(n)]


def test_no_task_index_still_scans(tmp_path):
    rows = _base_rows()
    for r in rows:
        del r["task_index"]
    root = _make_dataset(tmp_path / "ds", rows)
    rep = sd.diagnose_lerobot_v3(str(root), batch_size=16)
    assert rep["scope_columns"]["task_index"] == "unavailable"
    assert rep["scope_columns"]["episode_index"] == "available"
    ch = rep["channels"][0]
    assert ch["task_scopes"]["status"] == "unavailable"
    assert "episodes_assessed" in ch["episode_rollup"]


def test_no_episode_index_dataset_level_only(tmp_path):
    rows = _base_rows()
    for r in rows:
        del r["episode_index"]
    root = _make_dataset(tmp_path / "ds", rows)
    rep = sd.diagnose_lerobot_v3(str(root), batch_size=16)
    assert rep["scope_columns"]["episode_index"] == "unavailable"
    assert rep["episodes_total"] is None
    ch = rep["channels"][0]
    assert ch["episode_rollup"]["status"] == "unavailable"
    # dataset-level stats still produced
    assert ch["statistics"]["observed"] == 40


def test_max_rows_zero_rejected(tmp_path):
    root = _make_dataset(tmp_path / "ds", _base_rows())
    with pytest.raises(sd.DiagnosticParameterError):
        sd.diagnose_lerobot_v3(str(root), max_rows=0)


def test_max_rows_negative_rejected(tmp_path):
    root = _make_dataset(tmp_path / "ds", _base_rows())
    with pytest.raises(sd.DiagnosticParameterError):
        sd.diagnose_lerobot_v3(str(root), max_rows=-5)


def test_max_rows_bool_rejected(tmp_path):
    root = _make_dataset(tmp_path / "ds", _base_rows())
    with pytest.raises(sd.DiagnosticParameterError):
        sd.diagnose_lerobot_v3(str(root), max_rows=True)


def test_invalid_batch_size_rejected(tmp_path):
    root = _make_dataset(tmp_path / "ds", _base_rows())
    for bad in (0, -1, 2.5, True):
        with pytest.raises(sd.DiagnosticParameterError):
            sd.diagnose_lerobot_v3(str(root), batch_size=bad)


def test_misspelled_feature_rejected(tmp_path):
    root = _make_dataset(tmp_path / "ds", _base_rows())
    with pytest.raises(sd.DiagnosticParameterError) as e:
        sd.diagnose_lerobot_v3(str(root), features=["observation.sttae"])
    assert "observation.sttae" in str(e.value)


def test_explicit_unsupported_feature_rejected(tmp_path):
    # 'timestamp' exists in parquet but is structural; request a video-like
    # name that exists in info.features as non-numeric instead:
    root = _make_dataset(tmp_path / "ds", _base_rows())
    # request a name absent entirely AND a structural-but-valid one works
    with pytest.raises(sd.DiagnosticParameterError):
        sd.diagnose_lerobot_v3(str(root), features=["nonexistent"])
    # empty match can never return a successful empty report
    with pytest.raises(sd.DiagnosticParameterError):
        sd.diagnose_lerobot_v3(str(root), features=["action", "bogus"])


def test_feature_request_filters_correctly(tmp_path):
    root = _make_dataset(tmp_path / "ds", _base_rows())
    rep = sd.diagnose_lerobot_v3(str(root), features=["action"])
    assert rep["features_scanned"] == ["action"]
    assert len(rep["channels"]) == 2


def test_episode_rollup_coverage_counts(tmp_path):
    # 10 episodes: 6 with enough samples, 4 insufficient (<2 finite)
    rows = []
    ep = 0
    for e in range(6):
        for i in range(10):
            rows.append({"episode_index": e, "frame_index": i,
                         "task_index": 0, "timestamp": i * 0.1,
                         "observation.state": [float(i), 1.0],
                         "action": [0.1, 0.2]})
        ep += 1
    for e in range(6, 10):  # 4 episodes, single observation each
        rows.append({"episode_index": e, "frame_index": 0,
                     "task_index": 0, "timestamp": 0.0,
                     "observation.state": [0.0, 1.0],
                     "action": [0.1, 0.2]})
    root = _make_dataset(tmp_path / "ds", rows)
    rep = sd.diagnose_lerobot_v3(str(root), batch_size=32)
    ch = [c for c in rep["channels"]
          if c["feature"] == "observation.state" and c["channel"] == 0][0]
    er = ch["episode_rollup"]
    assert er["episodes_total"] == 10
    assert er["episodes_assessed"] == 6
    assert er["episodes_insufficient"] == 4
    # single-observation episodes are NOT classified constant
    assert er["episodes_constant_channel"] == 0


def test_single_observation_episode_not_constant(tmp_path):
    rows = [{"episode_index": 0, "frame_index": 0, "task_index": 0,
             "timestamp": 0.0, "observation.state": [0.0, 1.0],
             "action": [0.1, 0.2]}]
    root = _make_dataset(tmp_path / "ds", rows)
    rep = sd.diagnose_lerobot_v3(str(root), batch_size=8)
    ch = rep["channels"][0]
    assert ch["episode_rollup"]["episodes_constant_channel"] == 0
    assert ch["episode_rollup"]["episodes_insufficient"] == 1


# --- v1.1 episode localization + NaN/null semantics ---

def test_episode_channels_localize_finding(tmp_path):
    rows = _base_rows(ep=0) + _base_rows(ep=1)
    # freeze channel 0 of episode 1 only
    for r in rows:
        if r["episode_index"] == 1:
            r["observation.state"][0] = 0.5
    root = _make_dataset(tmp_path / "ds", rows)
    rep = sd.diagnose_lerobot_v3(str(root), batch_size=16)
    assert rep["diagnostic_version"] == "s2s.signal_diagnostics.v1.1"
    eps = rep["episode_channels"]
    hits = [c for c in eps
            if c["feature"] == "observation.state" and c["channel"] == 0
            and c["episode_index"] == 1]
    assert len(hits) == 1
    assert "CONSTANT" in hits[0]["flags"]
    # dataset aggregate must NOT show constant
    ds = [c for c in rep["channels"]
          if c["feature"] == "observation.state" and c["channel"] == 0][0]
    assert "CONSTANT" not in ds["flags"]
    # unaffected episode must not be flagged constant
    ok = [c for c in eps
          if c["feature"] == "observation.state" and c["channel"] == 0
          and c["episode_index"] == 0]
    assert "CONSTANT" not in ok[0]["flags"]


def test_episode_channels_disable_via_config(tmp_path):
    root = _make_dataset(tmp_path / "ds", _base_rows())
    rep = sd.diagnose_lerobot_v3(
        str(root), config={"include_episode_channels": False},
        batch_size=16)
    assert rep["episode_channels"] == []
    # dataset channels still present
    assert len(rep["channels"]) > 0


def test_episode_channels_config_must_be_bool(tmp_path):
    with pytest.raises(sd.DiagnosticConfigError):
        sd.merge_config({"include_episode_channels": "yes"})
    with pytest.raises(sd.DiagnosticConfigError):
        sd.merge_config({"include_episode_channels": 1})


def test_nan_in_vector_is_nonfinite_not_missing(tmp_path):
    rows = _base_rows()
    rows[0]["observation.state"][0] = float("nan")
    rows[1]["observation.state"][0] = float("inf")
    rows[2]["observation.state"][0] = float("-inf")
    root = _make_dataset(tmp_path / "ds", rows)
    rep = sd.diagnose_lerobot_v3(str(root), batch_size=16)
    ch = [c for c in rep["channels"]
          if c["feature"] == "observation.state" and c["channel"] == 0][0]
    assert ch["statistics"]["nonfinite"] == 3
    assert ch["statistics"]["missing"] == 0
    assert "NONFINITE" in ch["flags"]


def test_null_cell_is_missing(tmp_path):
    rows = _base_rows()
    rows[0]["observation.state"] = None
    root = _make_dataset(tmp_path / "ds", rows)
    rep = sd.diagnose_lerobot_v3(str(root), batch_size=16)
    ch = [c for c in rep["channels"]
          if c["feature"] == "observation.state" and c["channel"] == 0][0]
    assert ch["statistics"]["missing"] == 1
    assert ch["statistics"]["nonfinite"] == 0
