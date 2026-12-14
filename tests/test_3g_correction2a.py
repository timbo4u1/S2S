"""Audit Correction 2A — passport↔source provenance binding tests.

Verifies that ``runner3g3p4._enrich_passports_temporal`` derives
in-memory temporal evidence ONLY from the exact raw subject file
recorded in each passport's ``source`` block: artifact basename,
SHA-256, row counts and parsed-window bounds are all enforced, all
passports are validated before any enrichment, and any failure raises
``PassportProvenanceError`` instead of producing partially enriched
output. Synthetic fixtures only, except the final real-data regression.
"""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g import pamap2
from experiments.cross_embodiment.milestone_3g.milestone_3g3 import \
    runner3g3p4

N_COLS = pamap2.N_COLS
REAL_DATA_DIR = Path.home() / "S2S_data" / "pamap2"
REAL_PASSPORTS = (REPO / "experiments" / "cross_embodiment"
                  / "milestone_3g" / "outputs" / "v2"
                  / "passports_v2.jsonl.gz")


def _write_dat(path: Path, n_rows: int = 300, bad_at: int = None) -> Path:
    """Write a minimal strict-parseable PAMAP2-shaped .dat file.

    54 numeric fields per line; col0 timestamp (0.01 s steps), col1
    activity, col2 heart rate; remaining columns zero. ``bad_at``
    inserts one wrong-field-count line at that source ordinal."""
    lines = []
    for i in range(n_rows):
        if bad_at is not None and i == bad_at:
            lines.append(" ".join(["1.0"] * (N_COLS - 1)))
            continue
        vals = ["0.0"] * N_COLS
        vals[0] = f"{i * 0.01:.2f}"
        vals[1] = "4"
        vals[2] = "70"
        lines.append(" ".join(vals))
    path.write_text("\n".join(lines) + "\n")
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _subject_stats(path: Path):
    sd = pamap2.load_subject(path)
    return sd.n_rows_valid, sd.n_rows_dropped_malformed, \
        sd.n_source_rows, sd.sha256


def _passport(participant="subject101", artifact="subject101.dat",
              sha=None, n_valid=None, n_dropped=None,
              s=0, e=100, ns=None, basis=None,
              extra_source=None, extra_segment=None):
    """Minimal passport carrying the fields the provenance validator
    and the enrichment path read."""
    if ns is None:
        ns = e - s
    src = {"artifact": artifact,
           "artifact_path": "/anywhere/" + str(artifact),
           "sha256": sha,
           "n_rows_valid": n_valid,
           "n_rows_dropped_malformed": n_dropped}
    if extra_source:
        src.update(extra_source)
    seg = {"row_start": s, "row_end_exclusive": e, "n_samples": ns,
           "window_index": 0, "t_start_s": 0.0, "t_end_s": 1.0}
    if basis is not None:
        seg["row_index_basis"] = basis
    if extra_segment:
        seg.update(extra_segment)
    return {"scope": {"participant": participant, "dataset": "pamap2"},
            "source": src, "segment": seg,
            "dimensions": {"temporal_integrity": {"details": {}}}}


def _good_args(tmp_path):
    """(data_dir, passport) pair with fully matching provenance."""
    dat = _write_dat(tmp_path / "subject101.dat", n_rows=300)
    n_valid, n_drop, n_src, sha = _subject_stats(dat)
    p = _passport(sha=sha, n_valid=n_valid, n_dropped=n_drop)
    return tmp_path, p, dat


def _fail_fields(exc):
    return {f["field"] for fl in exc.value.failures
            for f in fl["failures"]}


# --- 1. correct provenance succeeds -------------------------------------

def test_matching_provenance_enriches(tmp_path):
    data_dir, p, dat = _good_args(tmp_path)
    out, sources = runner3g3p4._enrich_passports_temporal(
        [p], data_dir=data_dir)
    assert len(out) == 1 and len(sources) == 1
    seg = out[0]["segment"]
    assert seg["row_index_basis"] == "parsed_row_index"
    assert seg["source_row_index_basis"] == "source_row_index"
    assert seg["source_row_start"] == 0
    assert seg["source_row_end_inclusive"] == 99
    assert seg["consecutive_source_rows"] is True
    det = out[0]["dimensions"]["temporal_integrity"]["details"]
    assert det["window_temporal_assessment"] == \
        "full_interval_audit_phase2"
    # original passport untouched
    assert "source_row_start" not in p["segment"]
    # manifest identity record
    s = sources[0]
    assert s["participant"] == "subject101"
    assert s["artifact"] == "subject101.dat"
    assert s["sha256"] == _sha(dat)
    assert s["n_rows_valid"] == 300 and s["n_source_rows"] == 300
    assert "/" not in s["artifact"]  # basename only


# --- 2-8. source-block provenance rejections -----------------------------

def test_wrong_artifact_basename_rejected(tmp_path):
    data_dir, p, _ = _good_args(tmp_path)
    p["source"]["artifact"] = "subject999.dat"
    with pytest.raises(runner3g3p4.PassportProvenanceError) as exc:
        runner3g3p4._enrich_passports_temporal([p], data_dir=data_dir)
    assert "source.artifact" in _fail_fields(exc)
    assert exc.value.failures[0]["participant"] == "subject101"


def test_matching_name_wrong_sha_rejected(tmp_path):
    data_dir, p, _ = _good_args(tmp_path)
    p["source"]["sha256"] = "0" * 64  # valid hex, wrong content hash
    with pytest.raises(runner3g3p4.PassportProvenanceError) as exc:
        runner3g3p4._enrich_passports_temporal([p], data_dir=data_dir)
    assert "source.sha256" in _fail_fields(exc)


def test_missing_sha_rejected(tmp_path):
    data_dir, p, _ = _good_args(tmp_path)
    del p["source"]["sha256"]
    with pytest.raises(runner3g3p4.PassportProvenanceError) as exc:
        runner3g3p4._enrich_passports_temporal([p], data_dir=data_dir)
    assert "source.sha256" in _fail_fields(exc)


def test_malformed_sha_rejected(tmp_path):
    data_dir, p, _ = _good_args(tmp_path)
    for bad in ("not-a-sha", "f" * 63, "g" * 64, 12345, None):
        p["source"]["sha256"] = bad
        with pytest.raises(runner3g3p4.PassportProvenanceError):
            runner3g3p4._enrich_passports_temporal(
                [p], data_dir=data_dir)


def test_incorrect_n_rows_valid_rejected(tmp_path):
    data_dir, p, _ = _good_args(tmp_path)
    p["source"]["n_rows_valid"] = 299
    with pytest.raises(runner3g3p4.PassportProvenanceError) as exc:
        runner3g3p4._enrich_passports_temporal([p], data_dir=data_dir)
    assert "source.n_rows_valid" in _fail_fields(exc)


def test_incorrect_n_rows_dropped_rejected(tmp_path):
    data_dir, p, dat = _good_args(tmp_path)
    # rebuild file with one malformed row so passport must say 1
    _write_dat(tmp_path / "subject101.dat", n_rows=300, bad_at=5)
    n_valid, n_drop, n_src, sha = _subject_stats(dat)
    assert n_drop == 1
    p["source"].update(sha256=sha, n_rows_valid=n_valid,
                       n_rows_dropped_malformed=0)  # lie: claim 0
    with pytest.raises(runner3g3p4.PassportProvenanceError) as exc:
        runner3g3p4._enrich_passports_temporal([p], data_dir=data_dir)
    assert "source.n_rows_dropped_malformed" in _fail_fields(exc)


def test_n_source_rows_mismatch_rejected(tmp_path):
    data_dir, p, _ = _good_args(tmp_path)
    p["source"]["n_source_rows"] = 301  # actual is 300
    with pytest.raises(runner3g3p4.PassportProvenanceError) as exc:
        runner3g3p4._enrich_passports_temporal([p], data_dir=data_dir)
    assert "source.n_source_rows" in _fail_fields(exc)


def test_correct_optional_n_source_rows_accepted(tmp_path):
    data_dir, p, _ = _good_args(tmp_path)
    p["source"]["n_source_rows"] = 300
    out, _ = runner3g3p4._enrich_passports_temporal(
        [p], data_dir=data_dir)
    assert len(out) == 1


# --- 9-10. subject-file-level rejections -------------------------------

def test_missing_participant_source_file_rejected(tmp_path):
    dat = _write_dat(tmp_path / "subject101.dat", n_rows=300)
    n_valid, n_drop, n_src, sha = _subject_stats(dat)
    p = _passport(participant="subject999", artifact="subject999.dat",
                  sha=sha, n_valid=n_valid, n_dropped=n_drop)
    with pytest.raises(runner3g3p4.PassportProvenanceError) as exc:
        runner3g3p4._enrich_passports_temporal([p], data_dir=tmp_path)
    assert "subject_file" in _fail_fields(exc)
    assert exc.value.failures[0]["participant"] == "subject999"


def test_duplicate_subject_id_rejected(tmp_path, monkeypatch):
    dat = _write_dat(tmp_path / "subject101.dat", n_rows=50)
    monkeypatch.setattr(pamap2, "subject_files",
                        lambda data_dir=None: [dat, dat])
    with pytest.raises(runner3g3p4.PassportProvenanceError) as exc:
        runner3g3p4._load_subjects_verified(data_dir=tmp_path)
    assert "subject_id" in _fail_fields(exc)


# --- 11-14. parsed-window bounds ----------------------------------------

def test_negative_row_start_rejected(tmp_path):
    data_dir, p, _ = _good_args(tmp_path)
    p["segment"]["row_start"] = -1
    p["segment"]["n_samples"] = 101
    with pytest.raises(runner3g3p4.PassportProvenanceError) as exc:
        runner3g3p4._enrich_passports_temporal([p], data_dir=data_dir)
    assert "segment.row_start" in _fail_fields(exc)


def test_row_end_beyond_valid_rejected(tmp_path):
    data_dir, p, _ = _good_args(tmp_path)
    p["segment"]["row_end_exclusive"] = 301  # file has 300 valid
    p["segment"]["n_samples"] = 301
    with pytest.raises(runner3g3p4.PassportProvenanceError) as exc:
        runner3g3p4._enrich_passports_temporal([p], data_dir=data_dir)
    assert "segment.row_end_exclusive" in _fail_fields(exc)


def test_inverted_window_rejected(tmp_path):
    data_dir, p, _ = _good_args(tmp_path)
    p["segment"]["row_start"], p["segment"]["row_end_exclusive"] = 100, 50
    p["segment"]["n_samples"] = -50
    with pytest.raises(runner3g3p4.PassportProvenanceError):
        runner3g3p4._enrich_passports_temporal([p], data_dir=data_dir)


def test_wrong_row_index_basis_rejected(tmp_path):
    data_dir, p, _ = _good_args(tmp_path)
    p["segment"]["row_index_basis"] = "source_row_index"
    with pytest.raises(runner3g3p4.PassportProvenanceError) as exc:
        runner3g3p4._enrich_passports_temporal([p], data_dir=data_dir)
    assert "segment.row_index_basis" in _fail_fields(exc)


def test_absent_row_index_basis_accepted_as_historical(tmp_path):
    # 3g.1/3g.2 passports predate the field; parsed-row basis is the
    # documented historical semantics.
    data_dir, p, _ = _good_args(tmp_path)
    assert "row_index_basis" not in p["segment"]
    out, _ = runner3g3p4._enrich_passports_temporal(
        [p], data_dir=data_dir)
    assert out[0]["segment"]["row_index_basis"] == "parsed_row_index"


def test_n_samples_mismatch_rejected(tmp_path):
    data_dir, p, _ = _good_args(tmp_path)
    p["segment"]["n_samples"] = 99  # span is 100
    with pytest.raises(runner3g3p4.PassportProvenanceError) as exc:
        runner3g3p4._enrich_passports_temporal([p], data_dir=data_dir)
    assert "segment.n_samples" in _fail_fields(exc)


# --- 15. malformed-row source mapping ------------------------------------

def test_dropped_row_inside_span_accounted(tmp_path):
    dat = _write_dat(tmp_path / "subject101.dat", n_rows=20,
                     bad_at=5)
    n_valid, n_drop, n_src, sha = _subject_stats(dat)
    assert (n_valid, n_drop, n_src) == (19, 1, 20)
    # parsed rows 0..9 -> source rows 0..4,6..10 (source 5 dropped)
    p = _passport(sha=sha, n_valid=n_valid, n_dropped=n_drop,
                  s=0, e=10)
    out, _ = runner3g3p4._enrich_passports_temporal(
        [p], data_dir=tmp_path)
    seg = out[0]["segment"]
    assert seg["source_row_start"] == 0
    assert seg["source_row_end_inclusive"] == 10
    assert seg["source_row_span"] == 11
    assert seg["dropped_rows_inside_span"] == 1
    assert seg["consecutive_source_rows"] is False


# --- 16. failure => no partial v4 outputs --------------------------------

def test_provenance_failure_publishes_no_outputs(tmp_path,
                                                 monkeypatch):
    (tmp_path / "data").mkdir()
    data_dir, p, _ = _good_args(tmp_path / "data")
    # corrupt provenance after fixture creation
    p["source"]["sha256"] = "f" * 64
    out_v2 = tmp_path / "v2"; out_v4 = tmp_path / "v4"
    out_v2.mkdir()
    with gzip.open(out_v2 / "passports_v2.jsonl.gz", "wt") as f:
        f.write(json.dumps(p) + "\n")
    monkeypatch.setattr(runner3g3p4, "OUT_V2", out_v2)
    monkeypatch.setattr(runner3g3p4, "OUT_V4", out_v4)
    with pytest.raises(runner3g3p4.PassportProvenanceError):
        runner3g3p4.run(data_dir=tmp_path / "data")
    produced = [x.name for x in out_v4.glob("*")] if out_v4.exists() \
        else []
    assert produced == []


# --- 17. all nine real PAMAP2 pairs pass ----------------------------------

@pytest.mark.skipif(not REAL_DATA_DIR.is_dir(),
                    reason="raw PAMAP2 dataset not present")
def test_all_real_passport_source_pairs_pass():
    passports = []
    with gzip.open(REAL_PASSPORTS, "rt") as f:
        for line in f:
            if line.strip():
                passports.append(json.loads(line))
    assert len(passports) == 31851
    out, sources = runner3g3p4._enrich_passports_temporal(passports)
    assert len(out) == len(passports)
    assert len(sources) == 9
    assert all(s["sha256"] and len(s["sha256"]) == 64
               for s in sources)
