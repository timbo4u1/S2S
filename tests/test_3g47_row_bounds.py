"""7A.1 consumer remediation tests — row_bounds_state contract fix.

Root cause: producer (3g.2.selection.v3.2.2) emits
row_bounds_state in {absent,null,partial,present,invalid}; the
3g.4.3+ strict gate demanded literal "valid", which no producer
ever emits. consumer_3g4_7 accepts the producer's validated
"present" state while keeping every other fail-closed check.

Part 1: gate unit tests on synthetic coverage dicts.
Part 2: end-to-end retrieval on the real frozen 3G.4.6 package —
verdict enforcement, acknowledgement, row correctness, and
proof the original consumer still denies.
"""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments/cross_embodiment/"
                      "milestone_3g/milestone_3g4"))

from consumer_3g4_7 import (  # noqa: E402
    FoundationPackageRowBoundsFix, open_rowbounds_fixed,
    CONSUMER_REVISION)
from consumer import FoundationPackage, RestrictionError  # noqa: E402

M3G4 = REPO / "experiments/cross_embodiment/milestone_3g" / \
    "milestone_3g4"
PKG46 = M3G4 / "s2s_foundation_package_3g4_6"
SRC = Path("/Users/timbo/S2S_data/pamap2")
UC = "human_activity_learning"

VALID_PRODUCER_COV = {
    "coverage_basis": "sample_count_and_row_span",
    "coverage_ok": True,
    "row_bounds_state": "present",
    "row_bounds_valid": True,
    "row_index_basis": "parsed_row_index",
    "row_index_basis_valid": True,
}


def _gate(cov):
    return FoundationPackageRowBoundsFix.\
        _coverage_retrieval_gate_strict(cov)


# ---------------- Part 1: gate unit tests ----------------

def test_gate_accepts_producer_present_state():
    assert _gate(dict(VALID_PRODUCER_COV)) is None


def test_gate_accepts_valid_state_forward_compat():
    cov = dict(VALID_PRODUCER_COV, row_bounds_state="valid")
    assert _gate(cov) is None


@pytest.mark.parametrize("state", ["absent", "null", "partial",
                                   "invalid", "missing", None, ""])
def test_gate_denies_non_validated_states(state):
    cov = dict(VALID_PRODUCER_COV, row_bounds_state=state)
    err = _gate(cov)
    assert err is not None
    assert err["error_code"] == "ROW_BOUNDS_UNAVAILABLE"


@pytest.mark.parametrize("field,val", [
    ("coverage_ok", False), ("coverage_ok", None),
    ("row_bounds_valid", False), ("row_bounds_valid", None),
    ("row_index_basis_valid", False),
    ("row_index_basis_valid", None),
])
def test_gate_denies_non_literal_true_flags(field, val):
    cov = dict(VALID_PRODUCER_COV)
    cov[field] = val
    assert _gate(cov) is not None


def test_gate_denies_sample_count_only():
    cov = dict(VALID_PRODUCER_COV,
               coverage_basis="sample_count_only")
    assert _gate(cov)["error_code"] == "ROW_SPAN_UNAVAILABLE"


def test_gate_denies_invalid_basis():
    cov = dict(VALID_PRODUCER_COV, coverage_basis="invalid")
    assert _gate(cov)["error_code"] == "COVERAGE_INVALID"


def test_gate_denies_missing_basis():
    cov = dict(VALID_PRODUCER_COV)
    cov.pop("coverage_basis")
    assert _gate(cov)["error_code"] == "COVERAGE_BASIS_MISSING"


def test_gate_denies_unknown_basis():
    cov = dict(VALID_PRODUCER_COV, coverage_basis="future_basis")
    assert _gate(cov)["error_code"] == "COVERAGE_BASIS_UNKNOWN"


def test_gate_denies_wrong_row_index_basis():
    cov = dict(VALID_PRODUCER_COV,
               row_index_basis="source_row_index")
    assert _gate(cov)["error_code"] == \
        "ROW_INDEX_BASIS_UNSUPPORTED"


# ---------------- Part 2: end-to-end on real 3G.4.6 -------------

# verified record keys (passport_record_index_v2)
RK_COND_HAND = "sid:v1:cGFtYXAyOnN1YmplY3QxMDI6aGFuZDp3MDAwMjI="
RK_COND_CHEST = "sid:v1:cGFtYXAyOnN1YmplY3QxMDI6Y2hlc3Q6dzAwMDIy"
RK_COND_ANKLE = "sid:v1:cGFtYXAyOnN1YmplY3QxMDI6YW5rbGU6dzAwMDIy"
RK_INADM = "sid:v1:cGFtYXAyOnN1YmplY3QxMDE6aGFuZDp3MDAwMjA="
RK_BLOCKED = "sid:v1:cGFtYXAyOnN1YmplY3QxMDM6aGFuZDp3MDAwMjA="


@pytest.fixture(scope="module")
def pkgfix():
    return open_rowbounds_fixed(PKG46)


@pytest.fixture(scope="module")
def pkgold():
    return FoundationPackage.open(PKG46)


def test_revision_marker():
    assert CONSUMER_REVISION == "3g.4.7-rowbounds-fix"


def test_conditional_retrieval_returns_exact_rows(pkgfix):
    r = pkgfix.retrieve_record(
        RK_COND_HAND, UC, source_dirs=[SRC],
        acknowledge_conditional=True)
    assert r.get("status") != "RETRIEVAL_ERROR"
    assert r["sample_count"] == 256
    assert r["completeness"] == "COMPLETE"
    assert r["package_integrity"] == "VERIFIED"
    ts = [row["timestamp_s"] for row in r["samples"]]
    assert all(b > a for a, b in zip(ts, ts[1:]))
    assert r["parsed_row_end_exclusive"] - \
        r["parsed_row_start"] == 256
    assert r["source_sha256"]


def test_all_three_devices_retrieve(pkgfix):
    for rk in (RK_COND_HAND, RK_COND_CHEST, RK_COND_ANKLE):
        r = pkgfix.retrieve_record(
            rk, UC, source_dirs=[SRC],
            acknowledge_conditional=True)
        assert r.get("sample_count") == 256, rk


def test_conditional_requires_acknowledgement(pkgfix):
    with pytest.raises(RestrictionError):
        pkgfix.retrieve_record(RK_COND_HAND, UC,
                               source_dirs=[SRC])


def test_inadmissible_denied(pkgfix):
    with pytest.raises(RestrictionError):
        pkgfix.retrieve_record(
            RK_INADM, UC, source_dirs=[SRC],
            acknowledge_conditional=True)


def test_blocked_denied(pkgfix):
    with pytest.raises(RestrictionError):
        pkgfix.retrieve_record(
            RK_BLOCKED, UC, source_dirs=[SRC],
            acknowledge_conditional=True)


def test_original_consumer_still_denies(pkgold):
    """Dispatch preservation: the frozen consumer's behavior is
    unchanged — same record still fails the old strict gate."""
    r = pkgold.retrieve_record(
        RK_COND_HAND, UC, source_dirs=[SRC],
        acknowledge_conditional=True)
    assert r.get("status") == "RETRIEVAL_ERROR"
    assert r.get("error_code") == "ROW_BOUNDS_UNAVAILABLE"


def test_training_record_authorized_and_retrieved(pkgfix):
    r = pkgfix.retrieve_training_record(
        RK_COND_HAND, UC, "temporal_window",
        source_dirs=[SRC], acknowledge_conditional=True)
    assert r.get("status") != "RETRIEVAL_ERROR"
    assert r.get("retrieval_class") == "training_authorized"
    assert r.get("sample_count") == 256


def test_training_record_denied_for_inadmissible(pkgfix):
    r = pkgfix.retrieve_training_record(
        RK_INADM, UC, "temporal_window",
        source_dirs=[SRC], acknowledge_conditional=True)
    assert r.get("status") == "RETRIEVAL_ERROR"


# -------- 7A.2: source-identity failure modes (fail-closed) ------

def test_source_unavailable_denied(pkgfix, tmp_path):
    """Empty source dir -> typed SOURCE_UNAVAILABLE, not a crash."""
    r = pkgfix.retrieve_record(
        RK_COND_HAND, UC, source_dirs=[tmp_path],
        acknowledge_conditional=True)
    assert r.get("status") == "RETRIEVAL_ERROR"
    assert r.get("error_code") in ("SOURCE_UNAVAILABLE",
                                   "SOURCE_HASH_UNAVAILABLE")


def test_source_hash_mismatch_denied(pkgfix, tmp_path):
    """Corrupted source file -> SOURCE_HASH_MISMATCH before any
    row is returned. Copy subject102.dat and flip one byte."""
    src = SRC / "subject102.dat"
    dst = tmp_path / "subject102.dat"
    data = bytearray(src.read_bytes())
    data[len(data) // 2] ^= 0xFF
    dst.write_bytes(bytes(data))
    r = pkgfix.retrieve_record(
        RK_COND_HAND, UC, source_dirs=[tmp_path],
        acknowledge_conditional=True)
    assert r.get("status") == "RETRIEVAL_ERROR"
    # retrieval-level code is SOURCE_UNAVAILABLE; the pointer
    # diagnostic carries the precise reason
    assert r.get("error_code") == "SOURCE_UNAVAILABLE"
    assert (r.get("detail") or {}).get("pointer_status") == \
        "SOURCE_HASH_MISMATCH"


def test_no_source_dirs_denied(pkgfix):
    r = pkgfix.retrieve_record(
        RK_COND_HAND, UC, acknowledge_conditional=True)
    assert r.get("status") == "RETRIEVAL_ERROR"
    assert r.get("error_code") in ("SOURCE_UNAVAILABLE",
                                   "SOURCE_HASH_UNAVAILABLE")
