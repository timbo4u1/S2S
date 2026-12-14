"""Audit Correction 3A.2 — strict selection input integrity (v3.2.1).

Verifies selection.py v3.2.1: strict row-bound validation, strict
valid-string segment IDs, and full-SHA-256 content-bound identity keys.
Synthetic fixtures only, except the final real-data v3.2-vs-v3.2.1
regression.
"""

import copy
import gzip
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g import selection, spec

UC_SINGLE = "inertial_movement_pretraining"
UC_BUNDLE = "human_activity_learning"

REAL_PASSPORTS = (REPO / "experiments" / "cross_embodiment"
                  / "milestone_3g" / "outputs" / "v2"
                  / "passports_v2.jsonl.gz")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _passport(sid="h", subj="subjA", dev="hand", stream="acc16g+gyro",
              widx=0, dataset="dsX", session="sess1",
              embodiment="human_wearable", dataset_version=None,
              n_samples=256, row_bounds=True,
              rs=None, re_=None, verdict="ADMISSIBLE",
              verdicts=None, scope_extra=None, omit=(),
              warning_dim=None, sid_present=True,
              segment_extra=None, segment_omit=()):
    dims = {d: {"status": "PASS", "details": {}}
            for d in ("provenance", "temporal_integrity",
                      "physical_validity", "semantic_observability",
                      "compositional_evidence")}
    dims["semantic_observability"]["details"] = {
        "activity_id": 4, "activity_name_mapped": "walking",
        "activity_purity": 1.0}
    if warning_dim:
        dims[warning_dim]["status"] = "WARNING"
    scope = {"dataset": dataset, "participant": subj,
             "session": session, "device": dev, "stream": stream,
             "placement": "wrist", "segment_kind": "window"}
    if dataset_version is not None:
        scope["dataset_version"] = dataset_version
    for k in omit:
        scope.pop(k, None)
    if scope_extra:
        scope.update(scope_extra)
    if rs is None:
        rs = widx * 256
    if re_ is None:
        re_ = rs + 256
    seg = {"window_index": widx, "n_samples": n_samples,
           "t_start_s": widx * 2.56, "t_end_s": widx * 2.56 + 2.55}
    if row_bounds:
        seg["row_start"] = rs
        seg["row_end_exclusive"] = re_
    if segment_extra:
        seg.update(segment_extra)
    for k in segment_omit:
        seg.pop(k, None)
    rec = {
        "passport_version": "3g.2.0",
        "scope": scope,
        "embodiment": ({"type": embodiment} if embodiment else {}),
        "segment": seg,
        "dimensions": dims,
        "use_case_verdicts": (
            {uc: {"verdict": v, "reason_codes": [],
                  "gating_dimensions": {}}
             for uc, v in verdicts.items()} if verdicts else
            {uc: {"verdict": verdict, "reason_codes": [],
                  "gating_dimensions": {}}
             for uc in spec.USE_CASES}),
        "continuity": {},
        "source": {"artifact": f"{subj}.dat", "sha256": "0" * 64},
    }
    if sid_present:
        rec["segment_id"] = sid
    return rec


def _bundle(subj="subjA", widx=0, devices=("hand", "chest", "ankle"),
            streams=None, **kw):
    ps = []
    for d in devices:
        st = (streams or {}).get(d, "acc16g+gyro")
        if isinstance(st, (list, tuple)):
            for s in st:
                ps.append(_passport(
                    f"pamap2:{subj}:{d}:{s}:w{widx:05d}",
                    subj=subj, dev=d, stream=s, widx=widx, **kw))
        else:
            ps.append(_passport(
                f"pamap2:{subj}:{d}:{st}:w{widx:05d}",
                subj=subj, dev=d, stream=st, widx=widx, **kw))
    return ps


def _all_verdicts(uc, v, default="ADMISSIBLE"):
    return {u: (v if u == uc else default) for u in spec.USE_CASES}


def _views(ps):
    return selection.bundle_views_v3_2_1(ps)


def _twv(ps):
    return selection.temporal_window_views_v3_2_1(ps)


def _dw(ps):
    return selection.build_corpus_views_v3_2_1(ps)


def _bundle_detail(views, uc=UC_SINGLE):
    v = views["views"][uc]
    assert v["n_bundles"] == 1
    bid = next(iter(v["bundle_members"]))
    return v, bid, v["bundle_members"][bid]


def _coverage(ps):
    return selection._sample_coverage_v3_2_1(ps)


def _meta(ps):
    return selection._passport_segment_meta_v3_2_1(ps)


# ===== A. strict row-bound validation =====

class TestStrictRowBounds:
    def test_both_bounds_absent_unavailable(self):
        cov = _coverage([_passport("h", row_bounds=False)])
        assert cov["row_bounds_state"] == "absent"
        assert cov["row_bounds"] == "unavailable"
        assert cov["row_bounds_valid"] is None
        assert cov["coverage_ok"] is True
        assert cov["problems"] == []

    def test_both_bounds_null_unavailable(self):
        cov = _coverage([_passport(
            "h", row_bounds=False,
            segment_extra={"row_start": None,
                           "row_end_exclusive": None})])
        assert cov["row_bounds_state"] == "null"
        assert cov["row_bounds"] == "unavailable"
        assert cov["row_bounds_valid"] is None
        assert cov["coverage_ok"] is True

    def test_only_row_start_present_invalid(self):
        cov = _coverage([_passport(
            "h", row_bounds=False,
            segment_extra={"row_start": 0})])
        assert cov["row_bounds_state"] == "partial"
        assert cov["coverage_ok"] is False
        assert "row_end_exclusive_missing" in cov["problems"]

    def test_only_row_end_present_invalid(self):
        cov = _coverage([_passport(
            "h", row_bounds=False,
            segment_extra={"row_end_exclusive": 256})])
        assert cov["row_bounds_state"] == "partial"
        assert cov["coverage_ok"] is False
        assert "row_start_missing" in cov["problems"]

    def test_negative_row_start_with_missing_end_invalid(self):
        cov = _coverage([_passport(
            "h", row_bounds=False,
            segment_extra={"row_start": -1})])
        assert cov["row_bounds_state"] == "partial"
        assert cov["coverage_ok"] is False

    def test_string_row_start_integer_end_invalid(self):
        cov = _coverage([_passport(
            "h", row_bounds=False,
            segment_extra={"row_start": "0",
                           "row_end_exclusive": 256})])
        assert cov["row_bounds_state"] == "invalid"
        assert cov["coverage_ok"] is False
        assert "row_bound_non_integer" in cov["problems"]

    def test_integer_start_string_end_invalid(self):
        cov = _coverage([_passport(
            "h", row_bounds=False,
            segment_extra={"row_start": 0,
                           "row_end_exclusive": "256"})])
        assert cov["row_bounds_state"] == "invalid"
        assert cov["coverage_ok"] is False
        assert "row_bound_non_integer" in cov["problems"]

    def test_boolean_boundary_invalid(self):
        for extra in ({"row_start": True, "row_end_exclusive": 256},
                      {"row_start": 0, "row_end_exclusive": False}):
            cov = _coverage([_passport("h", row_bounds=False,
                                       segment_extra=extra)])
            assert cov["row_bounds_state"] == "invalid"
            assert cov["coverage_ok"] is False
            assert "row_bound_non_integer" in cov["problems"]

    def test_float_boundary_invalid(self):
        cov = _coverage([_passport(
            "h", row_bounds=False,
            segment_extra={"row_start": 0.0,
                           "row_end_exclusive": 256.0})])
        assert cov["row_bounds_state"] == "invalid"
        assert cov["coverage_ok"] is False
        assert "row_bound_non_integer" in cov["problems"]

    def test_non_positive_span_invalid(self):
        cov = _coverage([_passport(
            "h", row_bounds=False,
            segment_extra={"row_start": 10,
                           "row_end_exclusive": 10})])
        assert cov["row_bounds_state"] == "present"
        assert cov["row_bounds_valid"] is False
        assert cov["coverage_ok"] is False
        assert "row_end_not_after_start" in cov["problems"]

    def test_sample_count_mismatch_invalid(self):
        cov = _coverage([_passport(
            "h", n_samples=255, rs=0, re_=256)])
        assert cov["row_bounds_state"] == "present"
        assert cov["row_bounds_valid"] is False
        assert cov["coverage_ok"] is False
        assert "n_samples_span_mismatch" in cov["problems"]

    def test_valid_positive_integer_span_ok(self):
        cov = _coverage([_passport("h", rs=0, re_=256, n_samples=256)])
        assert cov["row_bounds_state"] == "present"
        assert cov["row_bounds"] == "present"
        assert cov["row_bounds_valid"] is True
        assert cov["coverage_ok"] is True
        assert cov["problems"] == []

    def test_invalid_bounds_block_single_device_selection(self):
        p = _passport("h", dev="hand", row_bounds=False,
                      segment_extra={"row_start": 0})
        v, bid, det = _bundle_detail(_views([p]), UC_SINGLE)
        comp = det["completeness"]
        assert bid in v["buckets"]["blocked_retained"]["ids"]
        assert bid not in v["buckets"]["selected"]["ids"]
        assert comp["qualifying_members"] == []
        assert comp["n_qualifying_members"] == 0
        cov = comp["sample_coverage"]["hand/acc16g+gyro"]
        assert cov["coverage_ok"] is False
        assert "row_end_exclusive_missing" in cov["problems"]

    def test_absent_row_index_basis_accepted(self):
        cov = _coverage([_passport("h", row_bounds=False)])
        assert cov["row_index_basis_present"] is False
        assert cov["row_index_basis_valid"] is True
        assert cov["coverage_ok"] is True

    def test_explicit_parsed_row_index_basis_accepted(self):
        cov = _coverage([_passport(
            "h", segment_extra={"row_index_basis":
                                "parsed_row_index"})])
        assert cov["row_index_basis_present"] is True
        assert cov["row_index_basis_valid"] is True
        assert cov["coverage_ok"] is True

    def test_explicit_invalid_row_index_basis_rejected(self):
        cov = _coverage([_passport(
            "h", segment_extra={"row_index_basis":
                                "source_row_index"})])
        assert cov["row_index_basis_present"] is True
        assert cov["row_index_basis_valid"] is False
        assert cov["coverage_ok"] is False
        assert "row_index_basis_invalid" in cov["problems"]
        p = _passport("h", dev="hand",
                      segment_extra={"row_index_basis":
                                     "source_row_index"})
        v, bid, _det = _bundle_detail(_views([p]), UC_SINGLE)
        assert bid in v["buckets"]["blocked_retained"]["ids"]


# ===== B. strict segment-ID validation =====

class TestStrictSegmentIDs:
    def test_normal_nonempty_string_accepted(self):
        p = _passport("pamap2:subjA:hand:acc16g+gyro:w00000")
        m = _meta([p])[0]
        assert m["segment_id_status"] == "unique"
        assert m["record_key"] == "pamap2:subjA:hand:acc16g+gyro:w00000"
        assert m["fingerprint"].startswith(
            "pamap2:subjA:hand:acc16g+gyro:w00000:sha256:")
        assert _SHA256_RE.match(m["fingerprint"].rsplit(":", 1)[1])

    @pytest.mark.parametrize("sid,expected", [
        (None, "absent"), ("", "invalid_segment_id"),
        ("   ", "invalid_segment_id"), (123, "invalid_segment_id"),
        (True, "invalid_segment_id"), (["x"], "invalid_segment_id"),
        ({"a": 1}, "invalid_segment_id")])
    def test_invalid_or_absent_ids_do_not_qualify(self, sid, expected):
        p = _passport(sid, dev="hand")
        m = _meta([p])[0]
        assert m["segment_id_status"] == expected
        v, bid, det = _bundle_detail(_views([p]), UC_SINGLE)
        comp = det["completeness"]
        assert comp["qualifying_members"] == []
        assert comp["n_qualifying_members"] == 0
        assert bid in v["buckets"]["blocked_retained"]["ids"]

    def test_none_segment_id_is_absent_not_unique(self):
        m = _meta([_passport(None, dev="hand")])[0]
        assert m["segment_id_status"] == "absent"
        assert m["segment_id_kind"] == "absent"
        assert m["record_key"].startswith("<absent-segment-id>|sha256:")

    def test_invalid_id_remains_visible_in_device_window(self):
        p = _passport(123, dev="hand")
        doc = _dw([p])
        dw = doc["device_window"]
        assert dw["segment_id_status_counts"]["invalid_segment_id"] == 1
        rec = dw["affected_segment_id_records"][0]
        assert rec["segment_id_status"] == "invalid_segment_id"
        assert rec["segment_id_type"] == "int"
        assert rec["record_key"].startswith(
            "<invalid-segment-id>|sha256:")
        assert _SHA256_RE.match(rec["content_hash"])

    def test_missing_segment_id_key_is_absent(self):
        p = _passport("h", sid_present=False, dev="hand")
        m = _meta([p])[0]
        assert m["segment_id_status"] == "absent"
        assert m["record_key"].startswith("<absent-segment-id>|sha256:")

    def test_valid_string_ids_keep_normal_grouping(self):
        ps = _bundle()
        tw = _twv(ps)["views"][UC_SINGLE]
        assert tw["n_temporal_windows"] == 1
        det = next(iter(tw["member_verdicts"].values()))
        assert det["isolated"] is False
        assert det["segment_id_status"] == "unique"
        bv = _views(ps)["views"][UC_SINGLE]
        bid = next(iter(bv["bundle_members"]))
        assert bid in bv["buckets"]["selected"]["ids"]


# ===== C. full-digest identity keys =====

class TestFullDigestIdentity:
    def _conflicting_pair(self):
        return [
            _passport("shared", widx=0, omit=("participant",)),
            _passport("shared", widx=1, omit=("participant",)),
        ]

    def test_conflicting_contents_get_separate_full_digest_groups(self):
        ps = self._conflicting_pair()
        metas = _meta(ps)
        assert {m["segment_id_status"] for m in metas} == \
            {"segment_id_collision"}
        assert len({m["fingerprint"] for m in metas}) == 2
        for m in metas:
            digest = m["fingerprint"].rsplit(":", 1)[1]
            assert _SHA256_RE.match(digest)
            assert len(digest) == 64
        tw = _twv(ps)["views"][UC_SINGLE]
        assert tw["n_temporal_windows"] == 2
        for det in tw["member_verdicts"].values():
            assert det["segment_id_status"] == "segment_id_collision"

    def test_exact_duplicates_visible_and_ordered(self):
        p = _passport("dup", omit=("participant",))
        ps = [p, copy.deepcopy(p)]
        metas = _meta(ps)
        assert {m["segment_id_status"] for m in metas} == \
            {"segment_id_duplicate"}
        assert len({m["fingerprint"] for m in metas}) == 1
        keys = [m["record_key"] for m in metas]
        assert len(keys) == len(set(keys)) == 2
        tw = _twv(ps)["views"][UC_SINGLE]
        det = next(iter(tw["member_verdicts"].values()))
        assert det["n_passports"] == 2
        assert det["segment_id_status"] == "segment_id_duplicate"

    def test_input_order_permutation_stable(self):
        ps = self._conflicting_pair() + [
            _passport("other", dev="chest", widx=0,
                      omit=("participant",))]
        assert _twv(ps) == _twv(list(reversed(ps)))
        assert _views(ps) == _views(list(reversed(ps)))
        assert _dw(ps) == _dw(list(reversed(ps)))

    def test_no_record_key_collisions_in_mixed_metadata(self):
        ps = [
            _passport("ok", dev="hand", widx=0),
            _passport("ok", dev="chest", widx=0),
            _passport("dup", omit=("participant",)),
            _passport("dup", omit=("participant",)),
            _passport("shared", widx=0, omit=("participant",)),
            _passport("shared", widx=1, omit=("participant",)),
            _passport(None, dev="ankle", omit=("participant",)),
            _passport(123, dev="hand", omit=("participant",)),
            _passport("", dev="chest", omit=("participant",)),
        ]
        metas = _meta(ps)
        keys = [m["record_key"] for m in metas]
        assert len(keys) == len(set(keys))
        for m in metas:
            if m["segment_id_status"] != "unique":
                assert m["record_key"].count("sha256:") == 1
                digest = m["record_key"].split("sha256:", 1)[1]
                digest = digest.rsplit("|", 1)[0]
                assert _SHA256_RE.match(digest)

    def test_unique_segment_ids_preserve_record_key(self):
        ps = _bundle()
        for m in _meta(ps):
            assert m["segment_id_status"] == "unique"
            assert m["record_key"] == m["segment_id"]
            assert m["fingerprint"].rsplit(":", 1)[1]
            assert _SHA256_RE.match(m["fingerprint"].rsplit(":", 1)[1])


# ===== D. versioning =====

class TestVersioning:
    def test_policy_version_and_supersession(self):
        assert selection.POLICY_VERSION_V3_2 == "3g.2.selection.v3.2"
        assert selection.POLICY_VERSION_V3_2_1 == \
            "3g.2.selection.v3.2.1"
        doc = _dw(_bundle())
        assert doc["policy_version"] == "3g.2.selection.v3.2.1"
        assert doc["supersedes"] == "3g.2.selection.v3.2"
        for gran in ("device_window", "temporal_window",
                     "multi_device_bundle"):
            assert doc[gran]["policy_version"] == \
                "3g.2.selection.v3.2.1"

    def test_historical_entry_points_unchanged(self):
        ps = _bundle()
        assert selection.build_corpus_views_v3_2(ps)[
            "policy_version"] == "3g.2.selection.v3.2"
        assert selection.build_corpus_views_v3_1(ps)[
            "policy_version"] == "3g.2.selection.v3.1"
        assert selection.build_corpus_views_v3(ps)[
            "policy_version"] == "3g.2.selection.v3"


# ===== E. real-data v3.2 vs v3.2.1 regression =====

@pytest.mark.skipif(not REAL_PASSPORTS.exists(),
                    reason="real PAMAP2 passports absent")
def test_real_data_v3_2_vs_v3_2_1():
    ps = [json.loads(l) for l in gzip.open(REAL_PASSPORTS, "rt")]
    v32 = selection.build_corpus_views_v3_2(ps)
    v321 = selection.build_corpus_views_v3_2_1(ps)

    assert v32["multi_device_bundle"]["n_bundles"] == 10617
    assert v321["multi_device_bundle"]["n_bundles"] == 10617
    assert v32["temporal_window"]["n_temporal_windows"] == 10617
    assert v321["temporal_window"]["n_temporal_windows"] == 10617

    # Real passports have no malformed segment IDs or partial row
    # bounds, so every device-window record remains a unique valid
    # identity.
    dw = v321["device_window"]
    assert dw["segment_id_status_counts"] == {"unique": len(ps)}
    assert dw["affected_segment_id_records"] == []

    # Bucket membership is identical for every use case/granularity.
    for granularity in ("multi_device_bundle", "temporal_window"):
        for uc in spec.USE_CASES:
            a = v32[granularity]["views"][uc]["buckets"]
            b = v321[granularity]["views"][uc]["buckets"]
            for k in a:
                assert a[k]["ids"] == b[k]["ids"], (granularity, uc, k)

    inertial = v321["multi_device_bundle"]["views"][UC_SINGLE]
    counts = {k: blk["count"] for k, blk in
              inertial["buckets"].items()}
    assert counts == {"selected": 136, "conditional": 1500,
                      "blocked_retained": 2402, "excluded": 6579}

    # All 136 selected inertial bundles retain three qualifying members.
    for bid in inertial["buckets"]["selected"]["ids"]:
        comp = inertial["bundle_members"][bid]["completeness"]
        assert comp["n_qualifying_members"] == 3
        assert len(comp["qualifying_members"]) == 3
        assert sorted(comp["sample_coverage"]) == \
            comp["qualifying_members"]
        assert all(comp["sample_coverage"][lbl]["coverage_ok"]
                   for lbl in comp["qualifying_members"])
