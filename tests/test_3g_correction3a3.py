"""Audit Correction 3A.3 — record-key namespace and coverage contract.

Verifies selection.py v3.2.2: disjoint ``sid:v1``/``record:v1``
record-key namespaces with a fail-closed uniqueness assertion, strict
JSON-native canonical fingerprints (no ``default=str``), and explicit
``coverage_basis`` row-bound semantics. Synthetic fixtures only, except
the final real-data v3.2.1-vs-v3.2.2 regression.
"""

import base64
import copy
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g import selection, spec

UC_SINGLE = "inertial_movement_pretraining"

_REAL_PASSPORT_CANDIDATES = [
    REPO / "experiments" / "cross_embodiment" / "milestone_3g"
    / "outputs" / "v2" / "passports_v2.jsonl.gz",
    REPO / "outputs" / "v2" / "passports_v2.jsonl.gz",
]
REAL_PASSPORTS = next(
    (p for p in _REAL_PASSPORT_CANDIDATES if p.exists()),
    _REAL_PASSPORT_CANDIDATES[0])
REAL_PASSPORTS_SHA256 = (
    "352fb6f2da99ece5eb2f6e8823f837ebe089692eca0c37be187a109f"
    "35d506b2")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RECORD_KEY_RE = re.compile(r"^record:v1:[0-9a-f]{64}:[0-9]+$")
_SID_KEY_RE = re.compile(r"^sid:v1:[A-Za-z0-9_\-]+=*$")


def _b64url(s):
    return base64.urlsafe_b64encode(s.encode("utf-8")).decode("ascii")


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
    return selection.bundle_views_v3_2_2(ps)


def _twv(ps):
    return selection.temporal_window_views_v3_2_2(ps)


def _dw(ps):
    return selection.build_corpus_views_v3_2_2(ps)


def _bundle_detail(views, uc=UC_SINGLE):
    v = views["views"][uc]
    assert v["n_bundles"] == 1
    bid = next(iter(v["bundle_members"]))
    return v, bid, v["bundle_members"][bid]


def _coverage(ps):
    return selection._sample_coverage_v3_2_2(ps)


def _meta(ps):
    return selection._passport_segment_meta_v3_2_2(ps)


def _decode_sid_key(record_key):
    assert record_key.startswith("sid:v1:")
    return base64.urlsafe_b64decode(
        record_key[len("sid:v1:"):].encode("ascii")).decode("utf-8")


# ===== A. record-key namespaces and collision resolution =====

class TestRecordKeyNamespaces:
    def test_unique_valid_segment_id_uses_sid_namespace(self):
        sid = "pamap2:subjA:hand:acc16g+gyro:w00000"
        m = _meta([_passport(sid)])[0]
        assert m["segment_id_status"] == "unique"
        assert m["segment_id"] == sid
        assert m["record_key"] == "sid:v1:" + _b64url(sid)
        assert m["record_key"] != sid
        assert _decode_sid_key(m["record_key"]) == sid
        assert m["fingerprint"].startswith(sid + ":sha256:")
        assert _SHA256_RE.match(m["fingerprint"].rsplit(":", 1)[1])

    def test_exact_reproduced_collision_is_resolved(self):
        # Two identical 'dup' passports get record:v1 keys; a third
        # passport uses one of those generated keys verbatim as its
        # otherwise-valid segment_id. v3.2.1 collided here.
        p = _passport("dup", omit=("participant",))
        dup_pair = [p, copy.deepcopy(p)]
        affected_key = _meta(dup_pair)[0]["record_key"]
        assert _RECORD_KEY_RE.match(affected_key)

        third = _passport(affected_key, subj="subjB", dev="ankle",
                          stream="acc16g+gyro", widx=0)
        ps = dup_pair + [third]
        doc = _dw(ps)
        dw = doc["device_window"]
        assert dw["segment_id_status_counts"] == {
            "segment_id_duplicate": 2, "unique": 1}

        refs = dw["record_references"]
        assert len(refs) == 3
        keys = [r["record_key"] for r in refs]
        assert len(keys) == len(set(keys)) == 3

        third_ref = next(r for r in refs
                         if r["segment_id_status"] == "unique")
        assert third_ref["segment_id"] == affected_key
        assert third_ref["record_key"].startswith("sid:v1:")
        assert third_ref["record_key"] != affected_key
        assert _decode_sid_key(third_ref["record_key"]) == affected_key

        dup_refs = [r for r in refs
                    if r["segment_id_status"] == "segment_id_duplicate"]
        assert len(dup_refs) == 2
        assert all(r["segment_id"] == "dup" for r in dup_refs)
        assert all(_RECORD_KEY_RE.match(r["record_key"])
                   for r in dup_refs)

        for uc in spec.USE_CASES:
            view = dw["views"][uc]
            ids = [i for blk in view["buckets"].values()
                   for i in blk["ids"]]
            assert len(ids) == len(set(ids)) == 3
            assert affected_key in ids  # the duplicate record key
            assert third_ref["record_key"] in ids

    def test_conditional_collision_restrictions_stay_addressable(self):
        verdicts = _all_verdicts(UC_SINGLE, "CONDITIONAL")
        p = _passport("dup", omit=("participant",), verdicts=verdicts,
                      warning_dim="physical_validity")
        pair = [p, copy.deepcopy(p)]
        affected_key = _meta(pair)[0]["record_key"]
        third = _passport(affected_key, subj="subjB", dev="ankle",
                          stream="acc16g+gyro", widx=0,
                          verdicts=verdicts,
                          warning_dim="physical_validity")
        doc = _dw(pair + [third])
        view = doc["device_window"]["views"][UC_SINGLE]
        cond_ids = view["buckets"]["conditional"]["ids"]
        assert len(cond_ids) == len(set(cond_ids)) == 3
        restr = view["conditional_restrictions"]
        assert set(restr) == set(cond_ids)
        assert len(restr) == 3
        for rid in cond_ids:
            assert restr[rid]  # independently addressable, non-empty

    def test_bucket_ids_unique_for_all_records(self):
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
        doc = _dw(ps)
        dw = doc["device_window"]
        ref_keys = [r["record_key"] for r in dw["record_references"]]
        assert len(ref_keys) == len(set(ref_keys)) == len(ps)
        for uc in spec.USE_CASES:
            view = dw["views"][uc]
            ids = [i for blk in view["buckets"].values()
                   for i in blk["ids"]]
            assert len(ids) == len(set(ids)) == len(ps)
            assert set(ids) == set(ref_keys)
            if view["conditional_restrictions"]:
                assert set(view["conditional_restrictions"]) <= set(ids)

    def test_conflicting_equal_segment_ids_stay_separate(self):
        ps = [_passport("shared", widx=0, omit=("participant",)),
              _passport("shared", widx=1, omit=("participant",))]
        metas = _meta(ps)
        assert {m["segment_id_status"] for m in metas} == \
            {"segment_id_collision"}
        assert len({m["record_key"] for m in metas}) == 2
        assert all(_RECORD_KEY_RE.match(m["record_key"])
                   for m in metas)
        assert len({m["content_hash"] for m in metas}) == 2
        tw = _twv(ps)["views"][UC_SINGLE]
        assert tw["n_temporal_windows"] == 2
        affected = _dw(ps)["device_window"][
            "affected_segment_id_records"]
        assert len(affected) == 2
        assert {r["segment_id"] for r in affected} == {"shared"}
        assert len({r["record_key"] for r in affected}) == 2

    def test_exact_duplicates_visible_with_deterministic_ordinals(self):
        p = _passport("dup", omit=("participant",))
        ps = [p, copy.deepcopy(p)]
        metas = _meta(ps)
        assert {m["segment_id_status"] for m in metas} == \
            {"segment_id_duplicate"}
        h = metas[0]["content_hash"]
        assert [m["record_key"] for m in metas] == [
            f"record:v1:{h}:0", f"record:v1:{h}:1"]
        assert len({m["fingerprint"] for m in metas}) == 1
        tw = _twv(ps)["views"][UC_SINGLE]
        det = next(iter(tw["member_verdicts"].values()))
        assert det["n_passports"] == 2
        assert det["segment_id_status"] == "segment_id_duplicate"
        member_keys = [k for ks in det["member_record_keys"].values()
                       for k in ks]
        assert sorted(member_keys) == [
            f"record:v1:{h}:0", f"record:v1:{h}:1"]

    def test_input_order_permutations_produce_equivalent_output(self):
        ps = [
            _passport("ok", dev="hand", widx=0),
            _passport("shared", widx=0, omit=("participant",)),
            _passport("shared", widx=1, omit=("participant",)),
            _passport("dup", omit=("participant",)),
            _passport("dup", omit=("participant",)),
            _passport(123, dev="chest", omit=("participant",)),
            _passport(None, dev="ankle", omit=("participant",)),
        ]
        assert _twv(ps) == _twv(list(reversed(ps)))
        assert _views(ps) == _views(list(reversed(ps)))
        assert _dw(ps) == _dw(list(reversed(ps)))

    @pytest.mark.parametrize("sid", [
        "sid with spaces/and|seps:✓",
        "unicode-ñ-☃-😀",
        "x" * 2048,
        "record:v1:" + "0" * 64 + ":0",
        "sid:v1:not-a-real-key",
    ])
    def test_large_unicode_separator_ids_round_trip(self, sid):
        p = _passport(sid, dev="hand", widx=0)
        m = _meta([p])[0]
        assert m["segment_id_status"] == "unique"
        assert m["record_key"].startswith("sid:v1:")
        assert _decode_sid_key(m["record_key"]) == sid
        doc = _dw([p])
        ref = doc["device_window"]["record_references"][0]
        assert ref["segment_id"] == sid
        assert ref["record_key"] == m["record_key"]

    def test_invalid_segment_id_input_preserved(self):
        p = _passport(123, dev="hand")
        ref = _dw([p])["device_window"]["record_references"][0]
        assert ref["segment_id_status"] == "invalid_segment_id"
        assert ref["segment_id_type"] == "int"
        assert ref["segment_id_input"] == 123
        assert _RECORD_KEY_RE.match(ref["record_key"])

    def test_all_record_key_references_consistent(self):
        ps = [
            _passport("a", dev="hand", widx=0),
            _passport("b", dev="chest", widx=0),
            _passport("dup", omit=("participant",)),
            _passport("dup", omit=("participant",)),
        ]
        doc = _dw(ps)
        dw = doc["device_window"]
        ref_keys = {r["record_key"] for r in dw["record_references"]}
        assert len(ref_keys) == len(ps)
        for uc in spec.USE_CASES:
            view = dw["views"][uc]
            for blk in view["buckets"].values():
                assert set(blk["ids"]) <= ref_keys
        bv = _views(ps)["views"][UC_SINGLE]
        for bid, mem in bv["bundle_members"].items():
            member_keys = [k for lbl, ks in
                           mem["completeness"]["member_diagnostics"]
                           .items() for k in ks["record_keys"]]
            assert member_keys
            assert len(member_keys) == len(set(member_keys))
            assert set(member_keys) <= ref_keys


# ===== A2. occurrence-safe record metadata (same object repeated) =====

class TestOccurrenceSafeRecordMetadata:
    """v3.2.2 must preserve metadata for every input occurrence even
    when the exact same passport dict object appears more than once."""

    @staticmethod
    def _expected_keys(ps):
        return [m["record_key"] for m in _meta(ps)]

    @staticmethod
    def _member_record_keys(views, uc=UC_SINGLE):
        out = []
        for mem in views["views"][uc]["bundle_members"].values():
            comp = mem["completeness"]
            for ks in comp["member_diagnostics"].values():
                out.extend(ks["record_keys"])
        return out

    def _assert_occurrence_keys(self, ps, expected_bucket="selected"):
        keys = self._expected_keys(ps)
        assert len(keys) == len(ps)
        assert len(keys) == len(set(keys))

        doc = _dw(ps)
        dw = doc["device_window"]
        ref_keys = [r["record_key"] for r in dw["record_references"]]
        assert sorted(ref_keys) == sorted(keys)
        for uc in spec.USE_CASES:
            view = dw["views"][uc]
            ids = [i for blk in view["buckets"].values()
                   for i in blk["ids"]]
            assert sorted(ids) == sorted(keys)
            assert len(ids) == len(set(ids)) == len(ps)
        uc_ids = dw["views"][UC_SINGLE]["buckets"][expected_bucket]["ids"]
        assert sorted(uc_ids) == sorted(keys)

        tw = _twv(ps)["views"][UC_SINGLE]
        tw_keys = [k for det in tw["member_verdicts"].values()
                   for ks in det["member_record_keys"].values()
                   for k in ks]
        assert sorted(tw_keys) == sorted(keys)
        assert len(tw_keys) == len(set(tw_keys)) == len(ps)

        bv_keys = self._member_record_keys(_views(ps))
        assert sorted(bv_keys) == sorted(keys)
        assert len(bv_keys) == len(set(bv_keys)) == len(ps)
        return doc, keys

    def test_same_object_twice_fully_identified(self):
        p = _passport("dup")
        ps = [p, p]
        doc, keys = self._assert_occurrence_keys(ps)
        assert keys[0].endswith(":0") and keys[1].endswith(":1")
        assert keys[0] != keys[1]
        assert doc["device_window"]["segment_id_status_counts"] == \
            {"segment_id_duplicate": 2}

    def test_same_object_twice_isolated(self):
        p = _passport("dup", omit=("participant",))
        ps = [p, p]
        doc, keys = self._assert_occurrence_keys(ps)
        assert keys[0].endswith(":0") and keys[1].endswith(":1")
        assert doc["device_window"]["segment_id_status_counts"] == \
            {"segment_id_duplicate": 2}

    def test_same_object_three_times(self):
        p = _passport("dup")
        ps = [p, p, p]
        doc, keys = self._assert_occurrence_keys(ps)
        assert len(keys) == 3
        assert len(set(keys)) == 3
        assert sorted(k.rsplit(":", 1)[1] for k in keys) == \
            ["0", "1", "2"]

    def test_same_object_conditional_restrictions_addressable(self):
        verdicts = _all_verdicts(UC_SINGLE, "CONDITIONAL")
        p = _passport("dup", verdicts=verdicts,
                      warning_dim="physical_validity")
        ps = [p, p]
        doc, keys = self._assert_occurrence_keys(
            ps, expected_bucket="conditional")
        restr = doc["device_window"]["views"][UC_SINGLE][
            "conditional_restrictions"]
        assert set(restr) == set(keys)
        assert len(restr) == 2
        for k in keys:
            assert restr[k]

    def test_separate_equal_objects_still_work(self):
        p = _passport("dup")
        ps = [p, copy.deepcopy(p)]
        doc, keys = self._assert_occurrence_keys(ps)
        assert keys[0] != keys[1]


# ===== B. strict canonical JSON fingerprinting =====

class TestStrictCanonicalJSON:
    def test_equivalent_json_native_passports_hash_identically(self):
        p = _passport("h")
        reordered = {k: p[k] for k in reversed(list(p))}
        sorted_order = json.loads(json.dumps(p, sort_keys=True))
        h1 = selection._passport_content_hash_v3_2_2(p)
        h2 = selection._passport_content_hash_v3_2_2(reordered)
        h3 = selection._passport_content_hash_v3_2_2(sorted_order)
        assert h1 == h2 == h3
        assert h1 == selection._passport_content_hash_v3_2(p)
        assert _SHA256_RE.match(h1)

    def test_lists_preserve_meaningful_order(self):
        a = {"x": [1, 2], "y": {"b": 1, "a": 2}}
        b = {"x": [2, 1], "y": {"a": 2, "b": 1}}
        c = {"y": {"b": 1, "a": 2}, "x": [1, 2]}
        ha = selection._passport_content_hash_v3_2_2(a)
        hb = selection._passport_content_hash_v3_2_2(b)
        hc = selection._passport_content_hash_v3_2_2(c)
        assert ha == hc
        assert ha != hb
        assert selection._canonical_passport_json_v3_2_2(c) == \
            '{"x":[1,2],"y":{"a":2,"b":1}}'

    def test_non_string_dict_keys_rejected(self):
        with pytest.raises(selection.SelectionValidationError):
            selection._canonical_passport_json_v3_2_2({1: "x"})
        with pytest.raises(selection.SelectionValidationError):
            selection._canonical_passport_json_v3_2_2(
                {"ok": "v", "bad": {2: "y"}})

    @pytest.mark.parametrize("bad", [
        {"a": {1, 2}}, {"a": (1, 2)}, {"a": object()},
        {"a": bytearray(b"x")}, {"a": {"nested": {3, 4}}},
    ])
    def test_sets_tuples_objects_rejected(self, bad):
        with pytest.raises(selection.SelectionValidationError):
            selection._canonical_passport_json_v3_2_2(bad)

    @pytest.mark.parametrize("bad", [
        float("nan"), float("inf"), float("-inf"),
    ])
    def test_nan_and_infinity_rejected(self, bad):
        with pytest.raises(selection.SelectionValidationError):
            selection._canonical_passport_json_v3_2_2({"a": bad})
        with pytest.raises(selection.SelectionValidationError):
            selection._passport_content_hash_v3_2_2(
                _passport("h", segment_extra={"x": bad}))

    def test_repeated_construction_identical_full_sha256(self):
        p = _passport("h")
        h1 = selection._passport_content_hash_v3_2_2(p)
        h2 = selection._passport_content_hash_v3_2_2(copy.deepcopy(p))
        assert h1 == h2
        assert len(h1) == 64 and _SHA256_RE.match(h1)
        assert selection._passport_fingerprint_v3_2_2(p) == \
            selection._passport_fingerprint_v3_2_2(copy.deepcopy(p))

    def test_unsupported_value_fails_closed_not_stringified(self):
        p = _passport("h")
        p["custom"] = {"not": "json", "obj": object()}
        with pytest.raises(selection.SelectionValidationError):
            selection._passport_content_hash_v3_2_2(p)
        with pytest.raises(selection.SelectionValidationError):
            _meta([p])
        with pytest.raises(selection.SelectionValidationError):
            _dw([p])


# ===== C. coverage_basis row-bound semantics =====

class TestCoverageBasis:
    def test_absent_bounds_sample_count_only(self):
        cov = _coverage([_passport("h", row_bounds=False)])
        assert cov["coverage_basis"] == "sample_count_only"
        assert cov["row_bounds_state"] == "absent"
        assert cov["row_bounds"] == "unavailable"
        assert cov["row_bounds_valid"] is None
        assert cov["coverage_ok"] is True

    def test_explicit_null_bounds_sample_count_only(self):
        cov = _coverage([_passport(
            "h", row_bounds=False,
            segment_extra={"row_start": None,
                           "row_end_exclusive": None})])
        assert cov["coverage_basis"] == "sample_count_only"
        assert cov["row_bounds_state"] == "null"
        assert cov["row_bounds_valid"] is None
        assert cov["coverage_ok"] is True

    def test_valid_bounds_sample_count_and_row_span(self):
        cov = _coverage([_passport("h", rs=0, re_=256,
                                   n_samples=256)])
        assert cov["coverage_basis"] == "sample_count_and_row_span"
        assert cov["row_bounds_valid"] is True
        assert cov["coverage_ok"] is True

    def test_invalid_bounds_coverage_basis_invalid(self):
        cov = _coverage([_passport(
            "h", row_bounds=False,
            segment_extra={"row_start": 0})])
        assert cov["coverage_basis"] == "invalid"
        assert cov["row_bounds_valid"] is False
        assert cov["coverage_ok"] is False

    def test_sample_count_mismatch_coverage_basis_invalid(self):
        cov = _coverage([_passport("h", n_samples=255, rs=0,
                                   re_=256)])
        assert cov["coverage_basis"] == "invalid"
        assert cov["coverage_ok"] is False
        assert "n_samples_span_mismatch" in cov["problems"]

    def test_invalid_row_index_basis_coverage_basis_invalid(self):
        cov = _coverage([_passport(
            "h", segment_extra={"row_index_basis":
                                "source_row_index"})])
        assert cov["coverage_basis"] == "invalid"
        assert cov["row_index_basis_valid"] is False
        assert cov["coverage_ok"] is False
        assert "row_index_basis_invalid" in cov["problems"]

    def test_coverage_ok_true_does_not_imply_row_span(self):
        cov = _coverage([_passport("h", row_bounds=False)])
        assert cov["coverage_ok"] is True
        assert cov["coverage_basis"] == "sample_count_only"
        assert cov["row_bounds_valid"] is None
        assert cov["row_bounds_valid"] is not True

    def test_absent_bounds_still_qualify_under_compatibility(self):
        p = _passport("h", dev="hand", row_bounds=False)
        v, bid, det = _bundle_detail(_views([p]), UC_SINGLE)
        comp = det["completeness"]
        assert bid in v["buckets"]["selected"]["ids"]
        assert comp["qualifying_members"]
        lbl = comp["qualifying_members"][0]
        assert comp["sample_coverage"][lbl]["coverage_basis"] == \
            "sample_count_only"
        assert comp["sample_coverage"][lbl]["row_bounds_valid"] is None

    def test_invalid_bounds_do_not_qualify(self):
        p = _passport("h", dev="hand", row_bounds=False,
                      segment_extra={"row_start": 0})
        v, bid, det = _bundle_detail(_views([p]), UC_SINGLE)
        comp = det["completeness"]
        assert bid in v["buckets"]["blocked_retained"]["ids"]
        assert comp["qualifying_members"] == []
        cov = comp["sample_coverage"]["hand/acc16g+gyro"]
        assert cov["coverage_basis"] == "invalid"
        assert cov["coverage_ok"] is False


# ===== D. versioning and contract surface =====

class TestVersioning:
    def test_policy_version_and_supersession(self):
        assert selection.POLICY_VERSION_V3_2 == "3g.2.selection.v3.2"
        assert selection.POLICY_VERSION_V3_2_1 == \
            "3g.2.selection.v3.2.1"
        assert selection.POLICY_VERSION_V3_2_2 == \
            "3g.2.selection.v3.2.2"
        doc = _dw(_bundle())
        assert doc["policy_version"] == "3g.2.selection.v3.2.2"
        assert doc["supersedes"] == "3g.2.selection.v3.2.1"
        for gran in ("device_window", "temporal_window",
                     "multi_device_bundle"):
            assert doc[gran]["policy_version"] == \
                "3g.2.selection.v3.2.2"

    def test_contract_fields_present(self):
        doc = _dw(_bundle())
        ns = doc["record_key_namespace"]
        assert "sid:v1" in ns["unique_valid_segment_id"]
        assert "record:v1" in \
            ns["duplicate_conflicting_absent_invalid"]
        assert "unique" in ns["guarantee"]
        fc = doc["fingerprint_contract"]
        assert fc["default_str"] == "not used; unsupported values raise SelectionValidationError"
        assert "tuple" in fc["rejected_types"]
        assert "NaN" in fc["rejected_types"]
        cb = doc["coverage_basis_semantics"]
        assert "sample_count_only" in cb
        assert "sample_count_and_row_span" in cb
        assert "invalid" in cb
        assert doc["device_window"]["record_key_semantics"].startswith(
            "sid:v1")

    def test_historical_entry_points_unchanged(self):
        ps = _bundle()
        assert selection.build_corpus_views_v3_2(ps)[
            "policy_version"] == "3g.2.selection.v3.2"
        assert selection.build_corpus_views_v3_2_1(ps)[
            "policy_version"] == "3g.2.selection.v3.2.1"
        assert selection.build_corpus_views_v3_1(ps)[
            "policy_version"] == "3g.2.selection.v3.1"
        assert selection.build_corpus_views_v3(ps)[
            "policy_version"] == "3g.2.selection.v3"


# ===== E. real-data v3.2.1 vs v3.2.2 regression =====

@pytest.mark.skipif(not REAL_PASSPORTS.exists(),
                    reason="real PAMAP2 passports absent")
def test_real_data_v3_2_1_vs_v3_2_2():
    assert hashlib.sha256(REAL_PASSPORTS.read_bytes()).hexdigest() == \
        REAL_PASSPORTS_SHA256
    ps = [json.loads(l) for l in gzip.open(REAL_PASSPORTS, "rt")]
    v321 = selection.build_corpus_views_v3_2_1(ps)
    v322 = selection.build_corpus_views_v3_2_2(ps)

    assert v321["multi_device_bundle"]["n_bundles"] == 10617
    assert v322["multi_device_bundle"]["n_bundles"] == 10617
    assert v321["temporal_window"]["n_temporal_windows"] == 10617
    assert v322["temporal_window"]["n_temporal_windows"] == 10617

    # Strict JSON-native hashing is identical for these JSON-native
    # passports, so content fingerprints are unchanged.
    for p in ps[:200]:
        assert selection._passport_content_hash_v3_2_2(p) == \
            selection._passport_content_hash_v3_2(p)

    # All real PAMAP2 segment IDs are unique valid strings; v3.2.2 wraps
    # them in the sid:v1 namespace without changing decisions.
    dw321 = v321["device_window"]
    dw322 = v322["device_window"]
    assert dw321["segment_id_status_counts"] == {"unique": len(ps)}
    assert dw322["segment_id_status_counts"] == {"unique": len(ps)}
    assert dw322["affected_segment_id_records"] == []
    refs = dw322["record_references"]
    assert len(refs) == len(ps)
    assert len({r["record_key"] for r in refs}) == len(ps)
    assert all(r["segment_id_status"] == "unique" for r in refs)
    assert all(r["record_key"].startswith("sid:v1:") for r in refs)
    key_to_sid = {r["record_key"]: r["segment_id"] for r in refs}

    # Temporal-window and multi-device bundle IDs are group labels and
    # must be identical; device-window IDs are namespace-wrapped but
    # decode to the same segment_id sets per bucket.
    for gran in ("temporal_window", "multi_device_bundle"):
        for uc in spec.USE_CASES:
            a = v321[gran]["views"][uc]["buckets"]
            b = v322[gran]["views"][uc]["buckets"]
            for k in a:
                assert a[k]["ids"] == b[k]["ids"], (gran, uc, k)

    for uc in spec.USE_CASES:
        a = dw321["views"][uc]["buckets"]
        b = dw322["views"][uc]["buckets"]
        for k in a:
            assert sorted(key_to_sid[i] for i in b[k]["ids"]) == \
                sorted(a[k]["ids"]), (uc, k)
            assert len(b[k]["ids"]) == len(set(b[k]["ids"]))

    inertial = v322["multi_device_bundle"]["views"][UC_SINGLE]
    counts = {k: blk["count"] for k, blk in
              inertial["buckets"].items()}
    assert counts == {"selected": 136, "conditional": 1500,
                      "blocked_retained": 2402, "excluded": 6579}
    for bid in inertial["buckets"]["selected"]["ids"]:
        comp = inertial["bundle_members"][bid]["completeness"]
        assert comp["n_qualifying_members"] == 3
        assert len(comp["qualifying_members"]) == 3
        assert all(comp["sample_coverage"][lbl]["coverage_ok"]
                   for lbl in comp["qualifying_members"])

    # Association restriction occurrence counts are unchanged.
    a_assoc = json.dumps(v321["multi_device_bundle"]["views"]).count(
        "multi_device_association:")
    b_assoc = json.dumps(v322["multi_device_bundle"]["views"]).count(
        "multi_device_association:")
    assert a_assoc == b_assoc
