"""Audit Correction 3A.1 — selection topology v3.2 tests.

Verifies selection.py v3.2 (``build_corpus_views_v3_2`` and the
``*_v3_2`` granularity functions): profile-scoped association
restrictions, content-bound isolated segment identities with
explicit duplicate/collision diagnostics, deterministic ordering,
and explicit single-device member coverage. Synthetic fixtures
only, except the final real-data v3.1-vs-v3.2 regression.
"""

import copy
import gzip
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g import selection, spec

UC_BUNDLE = "human_activity_learning"       # multi-device required
UC_SINGLE = "inertial_movement_pretraining"  # single-device optional
UC_SYNC = "contact_aware_manipulation"      # requires_synchronization

REAL_PASSPORTS = (REPO / "experiments" / "cross_embodiment"
                  / "milestone_3g" / "outputs" / "v2"
                  / "passports_v2.jsonl.gz")


def _passport(sid, subj="subjA", dev="hand", stream="acc16g+gyro",
              widx=0, dataset="dsX", session="sess1",
              embodiment="human_wearable", dataset_version=None,
              n_samples=256, row_bounds=True,
              rs=None, re_=None, verdict="ADMISSIBLE",
              verdicts=None, scope_extra=None, omit=(),
              warning_dim=None):
    """Minimal passport carrying every field the v3.2 selection path
    reads (same fixture contract as Correction 3A, plus an optional
    dimension WARNING override)."""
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
    return {
        "segment_id": sid, "passport_version": "3g.2.0",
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
    return selection.bundle_views_v3_2(ps)


def _twv(ps):
    return selection.temporal_window_views_v3_2(ps)


def _bundle_detail(views, uc=UC_BUNDLE):
    v = views["views"][uc]
    assert v["n_bundles"] == 1
    bid = next(iter(v["bundle_members"]))
    return v, bid, v["bundle_members"][bid]


def _bucket_ids(views, uc, granularity="multi_device_bundle"):
    section = views[granularity]
    v = section["views"][uc]
    return {b: set(blk["ids"]) for b, blk in v["buckets"].items()}


# ===== A. profile-scoped association restrictions =====

class TestAssociationRestrictions:
    def test_inertial_conditional_member_warning_no_association(self):
        p = _passport(
            "h", dev="hand", warning_dim="physical_validity",
            verdicts=_all_verdicts(UC_SINGLE, "CONDITIONAL"))
        v, bid, det = _bundle_detail(_views([p]), UC_SINGLE)
        assert bid in v["buckets"]["conditional"]["ids"]
        restrictions = v["conditional_restrictions"][bid]
        assert any("physical_validity" in r for r in restrictions)
        assert not any(r.startswith("multi_device_association")
                       for r in restrictions)
        assert det["association_applies"] is False

    def test_inertial_selected_bundle_has_no_association_restriction(
            self):
        v = _views(_bundle())["views"][UC_SINGLE]
        bid = next(iter(v["bundle_members"]))
        assert bid in v["buckets"]["selected"]["ids"]
        assert bid not in v["conditional_restrictions"]
        assert not any(
            r.startswith("multi_device_association")
            for restrictions in v["conditional_restrictions"].values()
            for r in restrictions)

    def test_multi_device_warning_association_remains_reported(self):
        v, bid, _det = _bundle_detail(_views(_bundle()), UC_BUNDLE)
        assert bid in v["buckets"]["conditional"]["ids"]
        assert any(r.startswith("multi_device_association")
                   for r in v["conditional_restrictions"][bid])

    def test_multi_device_member_conditional_with_association_pass(
            self, monkeypatch):
        monkeypatch.setitem(selection.ASSOCIATION_EVIDENCE,
                            "status", "PASS")
        ps = _bundle(warning_dim="physical_validity",
                     verdicts=_all_verdicts(UC_BUNDLE, "CONDITIONAL"))
        v, bid, _det = _bundle_detail(_views(ps), UC_BUNDLE)
        assert bid in v["buckets"]["conditional"]["ids"]
        restrictions = v["conditional_restrictions"][bid]
        assert not any(r.startswith("multi_device_association")
                       for r in restrictions)
        assert any("physical_validity" in r for r in restrictions)

    def test_sync_required_blocks_when_association_not_assessed(
            self, monkeypatch):
        monkeypatch.setitem(selection.ASSOCIATION_EVIDENCE,
                            "status", "NOT_ASSESSED")
        v = _views(_bundle())["views"][UC_SYNC]
        bid = next(iter(v["bundle_members"]))
        assert bid in v["buckets"]["blocked_retained"]["ids"]
        assert any("association_not_assessed" in r
                   for r in v["conditional_restrictions"].get(
                       bid, []))

    def test_member_specific_restrictions_remain_independent(self):
        p = _passport(
            "h", dev="hand", warning_dim="temporal_integrity",
            verdicts=_all_verdicts(UC_SINGLE, "CONDITIONAL"))
        v, bid, _det = _bundle_detail(_views([p]), UC_SINGLE)
        restrictions = v["conditional_restrictions"][bid]
        assert any("temporal_integrity" in r for r in restrictions)
        assert not any(r.startswith("multi_device_association")
                       for r in restrictions)


# ===== B. content-bound isolated segment identities =====

class TestSegmentIDCollisions:
    def _pair(self, **overrides):
        first = {"subj": "s1"}
        second = {"subj": "s2"}
        first.update(overrides.pop("first", {}))
        second.update(overrides.pop("second", {}))
        first.update(overrides)
        second.update(overrides)
        return [_passport("shared", omit=("participant",), **first),
                _passport("shared", omit=("participant",), **second)]

    def _assert_separate_isolated(self, ps):
        tw = _twv(ps)["views"][UC_SINGLE]
        assert tw["n_temporal_windows"] == 2
        assert tw["buckets"]["blocked_retained"]["count"] == 2
        for tid, det in tw["member_verdicts"].items():
            assert det["isolated"] is True
            assert det["segment_id_status"] == "segment_id_collision"
            assert det["segment_id_collisions"] == ["shared"]
        bv = _views(ps)["views"][UC_SINGLE]
        assert bv["n_bundles"] == 2
        assert bv["buckets"]["selected"]["count"] == 0
        assert bv["buckets"]["conditional"]["count"] == 0
        for det in bv["bundle_members"].values():
            comp = det["completeness"]
            assert comp["qualifying_members"] == []
            assert comp["n_qualifying_members"] == 0
            assert comp["segment_id_collisions"] == ["shared"]

    def test_same_segment_id_missing_identity_different_participants(
            self):
        self._assert_separate_isolated(self._pair())

    def test_same_segment_id_missing_identity_different_sessions(
            self):
        ps = [
            _passport("shared", session="s1",
                      omit=("participant",)),
            _passport("shared", session="s2",
                      omit=("participant",)),
        ]
        self._assert_separate_isolated(ps)

    def test_same_segment_id_missing_identity_different_windows(
            self):
        ps = [
            _passport("shared", widx=0, omit=("participant",)),
            _passport("shared", widx=1, omit=("participant",)),
        ]
        self._assert_separate_isolated(ps)

    def test_same_segment_id_missing_identity_different_devices(
            self):
        ps = [
            _passport("shared", dev="hand",
                      omit=("participant",)),
            _passport("shared", dev="chest",
                      omit=("participant",)),
        ]
        self._assert_separate_isolated(ps)

    def test_conflicting_segment_id_cannot_become_admissible(self):
        ps = [
            _passport("shared", widx=0, omit=("participant",)),
            _passport("shared", widx=1, omit=("participant",)),
        ]
        for granularity in (_views(ps), _twv(ps)):
            for uc in spec.USE_CASES:
                v = granularity["views"][uc]
                key = ("bundle_members" if granularity["granularity"]
                       == "multi_device_bundle"
                       else "member_verdicts")
                for det in v[key].values():
                    assert det["segment_id_status"] == \
                        "segment_id_collision"
        bv = _views(ps)["views"][UC_SINGLE]
        assert bv["buckets"]["selected"]["count"] == 0
        assert bv["buckets"]["conditional"]["count"] == 0
        assert bv["buckets"]["excluded"]["count"] == 0

    def test_exact_duplicate_records_remain_visible_and_ambiguous(
            self):
        p = _passport("dup", omit=("participant",))
        ps = [p, copy.deepcopy(p)]
        tw = _twv(ps)["views"][UC_SINGLE]
        assert tw["n_temporal_windows"] == 1
        det = next(iter(tw["member_verdicts"].values()))
        assert det["isolated"] is True
        assert det["segment_id_status"] == "segment_id_duplicate"
        assert det["segment_id_duplicates"] == ["dup"]
        assert det["n_passports"] == 2
        assert det["member_streams"]["hand/acc16g+gyro"] == \
            ["dup", "dup"]
        bv = _views(ps)["views"][UC_SINGLE]
        bid = next(iter(bv["bundle_members"]))
        comp = bv["bundle_members"][bid]["completeness"]
        md = comp["member_diagnostics"]["hand/acc16g+gyro"]
        assert md["n_passports"] == 2
        assert md["duplicate_or_conflicting"] is True
        assert md["segment_id_status"] == "segment_id_duplicate"
        assert md["segment_id_unambiguous"] is False
        assert comp["qualifying_members"] == []
        assert bid in bv["buckets"]["blocked_retained"]["ids"]

    def test_input_order_permutation_produces_identical_output(self):
        ps = [
            _passport("shared", widx=0, omit=("participant",)),
            _passport("other", dev="chest", widx=0,
                      omit=("participant",)),
            _passport("shared", widx=1, omit=("participant",)),
        ]
        a_tw = _twv(ps)
        b_tw = _twv(list(reversed(ps)))
        assert a_tw == b_tw
        a_bv = _views(ps)
        b_bv = _views(list(reversed(ps)))
        assert a_bv == b_bv

    def test_valid_unique_segment_ids_keep_normal_grouping(self):
        ps = _bundle()
        tw = _twv(ps)["views"][UC_SINGLE]
        assert tw["n_temporal_windows"] == 1
        det = next(iter(tw["member_verdicts"].values()))
        assert det["isolated"] is False
        assert det["segment_id_status"] == "unique"
        bv = _views(ps)["views"][UC_SINGLE]
        bid = next(iter(bv["bundle_members"]))
        assert bid in bv["buckets"]["selected"]["ids"]

    def test_device_window_preserves_duplicate_records(self):
        p = _passport("dup", omit=("participant",))
        doc = selection.build_corpus_views_v3_2(
            [p, copy.deepcopy(p)])
        dw = doc["device_window"]
        assert dw["segment_id_status_counts"]["segment_id_duplicate"] == 2
        assert len(dw["affected_segment_id_records"]) == 2
        assert len({r["record_key"]
                    for r in dw["affected_segment_id_records"]}) == 2
        view = dw["views"][UC_SINGLE]
        assert view["buckets"]["selected"]["count"] == 2
        assert view["coverage"]["selected"]["n"] == 2
        assert view["coverage"]["selected"]["participants"] == \
            {"<missing>": 2}


# ===== C. explicit single-device member coverage =====

class TestSingleDeviceCoverage:
    def test_all_three_eligible_members_have_explicit_coverage(self):
        v, _bid, det = _bundle_detail(_views(_bundle()), UC_SINGLE)
        comp = det["completeness"]
        labels = ["ankle/acc16g+gyro", "chest/acc16g+gyro",
                  "hand/acc16g+gyro"]
        assert sorted(comp["sample_coverage"]) == labels
        assert comp["eligible_members"] == labels
        assert comp["coverage_valid_members"] == labels
        assert comp["qualifying_members"] == labels
        assert comp["n_qualifying_members"] == 3
        assert comp["min_members_met"] is True
        for lbl in labels:
            cov = comp["sample_coverage"][lbl]
            assert cov["coverage_ok"] is True
            assert cov["n_samples"] == 256
            assert comp["member_diagnostics"][lbl][
                "qualifies_for_min_valid_members"] is True
            assert comp["member_coverage_summary"][lbl][
                "qualifies_for_min_valid_members"] is True
        assert "group_level_selection" in v["selection_contract"]
        assert "member_authorization" in v["selection_contract"]

    def test_valid_plus_nonqualifying_member_represented_correctly(
            self):
        ps = [_passport("h", dev="hand", widx=0),
              _passport("c", dev="chest", widx=0, n_samples=None)]
        v, bid, det = _bundle_detail(_views(ps), UC_SINGLE)
        comp = det["completeness"]
        hand = "hand/acc16g+gyro"
        chest = "chest/acc16g+gyro"
        assert sorted(comp["sample_coverage"]) == [chest, hand]
        assert comp["eligible_members"] == [chest, hand]
        assert comp["coverage_valid_members"] == [hand]
        assert comp["qualifying_members"] == [hand]
        assert comp["n_qualifying_members"] == 1
        assert comp["min_members_met"] is True
        assert bid in v["buckets"]["selected"]["ids"]
        chest_cov = comp["sample_coverage"][chest]
        assert chest_cov["coverage_ok"] is False
        assert "n_samples_missing_or_non_integer" in \
            chest_cov["problems"]
        assert comp["member_coverage_summary"][chest][
            "qualifies_for_min_valid_members"] is False
        assert comp["member_coverage_summary"][hand][
            "qualifies_for_min_valid_members"] is True

    def test_missing_sample_count_is_explicitly_reported(self):
        ps = [_passport("h", dev="hand", widx=0, n_samples=None)]
        _v, _bid, det = _bundle_detail(_views(ps), UC_SINGLE)
        comp = det["completeness"]
        cov = comp["sample_coverage"]["hand/acc16g+gyro"]
        assert cov["n_samples"] is None
        assert cov["coverage_ok"] is False
        assert "n_samples_missing_or_non_integer" in cov["problems"]
        assert comp["qualifying_members"] == []
        assert comp["min_members_met"] is False

    def test_invalid_row_span_is_explicitly_reported(self):
        # n_samples=300 but the declared row span is 256.
        ps = [_passport("h", dev="hand", widx=0, n_samples=300)]
        v, bid, det = _bundle_detail(_views(ps), UC_SINGLE)
        comp = det["completeness"]
        cov = comp["sample_coverage"]["hand/acc16g+gyro"]
        assert cov["coverage_ok"] is False
        assert "n_samples_span_mismatch" in cov["problems"]
        assert comp["qualifying_members"] == []
        assert bid in v["buckets"]["blocked_retained"]["ids"]

    def test_qualifying_members_agree_with_coverage_diagnostics(
            self):
        ps = [_passport("h", dev="hand", widx=0),
              _passport("c", dev="chest", widx=0, n_samples=0),
              _passport("a", dev="ankle", widx=0, row_bounds=False)]
        _v, _bid, det = _bundle_detail(_views(ps), UC_SINGLE)
        comp = det["completeness"]
        for lbl, cov in comp["sample_coverage"].items():
            md = comp["member_diagnostics"][lbl]
            assert cov == md["sample_coverage"]
            expected = (md["eligible"] and cov["coverage_ok"]
                        and md["segment_id_unambiguous"])
            assert md["qualifies_for_min_valid_members"] is expected
        for lbl in comp["qualifying_members"]:
            assert comp["sample_coverage"][lbl]["coverage_ok"]
            assert comp["member_diagnostics"][lbl]["eligible"]
            assert comp["member_diagnostics"][lbl][
                "segment_id_unambiguous"]
        assert "ankle/acc16g+gyro" in comp["qualifying_members"]
        assert "hand/acc16g+gyro" in comp["qualifying_members"]
        assert "chest/acc16g+gyro" not in comp["qualifying_members"]


# ===== D. versioned v3.2 entry points =====

class TestV32Versioning:
    def test_policy_versions_and_supersession(self):
        assert selection.POLICY_VERSION_V3 == "3g.2.selection.v3"
        assert selection.POLICY_VERSION_V3_1 == \
            "3g.2.selection.v3.1"
        assert selection.POLICY_VERSION_V3_2 == \
            "3g.2.selection.v3.2"
        doc = selection.build_corpus_views_v3_2(_bundle())
        assert doc["policy_version"] == "3g.2.selection.v3.2"
        assert doc["supersedes"] == "3g.2.selection.v3.1"
        assert doc["temporal_window"]["policy_version"] == \
            "3g.2.selection.v3.2"
        assert doc["multi_device_bundle"]["policy_version"] == \
            "3g.2.selection.v3.2"

    def test_historical_v3_and_v3_1_entry_points_unchanged(self):
        v3 = selection.build_corpus_views_v3(_bundle())
        v31 = selection.build_corpus_views_v3_1(_bundle())
        assert v3["policy_version"] == "3g.2.selection.v3"
        assert v31["policy_version"] == "3g.2.selection.v3.1"


# ===== E. real-data v3.1 vs v3.2 regression =====

@pytest.mark.skipif(not REAL_PASSPORTS.exists(),
                    reason="real PAMAP2 passports absent")
def test_real_data_v3_1_vs_v3_2():
    ps = [json.loads(l) for l in gzip.open(
        REAL_PASSPORTS, "rt")]
    v31 = selection.build_corpus_views_v3_1(ps)
    v32 = selection.build_corpus_views_v3_2(ps)

    assert v31["multi_device_bundle"]["n_bundles"] == 10617
    assert v32["multi_device_bundle"]["n_bundles"] == 10617
    assert v31["temporal_window"]["n_temporal_windows"] == 10617
    assert v32["temporal_window"]["n_temporal_windows"] == 10617

    # No real passport is isolated or segment-ID ambiguous.
    for uc in spec.USE_CASES:
        for det in v32["multi_device_bundle"]["views"][uc][
                "bundle_members"].values():
            assert det["isolated"] is False
            assert det["segment_id_status"] == "unique"

    # Verdict bucket membership is unchanged for every use case and
    # both granularities.
    for granularity in ("multi_device_bundle", "temporal_window"):
        for uc in spec.USE_CASES:
            a = _bucket_ids(v31, uc, granularity)
            b = _bucket_ids(v32, uc, granularity)
            for k in a:
                assert a[k] == b[k], (granularity, uc, k)

    inertial = v32["multi_device_bundle"]["views"][UC_SINGLE]
    counts = {k: blk["count"] for k, blk in
              inertial["buckets"].items()}
    assert counts == {"selected": 136, "conditional": 1500,
                      "blocked_retained": 2402, "excluded": 6579}

    # The corrected association reporting removes the false
    # multi_device_association restriction from inertial CONDITIONAL
    # bundles while retaining it for association-applicable profiles.
    for bid in inertial["buckets"]["conditional"]["ids"]:
        restrictions = inertial["conditional_restrictions"].get(
            bid, [])
        assert not any(r.startswith("multi_device_association")
                       for r in restrictions)
    activity = v32["multi_device_bundle"]["views"][UC_BUNDLE]
    for bid in activity["buckets"]["conditional"]["ids"]:
        restrictions = activity["conditional_restrictions"].get(
            bid, [])
        assert any(r.startswith("multi_device_association")
                   for r in restrictions)

    # All 136 selected inertial bundles retain three explicit
    # qualifying members.
    for bid in inertial["buckets"]["selected"]["ids"]:
        comp = inertial["bundle_members"][bid]["completeness"]
        assert comp["n_qualifying_members"] == 3
        assert len(comp["qualifying_members"]) == 3
        assert sorted(comp["sample_coverage"]) == \
            comp["qualifying_members"]
        assert all(comp["sample_coverage"][lbl]["coverage_ok"]
                   for lbl in comp["qualifying_members"])
