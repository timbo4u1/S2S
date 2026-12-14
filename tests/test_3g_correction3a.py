"""Audit Correction 3A — selection topology v3.1 tests.

Verifies selection.py v3.1 (``build_corpus_views_v3_1`` and the
``*_v3_1`` granularity functions): per-passport isolation of
unknown/conflicting identity, required-vs-optional gating-member
aggregation, the single-device min_valid_members contract,
temporal-window ambiguity gating, requirement-contract validation
and per-use-case association applicability. Synthetic fixtures
only, except the final real-data v3-vs-v3.1 regression.
"""

import gzip
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g import selection, spec
from experiments.cross_embodiment.milestone_3g.milestone_3g3 import \
    obs_graph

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
              verdicts=None, scope_extra=None, omit=()):
    """Minimal passport carrying every field the v3.1 selection path
    reads (same fixture contract as test_3g_correction3)."""
    dims = {d: {"status": "PASS", "details": {}}
            for d in ("provenance", "temporal_integrity",
                      "physical_validity", "semantic_observability",
                      "compositional_evidence")}
    dims["semantic_observability"]["details"] = {
        "activity_id": 4, "activity_name_mapped": "walking",
        "activity_purity": 1.0}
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
    return selection.bundle_views_v3_1(ps)


def _twv(ps):
    return selection.temporal_window_views_v3_1(ps)


def _bundle_detail(views, uc=UC_BUNDLE):
    v = views["views"][uc]
    assert v["n_bundles"] == 1
    bid = next(iter(v["bundle_members"]))
    return v, bid, v["bundle_members"][bid]


def _bucket_ids(views, uc, granularity="multi_device_bundle"):
    v = views["views"][uc]
    return {b: set(blk["ids"]) for b, blk in v["buckets"].items()}


# ============ A. unknown & conflicting identity isolation ============

class TestIdentityIsolation:
    def test_two_missing_participant_stay_separate(self):
        ps = [_passport("a", subj="s1", omit=("participant",)),
              _passport("b", subj="s2", omit=("participant",))]
        v = _twv(ps)["views"][UC_SINGLE]
        assert v["n_temporal_windows"] == 2
        assert v["buckets"]["blocked_retained"]["count"] == 2
        for tid in v["buckets"]["blocked_retained"]["ids"]:
            assert v["member_verdicts"][tid]["isolated"] is True

    def test_two_missing_session_stay_separate(self):
        ps = [_passport("a", session=None, omit=("session",)),
              _passport("b", session=None, omit=("session",))]
        tw = _twv(ps)["views"][UC_SINGLE]
        assert tw["n_temporal_windows"] == 2
        assert all(tw["member_verdicts"][t]["isolated"]
                   for t in tw["member_verdicts"])

    def test_missing_dataset_no_merge(self):
        ps = [_passport("a", dataset=None, omit=("dataset",)),
              _passport("b", dataset=None, omit=("dataset",))]
        tw = _twv(ps)["views"][UC_SINGLE]
        assert tw["n_temporal_windows"] == 2

    def test_unknown_embodiment_no_merge(self):
        ps = [_passport("a", embodiment=None),
              _passport("b", embodiment=None)]
        tw = _twv(ps)["views"][UC_SINGLE]
        assert tw["n_temporal_windows"] == 2
        assert all(tw["member_verdicts"][t]["isolated"]
                   for t in tw["member_verdicts"])

    def test_conflicting_aliases_isolated(self):
        ps = [_bundle()[0],
              _passport("c", scope_extra={"participant_id": "other"})]
        tw = _twv(ps)["views"][UC_SINGLE]
        # conflicting passport must NOT join the clean group
        assert tw["n_temporal_windows"] == 2
        iso = [t for t in tw["member_verdicts"]
               if tw["member_verdicts"][t]["isolated"]]
        assert len(iso) == 1
        assert "conflicting_identity_dims" in \
            tw["member_verdicts"][iso[0]]["isolation_reasons"][0] \
            or any("conflicting" in r for r in
                   tw["member_verdicts"][iso[0]]
                   ["isolation_reasons"])

    def test_dataset_version_exemption_unchanged(self):
        # dataset_version legitimately unknown for all -> still groups
        ps = _bundle()
        tw = _twv(ps)["views"][UC_SINGLE]
        assert tw["n_temporal_windows"] == 1
        assert not tw["member_verdicts"][
            next(iter(tw["member_verdicts"]))]["isolated"]

    def test_known_identity_grouping_unchanged(self):
        ps = _bundle()
        bv = _views(ps)
        tv = _twv(ps)
        for uc in spec.USE_CASES:
            assert bv["views"][uc]["n_bundles"] == 1
            assert tv["views"][uc]["n_temporal_windows"] == 1
        bid = next(iter(bv["views"][UC_BUNDLE]["bundle_members"]))
        assert bid.startswith("bundle:") and ":w00000" in bid

    def test_isolation_deterministic_under_permutation(self):
        ps = [_passport(f"p{i}", omit=("participant",))
              for i in range(5)]
        a = _twv(ps)["views"][UC_SINGLE]
        b = _twv(list(reversed(ps)))["views"][UC_SINGLE]
        assert a["n_temporal_windows"] == b["n_temporal_windows"] == 5
        assert set(a["member_verdicts"]) == set(b["member_verdicts"])


# ===== B. required vs optional/unexpected member verdicts =====

class TestGatingMemberVerdicts:
    def test_unexpected_inadmissible_does_not_invalidate(self):
        ps = _bundle() + [_passport(
            "x1", dev="hand", stream="emg", widx=0,
            verdicts=_all_verdicts(UC_BUNDLE, "INADMISSIBLE"))]
        v, bid, det = _bundle_detail(_views(ps))
        assert det["member_roles"]["hand/emg"] == "unexpected"
        assert det["member_verdicts"]["hand/emg"] == "INADMISSIBLE"
        # required members all ADMISSIBLE -> CONDITIONAL via assoc cap
        assert v["buckets"]["excluded"]["count"] == 0
        assert bid in v["buckets"]["conditional"]["ids"]

    def test_optional_stream_inadmissible_does_not_invalidate(
            self, monkeypatch):
        contract = dict(selection.DEVICE_STREAM_REQUIREMENTS["hand"])
        contract["optional_streams"] = ("emg",)
        monkeypatch.setitem(selection.DEVICE_STREAM_REQUIREMENTS,
                            "hand", contract)
        ps = _bundle() + [_passport(
            "x1", dev="hand", stream="emg", widx=0,
            verdicts=_all_verdicts(UC_BUNDLE, "INADMISSIBLE"))]
        v, bid, det = _bundle_detail(_views(ps))
        assert det["member_roles"]["hand/emg"] == "optional"
        assert bid in v["buckets"]["conditional"]["ids"]

    def test_optional_device_poor_verdict_no_invalidate(
            self, monkeypatch):
        monkeypatch.setitem(selection.DEVICE_STREAM_REQUIREMENTS,
                            "head", {"required_streams": ("eeg",),
                                     "optional_streams": ()})
        req = dict(selection.USE_CASE_DEVICE_REQUIREMENTS_V3_1[
            UC_BUNDLE])
        req["optional_devices"] = {"head": "optional"}
        monkeypatch.setitem(
            selection.USE_CASE_DEVICE_REQUIREMENTS_V3_1, UC_BUNDLE,
            req)
        ps = _bundle() + [_passport(
            "x1", dev="head", stream="eeg", widx=0,
            verdicts=_all_verdicts(UC_BUNDLE, "INADMISSIBLE"))]
        v, bid, det = _bundle_detail(_views(ps))
        assert det["member_roles"]["head/eeg"] == "optional"
        assert bid in v["buckets"]["conditional"]["ids"]

    def test_required_inadmissible_member_excludes(self):
        ps = []
        for d in ("hand", "chest", "ankle"):
            ps.append(_passport(
                f"p-{d}", dev=d, widx=0,
                verdicts=_all_verdicts(UC_BUNDLE, ("INADMISSIBLE" if d == "chest" else "ADMISSIBLE"))))
        v, bid, det = _bundle_detail(_views(ps))
        assert bid in v["buckets"]["excluded"]["ids"]

    def test_required_conditional_member_affects_aggregate(self):
        ps = []
        for d in ("hand", "chest", "ankle"):
            ps.append(_passport(
                f"p-{d}", dev=d, widx=0,
                verdicts=_all_verdicts(UC_SINGLE, ("CONDITIONAL" if d == "chest" else "ADMISSIBLE"))))
        v = _views(ps)["views"][UC_SINGLE]
        bid = next(iter(v["bundle_members"]))
        assert bid in v["buckets"]["conditional"]["ids"]
        assert bid not in v["buckets"]["selected"]["ids"]

    def test_all_member_statuses_remain_visible(self):
        ps = _bundle() + [_passport(
            "x1", dev="hand", stream="emg", widx=0,
            verdicts=_all_verdicts(UC_BUNDLE, "INADMISSIBLE"))]
        _v, _bid, det = _bundle_detail(_views(ps))
        assert set(det["member_verdicts"]) == {
            "hand/acc16g+gyro", "chest/acc16g+gyro",
            "ankle/acc16g+gyro", "hand/emg"}
        assert det["member_verdicts"]["hand/emg"] == "INADMISSIBLE"
        assert det["member_roles"]["hand/emg"] == "unexpected"

    def test_unexpected_member_cannot_satisfy_required(self):
        # chest missing entirely; extra unexpected stream present
        ps = [_passport("h", dev="hand", widx=0),
              _passport("a", dev="ankle", widx=0),
              _passport("x", dev="chest", stream="emg", widx=0)]
        _v, bid, det = _bundle_detail(_views(ps))
        assert "chest/acc16g+gyro" in \
            det["completeness"]["missing_required_members"]
        assert bid in _v["buckets"]["blocked_retained"]["ids"]


# ===== C. single-device minimum-member & association contract =====

class TestSingleDeviceMinMember:
    def _inertial(self, ps):
        return _views(ps)["views"][UC_SINGLE]

    def test_one_valid_hand_stream_works(self):
        v = self._inertial([_passport("h", dev="hand", widx=0)])
        bid = next(iter(v["bundle_members"]))
        assert bid in v["buckets"]["selected"]["ids"]

    def test_one_valid_chest_stream_works(self):
        v = self._inertial([_passport("c", dev="chest", widx=0)])
        bid = next(iter(v["bundle_members"]))
        assert bid in v["buckets"]["selected"]["ids"]

    def test_one_valid_ankle_stream_works(self):
        v = self._inertial([_passport("a", dev="ankle", widx=0)])
        bid = next(iter(v["bundle_members"]))
        assert bid in v["buckets"]["selected"]["ids"]

    @pytest.mark.parametrize("bad", [None, True, 0, -5, "256", 1.5])
    def test_invalid_n_samples_cannot_qualify(self, bad):
        v = self._inertial([_passport("h", dev="hand", widx=0,
                                    n_samples=bad)])
        bid = next(iter(v["bundle_members"]))
        det = v["bundle_members"][bid]
        assert det["completeness"]["min_members_met"] is False
        assert bid in v["buckets"]["blocked_retained"]["ids"]

    def test_incorrect_row_span_cannot_qualify(self):
        # n_samples=300 but row span is 256 -> span mismatch
        v = self._inertial([_passport("h", dev="hand", widx=0,
                                    n_samples=300)])
        bid = next(iter(v["bundle_members"]))
        assert bid in v["buckets"]["blocked_retained"]["ids"]

    def test_missing_row_bounds_still_qualifies(self):
        v = self._inertial([_passport("h", dev="hand", widx=0,
                                    row_bounds=False)])
        bid = next(iter(v["bundle_members"]))
        assert bid in v["buckets"]["selected"]["ids"]

    def test_unknown_device_cannot_satisfy(self):
        v = self._inertial([_passport("u", dev="unknown",
                                    stream="acc16g+gyro", widx=0)])
        bid = next(iter(v["bundle_members"]))
        assert bid in v["buckets"]["blocked_retained"]["ids"]

    def test_unknown_stream_cannot_satisfy(self):
        v = self._inertial([_passport("u", dev="hand",
                                    stream="unknown", widx=0)])
        bid = next(iter(v["bundle_members"]))
        assert bid in v["buckets"]["blocked_retained"]["ids"]

    def test_duplicate_member_cannot_satisfy(self):
        ps = [_passport("d1", dev="hand", widx=0),
              _passport("d2", dev="hand", widx=0)]
        v = self._inertial(ps)
        bid = next(iter(v["bundle_members"]))
        det = v["bundle_members"][bid]
        assert det["completeness"]["n_qualifying_members"] == 0
        assert bid in v["buckets"]["blocked_retained"]["ids"]

    def test_unexpected_stream_alone_cannot_satisfy(self):
        v = self._inertial([_passport("x", dev="hand",
                                    stream="emg", widx=0)])
        bid = next(iter(v["bundle_members"]))
        assert bid in v["buckets"]["blocked_retained"]["ids"]

    def test_optional_device_not_mandatory(self):
        # only hand present; chest/ankle optional -> still selected
        v = self._inertial([_passport("h", dev="hand", widx=0)])
        bid = next(iter(v["bundle_members"]))
        det = v["bundle_members"][bid]
        assert det["completeness"]["complete"] is True
        assert bid in v["buckets"]["selected"]["ids"]

    def test_association_warning_does_not_cap_single_device(self):
        # ASSOCIATION_EVIDENCE is WARNING; inertial declares
        # association_applies=False -> ADMISSIBLE stays selected.
        v = self._inertial(_bundle())
        bid = next(iter(v["bundle_members"]))
        assert v["bundle_members"][bid]["association_applies"] is False
        assert bid in v["buckets"]["selected"]["ids"]

    def test_association_still_gates_multi_device(self):
        v = _views(_bundle())["views"][UC_BUNDLE]
        bid = next(iter(v["bundle_members"]))
        assert v["bundle_members"][bid]["association_applies"] is True
        assert bid in v["buckets"]["conditional"]["ids"]

    def test_not_assessed_skipped_for_single_device(
            self, monkeypatch):
        monkeypatch.setitem(selection.ASSOCIATION_EVIDENCE,
                            "status", "NOT_ASSESSED")
        v = self._inertial([_passport("h", dev="hand", widx=0)])
        bid = next(iter(v["bundle_members"]))
        assert bid in v["buckets"]["selected"]["ids"]
        v2 = _views(_bundle())["views"][UC_BUNDLE]
        bid2 = next(iter(v2["bundle_members"]))
        assert bid2 in v2["buckets"]["blocked_retained"]["ids"]


# ===== D. temporal-window duplicate handling =====

class TestTemporalWindowDuplicates:
    def _tw(self, ps, uc=UC_BUNDLE):
        return _twv(ps)["views"][uc]

    def test_duplicate_required_member_blocks_window(self):
        ps = [_bundle()[0], _bundle()[1],
              _passport("dup1", dev="ankle", widx=0),
              _passport("dup2", dev="ankle", widx=0)]
        tw = self._tw(ps)
        tid = next(iter(tw["member_verdicts"]))
        det = tw["member_verdicts"][tid]
        assert "ankle/acc16g+gyro" in \
            det["verdict_gate_reasons"][0]
        assert tid in tw["buckets"]["blocked_retained"]["ids"]

    def test_duplicate_diagnostics_identify_all_passports(self):
        ps = [_passport("dup1", dev="hand", widx=0),
              _passport("dup2", dev="hand", widx=0)]
        tw = self._tw(ps, uc=UC_SINGLE)
        det = next(iter(tw["member_verdicts"].values()))
        assert set(det["member_streams"]["hand/acc16g+gyro"]) == \
            {"dup1", "dup2"}

    def test_distinct_streams_same_device_preserved(self):
        ps = [_bundle()[0],
              _passport("s2", dev="hand", stream="emg", widx=0)]
        tw = self._tw(ps, uc=UC_SINGLE)
        det = next(iter(tw["member_verdicts"].values()))
        assert "hand/acc16g+gyro" in det["member_streams"]
        assert "hand/emg" in det["member_streams"]

    def test_unrelated_windows_unaffected(self):
        ps = _bundle(widx=0) + _bundle(widx=1)
        tw = self._tw(ps)
        assert tw["n_temporal_windows"] == 2
        assert tw["buckets"]["blocked_retained"]["count"] == 0

    def test_duplicate_optional_member_does_not_poison(self):
        # inertial: valid hand + duplicated chest pair -> hand still
        # qualifies; window stays selected
        ps = [_passport("h", dev="hand", widx=0),
              _passport("c1", dev="chest", widx=0),
              _passport("c2", dev="chest", widx=0)]
        tw = self._tw(ps, uc=UC_SINGLE)
        tid = next(iter(tw["member_verdicts"]))
        assert tid in tw["buckets"]["selected"]["ids"]

    def test_duplicate_required_blocks_bundle_too(self):
        ps = [_bundle()[0], _bundle()[1],
              _passport("dup1", dev="ankle", widx=0),
              _passport("dup2", dev="ankle", widx=0)]
        v, bid, det = _bundle_detail(_views(ps))
        assert "ankle/acc16g+gyro" in det["completeness"][
            "ambiguous_required_members"]
        assert bid in v["buckets"]["blocked_retained"]["ids"]

    def test_deterministic_output(self):
        ps = [_passport("d1", dev="hand", widx=0),
              _passport("d2", dev="chest", widx=0),
              _passport("d3", dev="hand", widx=1)]
        a = _twv(ps)["views"][UC_SINGLE]
        b = _twv(list(reversed(ps)))["views"][UC_SINGLE]
        assert set(a["member_verdicts"]) == set(b["member_verdicts"])
        for k in a["buckets"]:
            assert a["buckets"][k]["ids"] == \
                b["buckets"][k]["ids"] or \
                set(a["buckets"][k]["ids"]) == \
                set(b["buckets"][k]["ids"])


# ===== E. requirement-contract validation =====

class TestContractValidation:
    def test_missing_required_device_contract_fails_closed(
            self, monkeypatch):
        monkeypatch.delitem(selection.DEVICE_STREAM_REQUIREMENTS,
                            "chest")
        v, bid, det = _bundle_detail(_views(_bundle()))
        comp = det["completeness"]
        assert "missing_contract:chest" in comp["contract_errors"]
        assert comp["complete"] is False
        assert bid in v["buckets"]["blocked_retained"]["ids"]

    def test_empty_required_streams_fails_closed(self, monkeypatch):
        monkeypatch.setitem(
            selection.DEVICE_STREAM_REQUIREMENTS, "chest",
            {"required_streams": (), "optional_streams": ()})
        v, bid, det = _bundle_detail(_views(_bundle()))
        assert "no_required_streams:chest" in \
            det["completeness"]["contract_errors"]
        assert bid in v["buckets"]["blocked_retained"]["ids"]

    def test_stream_role_conflict_fails_closed(self, monkeypatch):
        monkeypatch.setitem(
            selection.DEVICE_STREAM_REQUIREMENTS, "chest",
            {"required_streams": ("acc16g+gyro",),
             "optional_streams": ("acc16g+gyro",)})
        v, bid, det = _bundle_detail(_views(_bundle()))
        assert "stream_role_conflict:chest" in \
            det["completeness"]["contract_errors"]
        assert bid in v["buckets"]["blocked_retained"]["ids"]


# ===== F. v3 functions remain frozen =====

class TestV3Frozen:
    def test_v3_policy_version_unchanged(self):
        assert selection.POLICY_VERSION_V3 == "3g.2.selection.v3"
        assert selection.POLICY_VERSION_V3_1 == \
            "3g.2.selection.v3.1"

    def test_v3_views_still_produced(self):
        v3 = selection.build_corpus_views_v3(_bundle())
        assert v3["policy_version"] == "3g.2.selection.v3"
        v31 = selection.build_corpus_views_v3_1(_bundle())
        assert v31["policy_version"] == "3g.2.selection.v3.1"
        assert v31["supersedes"] == "3g.2.selection.v3"


# ===== G. real-data v3 vs v3.1 regression =====

@pytest.mark.skipif(not REAL_PASSPORTS.exists(),
                    reason="real PAMAP2 passports absent")
def test_real_data_v3_vs_v3_1():
    ps = [json.loads(l) for l in gzip.open(
        REAL_PASSPORTS, "rt")]
    v3 = selection.build_corpus_views_v3(ps)
    v31 = selection.build_corpus_views_v3_1(ps)

    # group counts identical (clean corpus: nothing to isolate)
    assert v3["multi_device_bundle"]["n_bundles"] == \
        v31["multi_device_bundle"]["n_bundles"] == 10617
    assert v3["temporal_window"]["n_temporal_windows"] == \
        v31["temporal_window"]["n_temporal_windows"] == 10617

    # no isolated groups on the real corpus
    for uc in spec.USE_CASES:
        for det in v31["multi_device_bundle"]["views"][uc][
                "bundle_members"].values():
            assert det["isolated"] is False

    # multi-device UCs: v3 and v3.1 verdicts IDENTICAL
    for uc in spec.USE_CASES:
        if uc == UC_SINGLE:
            continue
        a = _bucket_ids(v3["multi_device_bundle"], uc)
        b = _bucket_ids(v31["multi_device_bundle"], uc)
        for k in a:
            assert a[k] == b[k], (uc, k)

    # inertial: only the association cap was removed; blocked and
    # excluded sets must be identical, selected+conditional union
    # preserved (conditional -> selected moves only)
    a = _bucket_ids(v3["multi_device_bundle"], UC_SINGLE)
    b = _bucket_ids(v31["multi_device_bundle"], UC_SINGLE)
    assert a["blocked_retained"] == b["blocked_retained"]
    assert a["excluded"] == b["excluded"]
    assert (a["selected"] | a["conditional"]) == \
        (b["selected"] | b["conditional"])
    assert b["selected"] >= a["selected"]

    # temporal windows identical across policies on clean corpus
    for uc in spec.USE_CASES:
        va = {b_: set(x["ids"]) for b_, x in
              v3["temporal_window"]["views"][uc]["buckets"].items()}
        vb = {b_: set(x["ids"]) for b_, x in
              v31["temporal_window"]["views"][uc]["buckets"].items()}
        for k in va:
            assert va[k] == vb[k], (uc, k, "tw")
