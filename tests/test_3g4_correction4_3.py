"""Correction 4.3 tests — contract 3g.4.5: device-window bucket is an
authorization gate for every granularity, member_record_keys +
diagnostic record_keys validated for BOTH multi_device_required
branches, _group_rev fails closed on ambiguous membership, exact
four-scope restriction reporting, scoped restrictions preserved in
retrieve_training_record."""

import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from experiments.cross_embodiment.milestone_3g.milestone_3g4 import (
    consumer)
from experiments.cross_embodiment.milestone_3g.milestone_3g5 import (
    client as client5)
import test_3g4_correction4 as c4
import test_3g4_correction4_1 as c41

M3G4 = REPO / "experiments" / "cross_embodiment" / "milestone_3g" / \
    "milestone_3g4"
PKG_345 = M3G4 / "s2s_foundation_package_3g4_5"
UC = c4.UC
LBL = c41.LBL
FULL_COV = {"coverage_ok": True,
            "coverage_basis": "sample_count_and_row_span",
            "row_bounds_state": "valid",
            "row_bounds_valid": True,
            "row_index_basis": "parsed_row_index",
            "row_index_basis_valid": True}


@pytest.fixture(scope="module")
def pkg345():
    return consumer.FoundationPackage.open(PKG_345)


def _make_pkg345(tmp_path, passports, *, views_doc=None,
                 contract_version="3g.4.5"):
    return c41._make_pkg343(tmp_path, passports, views_doc=views_doc,
                            contract_version=contract_version)


def _dw_doc(refs, dw_bucket="selected", dw_restr=None,
            tw_bucket="selected", bundle_bucket="selected",
            tw_restr=None, bundle_restr=None, bundle_det=None):
    """views_doc callable: configurable device-window bucket +
    restrictions plus temporal/bundle groups."""
    def build(refs):
        ids = [r["record_key"] for r in refs]
        rk = ids[0] if ids else "record:v1:x:0"
        doc = c4._v322_views_doc(refs)
        doc["device_window"]["views"][UC] = {
            "buckets": ({dw_bucket: {"ids": ids}}
                        if dw_bucket is not None else {}),
            "conditional_restrictions":
                ({rk: dw_restr} if dw_restr else {})}
        doc["temporal_window"]["views"][UC] = {
            "member_verdicts": {"tw:g1": {
                "member_record_keys": {LBL: [rk]},
                "member_verdicts": {LBL: "ADMISSIBLE"},
                "member_roles": {}, "member_streams": {},
                "completeness": None}},
            "buckets": {tw_bucket: {"ids": ["tw:g1"]}},
            "conditional_restrictions":
                {"tw:g1": tw_restr or []}}
        det = bundle_det(rk) if callable(bundle_det) else \
            c41._bundle_det(rk)
        doc["multi_device_bundle"]["views"][UC] = {
            "bundle_members": {"bundle:g1": det},
            "buckets": {bundle_bucket: {"ids": ["bundle:g1"]}},
            "conditional_restrictions":
                {"bundle:g1": bundle_restr or []}}
        return doc
    return build


def _bundle_views(det_builder=None, bucket="selected", restr=None):
    def build(refs):
        ids = [r["record_key"] for r in refs]
        rk = ids[0] if ids else "record:v1:x:0"
        doc = c4._v322_views_doc(refs, dw_selected_ids=ids)
        det = det_builder(rk) if callable(det_builder) else \
            c41._bundle_det(rk)
        doc["multi_device_bundle"]["views"][UC] = {
            "bundle_members": {"bundle:g1": det},
            "buckets": {bucket: {"ids": ["bundle:g1"]}},
            "conditional_restrictions":
                {"bundle:g1": restr or []}}
        return doc
    return build


def _open_and_key(root):
    pkg = consumer.FoundationPackage.open(root)
    pkg._ensure_record_index()
    return pkg, next(iter(pkg._ri_by_key))


def _ptm(pkg, rk, gran, ack=None):
    try:
        return pkg.permitted_training_member(
            rk, UC, gran, acknowledge_conditional=ack), None
    except consumer.PackageError as e:
        return None, e.code


# ---------- section 2: device-window bucket gate ----------

@pytest.mark.parametrize("gran", ["device_window", "temporal_window",
                                  "multi_device_bundle"])
@pytest.mark.parametrize("dw_b,ack,expect", [
    ("selected", None, "ok"),
    ("conditional", None, "RESTRICTION_REQUIRED"),
    ("conditional", True, "ok"),
    ("blocked_retained", None, "GROUP_NOT_SELECTED"),
    ("blocked_retained", True, "GROUP_NOT_SELECTED"),
    ("excluded", None, "GROUP_NOT_SELECTED"),
    ("bogus_bucket", None, "SELECTION_MEMBERSHIP_UNAVAILABLE"),
])
def test_dw_bucket_gate_all_granularities(tmp_path, gran, dw_b, ack,
                                          expect):
    views = _dw_doc(None, dw_bucket=dw_b)
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=views)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, gran, ack)
    if expect == "ok":
        assert raised is None
        assert res["authorized"] is True, res["denial_code"]
    elif raised is not None:
        assert raised == expect
    else:
        assert res["authorized"] is False
        assert res["denial_code"] == expect


@pytest.mark.parametrize("gran", ["device_window", "temporal_window",
                                  "multi_device_bundle"])
def test_dw_missing_bucket_denies(tmp_path, gran):
    views = _dw_doc(None, dw_bucket=None)
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=views)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, gran)
    assert raised == "SELECTION_MEMBERSHIP_UNAVAILABLE" or \
        (res is not None and res["denial_code"] ==
         "SELECTION_MEMBERSHIP_UNAVAILABLE")


@pytest.mark.parametrize("gran", ["device_window", "temporal_window",
                                  "multi_device_bundle"])
@pytest.mark.parametrize("ack,expect", [
    (None, "RESTRICTION_REQUIRED"), (True, "ok")])
def test_dw_selected_with_restrictions(tmp_path, gran, ack, expect):
    views = _dw_doc(None, dw_restr=["dw restriction"])
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=views)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, gran, ack)
    if expect == "ok":
        assert raised is None and res["authorized"] is True
        assert res["restrictions_by_scope"]["device_window"] == \
            ["dw restriction"]
    elif raised is not None:
        assert raised == expect
    else:
        assert res["denial_code"] == expect


def test_group_selected_cannot_override_dw_blocked(tmp_path):
    """Selected temporal+bundle groups must not rehabilitate a
    blocked device window."""
    views = _dw_doc(None, dw_bucket="blocked_retained",
                    tw_bucket="selected", bundle_bucket="selected")
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=views)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, "temporal_window", True)
    assert raised == "GROUP_NOT_SELECTED" or \
        (res is not None and res["denial_code"] == "GROUP_NOT_SELECTED")


def test_training_retrieval_denied_before_row_read(tmp_path):
    """retrieve_training_record must not invoke the retrieval core
    when device-window authorization denies."""
    views = _dw_doc(None, dw_bucket="excluded")
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=views)
    pkg, rk = _open_and_key(root)
    calls = []

    def spy(*a, **k):
        calls.append(1)
        return {"status": "RETRIEVED"}
    pkg._retrieve_rows = spy
    out = pkg.retrieve_training_record(rk, UC, "device_window")
    assert out.get("error_code") == "TRAINING_AUTHORIZATION_DENIED"
    assert calls == [], "retrieval core invoked on denied authz"


# ---------- section 3: member-record-key validation ----------

def _bdet(mut):
    def b(rk):
        d = c41._bundle_det(rk)
        mut(d, rk)
        return d
    return b


@pytest.mark.parametrize("mut", [
    # duplicate record key inside one member list
    lambda d, rk: d["member_record_keys"].update({LBL: [rk, rk]}),
    # record mapped to a different label only
    lambda d, rk: d.update(member_record_keys={"other/lbl": [rk]}),
    # same record key under two member labels
    lambda d, rk: d["member_record_keys"].update(
        {"other/lbl": [rk]}),
    # diagnostic record_keys disagree with mapping
    lambda d, rk: d["completeness"]["member_diagnostics"][LBL].update(
        record_keys=["sid:v1:other"]),
    # diagnostic record_keys duplicated
    lambda d, rk: d["completeness"]["member_diagnostics"][LBL].update(
        record_keys=[rk, rk]),
    # diagnostic record_keys absent (mapping intact)
    lambda d, rk: d["completeness"]["member_diagnostics"][LBL].pop(
        "record_keys"),
    # member_record_keys entry emptied
    lambda d, rk: d["member_record_keys"].update({LBL: []}),
    # member_record_keys not a mapping
    lambda d, rk: d.update(member_record_keys=LBL),
])
def test_member_reference_validation_denies(tmp_path, mut):
    for gran in ("multi_device_bundle", "temporal_window"):
        views = _dw_doc(None, bundle_det=_bdet(mut))
        root = _make_pkg345(tmp_path / gran, [c4._mini_passport()],
                            views_doc=views)
        pkg, rk = _open_and_key(root)
        res, raised = _ptm(pkg, rk, gran)
        assert raised is not None or \
            (res is not None and res["authorized"] is False), \
            f"{gran}: malformed member refs authorized"


def test_required_branch_also_validates_refs(tmp_path):
    """multi_device_required=True must not skip member-record-key
    validation."""
    def m(d, rk):
        d.update(multi_device_required=True)
        d["completeness"].update(required_members=[LBL])
        d["completeness"]["member_diagnostics"][LBL].update(
            record_keys=["sid:v1:other"])
    views = _dw_doc(None, bundle_det=_bdet(m))
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=views)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, "multi_device_bundle")
    assert raised is not None or \
        (res is not None and res["authorized"] is False)


def test_two_bundle_groups_same_key_ambiguous(tmp_path):
    def build(refs):
        ids = [r["record_key"] for r in refs]
        rk = ids[0]
        doc = c4._v322_views_doc(refs, dw_selected_ids=ids)
        d1 = c41._bundle_det(rk)
        d2 = c41._bundle_det(rk)
        doc["multi_device_bundle"]["views"][UC] = {
            "bundle_members": {"bundle:g1": d1, "bundle:g2": d2},
            "buckets": {"selected": {"ids": ["bundle:g1",
                                             "bundle:g2"]}},
            "conditional_restrictions": {}}
        return doc
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=build)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, "multi_device_bundle")
    assert raised == "SELECTION_MEMBERSHIP_AMBIGUOUS" or \
        (res is not None and res["authorized"] is False)


def test_two_temporal_groups_same_key_ambiguous(tmp_path):
    def build(refs):
        ids = [r["record_key"] for r in refs]
        rk = ids[0]
        doc = c4._v322_views_doc(refs, dw_selected_ids=ids)
        det = {"member_record_keys": {LBL: [rk]},
               "member_verdicts": {LBL: "ADMISSIBLE"},
               "member_roles": {}, "member_streams": {},
               "completeness": None}
        doc["temporal_window"]["views"][UC] = {
            "member_verdicts": {"tw:g1": det, "tw:g2": det},
            "buckets": {"selected": {"ids": ["tw:g1", "tw:g2"]}},
            "conditional_restrictions": {}}
        doc["multi_device_bundle"]["views"][UC] = c41._uc_bundle_view(
            c41._bundle_det(rk))
        return doc
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=build)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, "temporal_window")
    assert raised == "SELECTION_MEMBERSHIP_AMBIGUOUS" or \
        (res is not None and res["authorized"] is False)


def test_unknown_record_key_in_mapping_denies(tmp_path):
    def m(d, rk):
        d["member_record_keys"]["ghost/lbl"] = ["record:v1:ghost:0"]
    views = _dw_doc(None, bundle_det=_bdet(m))
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=views)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, "multi_device_bundle")
    assert raised == "SELECTION_MEMBERSHIP_UNAVAILABLE" or \
        (res is not None and res["authorized"] is False)


def test_valid_mapping_still_authorizes(tmp_path):
    views = _dw_doc(None)
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=views)
    pkg, rk = _open_and_key(root)
    for gran in ("device_window", "temporal_window",
                 "multi_device_bundle"):
        res, raised = _ptm(pkg, rk, gran)
        assert raised is None and res["authorized"] is True, \
            f"{gran}: {res and res['denial_code']} {raised}"


# ---------- section 4: restriction scopes ----------

def test_direct_bundle_restrictions_scope(tmp_path):
    views = _bundle_views(restr=["bundle restriction"])
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=views)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, "multi_device_bundle", True)
    assert raised is None and res["authorized"] is True
    scopes = res["restrictions_by_scope"]
    assert scopes["multi_device_bundle"] == ["bundle restriction"]
    assert scopes["temporal_window"] == []
    assert scopes["device_window"] == []
    assert "bundle restriction" in res["selection_restrictions"]


def test_bundle_conditional_scope_ack(tmp_path):
    views = _bundle_views(bucket="conditional")
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=views)
    pkg, rk = _open_and_key(root)
    res, _ = _ptm(pkg, rk, "multi_device_bundle")
    assert res["denial_code"] == "RESTRICTION_REQUIRED"
    res2, _ = _ptm(pkg, rk, "multi_device_bundle", True)
    assert res2["authorized"] is True


def test_all_scopes_separate(tmp_path):
    """record + device_window + temporal_window +
    multi_device_bundle restrictions each land in their own scope."""
    p = c4._mini_passport()
    for d in p["dimensions"].values():
        pass
    p["dimensions"]["provenance"]["status"] = "WARNING"
    views = _dw_doc(None, dw_restr=["dw r"], tw_restr=["tw r"],
                    bundle_restr=["b r"])
    root = _make_pkg345(tmp_path, [p], views_doc=views)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, "temporal_window", True)
    assert raised is None and res["authorized"] is True
    scopes = res["restrictions_by_scope"]
    assert scopes["device_window"] == ["dw r"]
    assert scopes["temporal_window"] == ["tw r"]
    assert scopes["multi_device_bundle"] == ["b r"]
    assert scopes["record"] == res["restrictions"]
    assert scopes["record"], "expected record-level restriction"
    for scope in ("record", "device_window", "temporal_window",
                  "multi_device_bundle"):
        assert scope in scopes


# ---------- section 5: scoped restrictions in training retrieval ----

def _patch_source(pkg):
    pkg._source_pointer_for_subject = lambda subj, dirs: {
        "status": "AVAILABLE_VERIFIED", "resolved_path": "/tmp/x"}
    pkg._subject_row_map = lambda subj: {"source_sha256": "0" * 64}


def _full_cov_det(rk):
    d = c41._bundle_det(rk)
    d["completeness"]["member_diagnostics"][LBL][
        "sample_coverage"] = dict(FULL_COV)
    return d


def test_training_retrieval_preserves_scopes(tmp_path, monkeypatch):
    views = _dw_doc(None, dw_restr=["dw r"], bundle_restr=["b r"],
                    bundle_det=_full_cov_det)
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=views)
    pkg, rk = _open_and_key(root)
    _patch_source(pkg)

    def fake_extract(*a, **k):
        return [{"timestamp_s": i * 0.01,
                 "source_row_index": i,
                 "parsed_row_index": i} for i in range(256)]
    monkeypatch.setattr(consumer.rowmaps, "extract_segment_rows",
                        fake_extract)
    out = pkg.retrieve_training_record(
        rk, UC, "multi_device_bundle", source_dirs=[],
        acknowledge_conditional=True)
    assert out.get("error_code") is None and \
        out.get("samples") is not None, out.get("error_code")
    assert out["retrieval_class"] == "training_authorized"
    scopes = out["restrictions_by_scope"]
    for k in ("record", "device_window", "temporal_window",
              "multi_device_bundle"):
        assert k in scopes
    assert scopes["device_window"] == ["dw r"]
    assert scopes["multi_device_bundle"] == ["b r"]
    assert scopes["temporal_window"] == []
    assert "dw r" in out["all_restrictions"]
    assert "b r" in out["all_restrictions"]
    assert out["authorization"]["authorized"] is True


def test_inspection_retrieval_label(tmp_path, monkeypatch):
    views = _dw_doc(None, bundle_det=_full_cov_det)
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=views)
    pkg, rk = _open_and_key(root)
    _patch_source(pkg)

    def fake_extract(*a, **k):
        return [{"timestamp_s": i * 0.01,
                 "source_row_index": i,
                 "parsed_row_index": i} for i in range(256)]
    monkeypatch.setattr(consumer.rowmaps, "extract_segment_rows",
                        fake_extract)
    out = pkg.retrieve_record(rk, UC, source_dirs=[])
    assert out.get("error_code") is None and \
        out.get("samples") is not None, out.get("error_code")
    assert out["retrieval_class"] == "inspection_only"
    assert "authorization" not in out


# ---------- 3G.5 parity on the same fixtures ----------

def _open_cli(root):
    dst = root.parent / (root.name + "_cli")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(root, dst)
    cli = client5.IndependentClient.open(dst)
    cli._ensure_record_index()
    return cli, next(iter(cli._ri_by_key))


@pytest.mark.parametrize("dw_b,ack,expect", [
    ("selected", None, "ok"),
    ("conditional", None, "RESTRICTION_REQUIRED"),
    ("conditional", True, "ok"),
    ("blocked_retained", None, "GROUP_NOT_SELECTED"),
    ("excluded", None, "GROUP_NOT_SELECTED"),
    ("bogus_bucket", None, "SELECTION_MEMBERSHIP_UNAVAILABLE"),
])
def test_client_dw_gate_parity(tmp_path, dw_b, ack, expect):
    for gran in ("device_window", "temporal_window",
                 "multi_device_bundle"):
        views = _dw_doc(None, dw_bucket=dw_b)
        sub = tmp_path / f"{gran}_{dw_b}_{ack}"
        sub.mkdir()
        root = _make_pkg345(sub, [c4._mini_passport()],
                            views_doc=views)
        pkg, rk = _open_and_key(root)
        cli, rk2 = _open_cli(root)
        assert rk == rk2
        r1, e1 = _ptm(pkg, rk, gran, ack)
        try:
            r2 = cli.permitted_training_member(
                rk2, UC, gran, acknowledge_conditional=ack)
            e2 = None
        except client5.ContractError as e:
            r2, e2 = None, e.code
        # same expected outcome on BOTH implementations
        for r, e in ((r1, e1), (r2, e2)):
            if expect == "ok":
                assert e is None and r["authorized"] is True
            elif e is not None:
                assert e == expect
            else:
                assert r["authorized"] is False
                assert r["denial_code"] == expect


def test_client_member_ref_validation(tmp_path):
    def m(d, rk):
        d["member_record_keys"].update({LBL: [rk, rk]})
    views = _dw_doc(None, bundle_det=_bdet(m))
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=views)
    pkg, rk = _open_and_key(root)
    cli, rk2 = _open_cli(root)
    for gran in ("multi_device_bundle", "temporal_window"):
        r1, e1 = _ptm(pkg, rk, gran)
        try:
            r2 = cli.permitted_training_member(
                rk2, UC, gran)
            e2 = None
        except client5.ContractError as e:
            r2, e2 = None, e.code
        assert (e1 is not None) == (e2 is not None)
        if e1 is None:
            assert r1["authorized"] == r2["authorized"]
            assert r1["denial_code"] == r2["denial_code"]


def test_client_scope_reporting(tmp_path):
    views = _bundle_views(restr=["bundle restriction"])
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=views)
    pkg, rk = _open_and_key(root)
    cli, rk2 = _open_cli(root)
    r1, _ = _ptm(pkg, rk, "multi_device_bundle", True)
    r2 = cli.permitted_training_member(
        rk2, UC, "multi_device_bundle",
        acknowledge_conditional=True)
    assert r1["restrictions_by_scope"] == \
        r2["restrictions_by_scope"]
    assert r1["restrictions_by_scope"]["multi_device_bundle"] == \
        ["bundle restriction"]
    assert r1["restrictions_by_scope"]["temporal_window"] == []


# ---------- real package + compatibility ----------

def test_real_package_345_basics(pkg345):
    assert pkg345.metadata()["package_contract_version"] == "3g.4.5"
    pkg345._ensure_record_index()
    rk = next(iter(pkg345._ri_by_key))
    for g in ("device_window", "temporal_window",
              "multi_device_bundle"):
        res = pkg345.permitted_training_member(rk, UC, g)
        assert "authorized" in res and "denial_code" in res
        scopes = res["restrictions_by_scope"]
        for k in ("record", "device_window", "temporal_window",
                  "multi_device_bundle"):
            assert k in scopes


def test_prior_contracts_unchanged(tmp_path):
    """3g.4.4 packages still dispatch to _ptm_v344 semantics (no
    device-window gate addition, old scope bug preserved)."""
    root = _make_pkg345(tmp_path, [c4._mini_passport()],
                        views_doc=_dw_doc(None, dw_bucket="excluded"),
                        contract_version="3g.4.4")
    pkg, rk = _open_and_key(root)
    # 3g.4.4 did NOT gate on the device-window bucket: a blocked
    # device window with selected groups still authorized under the
    # old semantics (documented compatibility, not a bug fix
    # backport)
    res, raised = _ptm(pkg, rk, "multi_device_bundle")
    assert raised is None
    assert res["authorized"] is True
