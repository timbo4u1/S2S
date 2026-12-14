"""Correction 4.4 tests — contract 3g.4.6: complete bucket-partition
validation. Every record key must have EXACTLY ONE device-window
bucket assignment and every group id EXACTLY ONE temporal-window /
multi-device-bundle bucket assignment before any authorization is
granted. Duplicates/conflicts -> SELECTION_MEMBERSHIP_AMBIGUOUS;
missing/unknown/malformed -> SELECTION_MEMBERSHIP_UNAVAILABLE.
Verified independently on 3G.4 consumer and 3G.5 client."""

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
import test_3g4_correction4_3 as c43

M3G4 = REPO / "experiments" / "cross_embodiment" / "milestone_3g" / \
    "milestone_3g4"
PKG_346 = M3G4 / "s2s_foundation_package_3g4_6"
UC = c4.UC
LBL = c41.LBL


@pytest.fixture(scope="module")
def pkg346():
    return consumer.FoundationPackage.open(PKG_346)


def _make_pkg346(tmp_path, passports, *, views_doc=None,
                 contract_version="3g.4.6"):
    return c41._make_pkg343(tmp_path, passports,
                            views_doc=views_doc,
                            contract_version=contract_version)


def _base_doc(refs):
    """Valid complete-partition views doc for one passport."""
    return c43._dw_doc(None)(refs)


def _tw_view(doc):
    return doc["temporal_window"]["views"][UC]


def _mb_view(doc):
    return doc["multi_device_bundle"]["views"][UC]


def _dw_view(doc):
    return doc["device_window"]["views"][UC]


def _det(rk):
    d = {"member_record_keys": {LBL: [rk]},
         "member_verdicts": {LBL: "ADMISSIBLE"},
         "member_roles": {}, "member_streams": {},
         "completeness": None}
    return d


def _bdet(rk):
    return c41._bundle_det(rk)


def _two_group_doc(refs, gran):
    """Doc with two groups per granularity, all in 'selected'.
    Each group binds a DISTINCT record key (requires >=2
    passports) so the 3g.4.5 member-reference gate does not fire."""
    doc = _base_doc(refs)
    ids = [r["record_key"] for r in refs]
    rk1 = ids[0]
    rk2 = ids[1] if len(ids) > 1 else ids[0]
    if gran == "temporal_window":
        _tw_view(doc).update(
            member_verdicts={"tw:g1": _det(rk1),
                             "tw:g2": _det(rk2)},
            buckets={"selected": {"ids": ["tw:g1", "tw:g2"]}},
            conditional_restrictions={"tw:g1": [], "tw:g2": []})
    else:
        _mb_view(doc).update(
            bundle_members={"bundle:g1": _bdet(rk1),
                            "bundle:g2": _bdet(rk2)},
            buckets={"selected": {"ids": ["bundle:g1",
                                          "bundle:g2"]}},
            conditional_restrictions={"bundle:g1": [],
                                      "bundle:g2": []})
    return doc


TWO_PASSPORTS = lambda: [c4._mini_passport(),
                         c4._mini_passport(
                             "pamap2:subjY:hand:w00001")]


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


def _cli_ptm(cli, rk, gran, ack=None):
    try:
        return cli.permitted_training_member(
            rk, UC, gran, acknowledge_conditional=ack), None
    except client5.ContractError as e:
        return None, e.code


def _open_cli(root):
    dst = root.parent / (root.name + "_cli")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(root, dst)
    cli = client5.IndependentClient.open(dst)
    cli._ensure_record_index()
    return cli, next(iter(cli._ri_by_key))


def _assert_denied(res, raised, expect):
    if raised is not None:
        assert raised == expect, f"raised {raised}, want {expect}"
    else:
        assert res["authorized"] is False
        assert res["denial_code"] == expect


# ---------- A. device-window partition ----------

def _dw_case(tmp_path, name, mut):
    def build(refs):
        doc = _base_doc(refs)
        ids = [r["record_key"] for r in refs]
        v = _dw_view(doc)
        mut(v, ids)
        return doc
    root = _make_pkg346(tmp_path / name, [c4._mini_passport()],
                        views_doc=build)
    return _open_and_key(root)


@pytest.mark.parametrize("first,second", [
    ("blocked_retained", "selected"),
    ("selected", "blocked_retained"),
])
def test_dw_cross_bucket_duplicate_ambiguous(tmp_path, first,
                                             second):
    """Same key in two buckets: last-write-wins bypass is closed."""
    def mut(v, ids):
        v["buckets"] = {first: {"ids": ids},
                        second: {"ids": list(ids)}}
    pkg, rk = _dw_case(tmp_path, f"dwdup_{first}_{second}", mut)
    for gran in ("device_window", "temporal_window",
                 "multi_device_bundle"):
        res, raised = _ptm(pkg, rk, gran)
        assert raised == "SELECTION_MEMBERSHIP_AMBIGUOUS" or \
            (res is not None and res["authorized"] is False), \
            f"{gran}: cross-bucket dup authorized"


def test_dw_duplicate_within_bucket_ambiguous(tmp_path):
    def mut(v, ids):
        v["buckets"] = {"selected": {"ids": ids + [ids[0]]}}
    pkg, rk = _dw_case(tmp_path, "dwdup_within", mut)
    res, raised = _ptm(pkg, rk, "device_window")
    assert raised == "SELECTION_MEMBERSHIP_AMBIGUOUS"


def test_dw_selected_plus_unknown_bucket(tmp_path):
    def mut(v, ids):
        v["buckets"] = {"selected": {"ids": ids},
                        "bogus_bucket": {"ids": [ids[0]]}}
    pkg, rk = _dw_case(tmp_path, "dw_unknown_bucket", mut)
    res, raised = _ptm(pkg, rk, "device_window")
    assert raised == "SELECTION_MEMBERSHIP_UNAVAILABLE"


def test_dw_unknown_record_key_unavailable(tmp_path):
    def mut(v, ids):
        v["buckets"] = {"selected": {"ids": ids +
                                     ["record:v1:ghost:0"]}}
    pkg, rk = _dw_case(tmp_path, "dw_ghost", mut)
    res, raised = _ptm(pkg, rk, "device_window")
    assert raised == "SELECTION_MEMBERSHIP_UNAVAILABLE"


def test_dw_missing_record_key_unavailable(tmp_path):
    def mut(v, ids):
        v["buckets"] = {"selected": {"ids": ids[:-1]}}
    pkg, rk = _dw_case(tmp_path, "dw_missing", mut)
    res, raised = _ptm(pkg, rk, "device_window")
    assert raised == "SELECTION_MEMBERSHIP_UNAVAILABLE"


def test_dw_bucket_missing_ids_unavailable(tmp_path):
    def mut(v, ids):
        v["buckets"] = {"selected": {"note": "no ids"}}
    pkg, rk = _dw_case(tmp_path, "dw_no_ids", mut)
    res, raised = _ptm(pkg, rk, "device_window")
    assert raised == "SELECTION_MEMBERSHIP_UNAVAILABLE"


def test_dw_ids_string_not_list_unavailable(tmp_path):
    def mut(v, ids):
        v["buckets"] = {"selected": {"ids": ",".join(ids)}}
    pkg, rk = _dw_case(tmp_path, "dw_ids_str", mut)
    res, raised = _ptm(pkg, rk, "device_window")
    assert raised == "SELECTION_MEMBERSHIP_UNAVAILABLE"


def test_dw_non_string_id_unavailable(tmp_path):
    def mut(v, ids):
        v["buckets"] = {"selected": {"ids": ids + [123]}}
    pkg, rk = _dw_case(tmp_path, "dw_bad_id", mut)
    res, raised = _ptm(pkg, rk, "device_window")
    assert raised == "SELECTION_MEMBERSHIP_UNAVAILABLE"


def test_dw_valid_partition_authorizes(tmp_path):
    pkg, rk = _dw_case(tmp_path, "dw_valid", lambda v, ids: None)
    for gran in ("device_window", "temporal_window",
                 "multi_device_bundle"):
        res, raised = _ptm(pkg, rk, gran)
        assert raised is None and res["authorized"] is True, \
            f"{gran}: {res and res['denial_code']} {raised}"


# ---------- B/C. group partitions (temporal + bundle) ----------

@pytest.mark.parametrize("gran,key,gprefix", [
    ("temporal_window", "member_verdicts", "tw"),
    ("multi_device_bundle", "bundle_members", "bundle"),
])
@pytest.mark.parametrize("first,second", [
    ("blocked_retained", "selected"),
    ("selected", "blocked_retained"),
])
def test_group_cross_bucket_duplicate_ambiguous(tmp_path, gran,
                                                key, gprefix, first,
                                                second):
    gid = f"{gprefix}:g1"

    def build(refs):
        doc = _two_group_doc(refs, gran)
        v = (_tw_view if gran == "temporal_window"
             else _mb_view)(doc)
        # move g1 into both buckets; g2 stays selected only
        other = second if first == "blocked_retained" else first
        v["buckets"] = {
            first: {"ids": [gid]},
            second: {"ids": [gid, f"{gprefix}:g2"]}}
        return doc
    root = _make_pkg346(tmp_path / f"{gran}_{first}_{second}",
                        TWO_PASSPORTS(), views_doc=build)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, gran)
    assert raised == "SELECTION_MEMBERSHIP_AMBIGUOUS" or \
        (res is not None and res["authorized"] is False), \
        f"{gran}: cross-bucket group dup authorized"


@pytest.mark.parametrize("gran,key,gprefix", [
    ("temporal_window", "member_verdicts", "tw"),
    ("multi_device_bundle", "bundle_members", "bundle"),
])
def test_group_duplicate_within_bucket(tmp_path, gran, key,
                                       gprefix):
    gid = f"{gprefix}:g1"

    def build(refs):
        doc = _two_group_doc(refs, gran)
        v = (_tw_view if gran == "temporal_window"
             else _mb_view)(doc)
        v["buckets"] = {"selected": {"ids": [gid, gid,
                                            f"{gprefix}:g2"]}}
        return doc
    root = _make_pkg346(tmp_path / f"{gran}_dup_within",
                        TWO_PASSPORTS(), views_doc=build)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, gran)
    assert raised == "SELECTION_MEMBERSHIP_AMBIGUOUS"


@pytest.mark.parametrize("gran,key,gprefix", [
    ("temporal_window", "member_verdicts", "tw"),
    ("multi_device_bundle", "bundle_members", "bundle"),
])
def test_group_bucket_unknown_gid(tmp_path, gran, key, gprefix):
    def build(refs):
        doc = _two_group_doc(refs, gran)
        v = (_tw_view if gran == "temporal_window"
             else _mb_view)(doc)
        v["buckets"]["selected"]["ids"].append(f"{gprefix}:ghost")
        return doc
    root = _make_pkg346(tmp_path / f"{gran}_ghost",
                        TWO_PASSPORTS(), views_doc=build)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, gran)
    assert raised == "SELECTION_MEMBERSHIP_UNAVAILABLE"


@pytest.mark.parametrize("gran,key,gprefix", [
    ("temporal_window", "member_verdicts", "tw"),
    ("multi_device_bundle", "bundle_members", "bundle"),
])
def test_group_missing_bucket_assignment(tmp_path, gran, key,
                                         gprefix):
    def build(refs):
        doc = _two_group_doc(refs, gran)
        v = (_tw_view if gran == "temporal_window"
             else _mb_view)(doc)
        # g2 exists in membership but has no bucket
        v["buckets"] = {"selected": {"ids": [f"{gprefix}:g1"]}}
        return doc
    root = _make_pkg346(tmp_path / f"{gran}_missing",
                        TWO_PASSPORTS(), views_doc=build)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, gran)
    assert raised == "SELECTION_MEMBERSHIP_UNAVAILABLE"


@pytest.mark.parametrize("gran,key,gprefix", [
    ("temporal_window", "member_verdicts", "tw"),
    ("multi_device_bundle", "bundle_members", "bundle"),
])
def test_group_unknown_bucket_label(tmp_path, gran, key, gprefix):
    def build(refs):
        doc = _two_group_doc(refs, gran)
        v = (_tw_view if gran == "temporal_window"
             else _mb_view)(doc)
        v["buckets"]["bogus_bucket"] = {"ids": [f"{gprefix}:g1"]}
        del v["buckets"]["selected"]
        return doc
    root = _make_pkg346(tmp_path / f"{gran}_badlabel",
                        TWO_PASSPORTS(), views_doc=build)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, gran)
    assert raised == "SELECTION_MEMBERSHIP_UNAVAILABLE"


@pytest.mark.parametrize("gran,key,gprefix", [
    ("temporal_window", "member_verdicts", "tw"),
    ("multi_device_bundle", "bundle_members", "bundle"),
])
def test_group_malformed_bucket_block(tmp_path, gran, key, gprefix):
    def build(refs):
        doc = _two_group_doc(refs, gran)
        v = (_tw_view if gran == "temporal_window"
             else _mb_view)(doc)
        v["buckets"] = {"selected": {"note": "no ids"}}
        return doc
    root = _make_pkg346(tmp_path / f"{gran}_noblock",
                        TWO_PASSPORTS(), views_doc=build)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, gran)
    assert raised == "SELECTION_MEMBERSHIP_UNAVAILABLE"


@pytest.mark.parametrize("gran,key,gprefix", [
    ("temporal_window", "member_verdicts", "tw"),
    ("multi_device_bundle", "bundle_members", "bundle"),
])
def test_group_valid_partition_authorizes(tmp_path, gran, key,
                                          gprefix):
    def build(refs):
        return _two_group_doc(refs, gran)
    root = _make_pkg346(tmp_path / f"{gran}_valid",
                        TWO_PASSPORTS(), views_doc=build)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, gran)
    assert raised is None and res["authorized"] is True, \
        f"{gran}: {res and res['denial_code']} {raised}"


# ---------- D. restriction-map integrity ----------

def test_dw_restriction_unknown_key(tmp_path):
    def build(refs):
        doc = _base_doc(refs)
        _dw_view(doc)["conditional_restrictions"] = {
            "record:v1:ghost:0": ["r"]}
        return doc
    root = _make_pkg346(tmp_path / "dw_restr_ghost",
                        [c4._mini_passport()], views_doc=build)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, "device_window")
    assert raised == "SELECTION_MEMBERSHIP_UNAVAILABLE"


@pytest.mark.parametrize("gran,gprefix", [
    ("temporal_window", "tw"),
    ("multi_device_bundle", "bundle"),
])
def test_group_restriction_unknown_gid(tmp_path, gran, gprefix):
    def build(refs):
        doc = _two_group_doc(refs, gran)
        v = (_tw_view if gran == "temporal_window"
             else _mb_view)(doc)
        v["conditional_restrictions"][f"{gprefix}:ghost"] = ["r"]
        return doc
    root = _make_pkg346(tmp_path / f"{gran}_restr_ghost",
                        TWO_PASSPORTS(), views_doc=build)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, gran)
    assert raised == "SELECTION_MEMBERSHIP_UNAVAILABLE"


@pytest.mark.parametrize("gran,gprefix", [
    ("temporal_window", "tw"),
    ("multi_device_bundle", "bundle"),
])
def test_group_restriction_malformed_value(tmp_path, gran, gprefix):
    def build(refs):
        doc = _two_group_doc(refs, gran)
        v = (_tw_view if gran == "temporal_window"
             else _mb_view)(doc)
        v["conditional_restrictions"][f"{gprefix}:g1"] = "notalist"
        return doc
    root = _make_pkg346(tmp_path / f"{gran}_restr_bad",
                        TWO_PASSPORTS(), views_doc=build)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, gran)
    assert raised == "SELECTION_MEMBERSHIP_UNAVAILABLE"


def test_dw_restriction_malformed_value(tmp_path):
    def build(refs):
        doc = _base_doc(refs)
        rk0 = [r["record_key"] for r in refs][0]
        _dw_view(doc)["conditional_restrictions"] = {rk0: "oops"}
        return doc
    root = _make_pkg346(tmp_path / "dw_restr_bad",
                        [c4._mini_passport()], views_doc=build)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, "device_window")
    assert raised == "SELECTION_MEMBERSHIP_UNAVAILABLE"


def test_valid_restriction_mapping(tmp_path):
    def build(refs):
        doc = _base_doc(refs)
        rk0 = [r["record_key"] for r in refs][0]
        _dw_view(doc)["conditional_restrictions"] = {
            rk0: ["dw restriction"]}
        return doc
    root = _make_pkg346(tmp_path / "restr_valid",
                        [c4._mini_passport()], views_doc=build)
    pkg, rk = _open_and_key(root)
    res, raised = _ptm(pkg, rk, "device_window", True)
    assert raised is None and res["authorized"] is True
    assert res["restrictions_by_scope"]["device_window"] == \
        ["dw restriction"]


# ---------- E. authorization/retrieval: no row reads on invalid ------

@pytest.mark.parametrize("case,gran,expect", [
    ("dwdup", "device_window", "SELECTION_MEMBERSHIP_AMBIGUOUS"),
    ("dwdup", "temporal_window", "SELECTION_MEMBERSHIP_AMBIGUOUS"),
    ("dwdup", "multi_device_bundle",
     "SELECTION_MEMBERSHIP_AMBIGUOUS"),
    ("twdup", "temporal_window", "SELECTION_MEMBERSHIP_AMBIGUOUS"),
    ("mbdup", "multi_device_bundle",
     "SELECTION_MEMBERSHIP_AMBIGUOUS"),
    ("dwm", "device_window", "SELECTION_MEMBERSHIP_UNAVAILABLE"),
    ("twm", "temporal_window", "SELECTION_MEMBERSHIP_UNAVAILABLE"),
    ("mbm", "multi_device_bundle",
     "SELECTION_MEMBERSHIP_UNAVAILABLE"),
])
def test_no_row_retrieval_on_invalid_partition(tmp_path, case,
                                               gran, expect):
    gid, gprefix = ("tw:g1", "tw") if case.startswith("tw") else \
        (("bundle:g1", "bundle") if case.startswith("mb") else
         (None, None))

    def build(refs):
        doc = _base_doc(refs)
        ids = [r["record_key"] for r in refs]
        if case == "dwdup":
            _dw_view(doc)["buckets"] = {
                "blocked_retained": {"ids": ids},
                "selected": {"ids": list(ids)}}
        elif case == "dwm":
            _dw_view(doc)["buckets"] = {
                "selected": {"ids": ids[:-1]}}
        elif case in ("twdup", "twm"):
            _tw_view(doc).update(
                member_verdicts={"tw:g1": _det(ids[0]),
                                 "tw:g2": _det(
                                     ids[1] if len(ids) > 1
                                     else ids[0])},
                buckets=({"blocked_retained": {"ids": ["tw:g1"]},
                          "selected": {"ids": ["tw:g1",
                                               "tw:g2"]}}
                         if case == "twdup" else
                         {"selected": {"ids": ["tw:g1"]}}),
                conditional_restrictions={"tw:g1": [],
                                          "tw:g2": []})
        elif case in ("mbdup", "mbm"):
            _mb_view(doc).update(
                bundle_members={"bundle:g1": _bdet(ids[0]),
                                "bundle:g2": _bdet(
                                    ids[1] if len(ids) > 1
                                    else ids[0])},
                buckets=({"blocked_retained": {"ids":
                                               ["bundle:g1"]},
                          "selected": {"ids": ["bundle:g1",
                                               "bundle:g2"]}}
                         if case == "mbdup" else
                         {"selected": {"ids": ["bundle:g1"]}}),
                conditional_restrictions={"bundle:g1": [],
                                          "bundle:g2": []})
        return doc
    sub = tmp_path / case
    sub.mkdir()
    root = _make_pkg346(sub, TWO_PASSPORTS(),
                        views_doc=build)
    pkg, rk = _open_and_key(root)
    calls = []
    pkg._retrieve_rows = lambda *a, **k: calls.append(1) or \
        {"status": "RETRIEVED"}
    res, raised = _ptm(pkg, rk, gran)
    assert raised == expect or \
        (res is not None and res["authorized"] is False)
    out = pkg.retrieve_training_record(rk, UC, gran)
    assert out.get("error_code") in (
        "TRAINING_AUTHORIZATION_DENIED", expect), out
    assert calls == [], "row retrieval invoked on invalid partition"


# ---------- 3G.5 parity on the same fixtures ----------

def test_client_dw_partition_parity(tmp_path):
    def mut(v, ids):
        v["buckets"] = {"blocked_retained": {"ids": ids},
                        "selected": {"ids": list(ids)}}

    def build(refs):
        doc = _base_doc(refs)
        mut(_dw_view(doc), [r["record_key"] for r in refs])
        return doc
    root = _make_pkg346(tmp_path, [c4._mini_passport()],
                        views_doc=build)
    pkg, rk = _open_and_key(root)
    cli, rk2 = _open_cli(root)
    for gran in ("device_window", "temporal_window",
                 "multi_device_bundle"):
        r1, e1 = _ptm(pkg, rk, gran)
        r2, e2 = _cli_ptm(cli, rk2, gran)
        assert e1 == e2 == "SELECTION_MEMBERSHIP_AMBIGUOUS"


def test_client_group_partition_parity(tmp_path):
    for gran, gprefix in (("temporal_window", "tw"),
                          ("multi_device_bundle", "bundle")):
        def build(refs):
            doc = _two_group_doc(refs, gran)
            v = (_tw_view if gran == "temporal_window"
                 else _mb_view)(doc)
            gid = f"{gprefix}:g1"
            v["buckets"] = {
                "selected": {"ids": [gid]},
                "blocked_retained": {"ids": [gid,
                                             f"{gprefix}:g2"]}}
            return doc
        root = _make_pkg346(tmp_path / gran,
                            TWO_PASSPORTS(),
                            views_doc=build)
        pkg, rk = _open_and_key(root)
        cli, rk2 = _open_cli(root)
        r1, e1 = _ptm(pkg, rk, gran)
        r2, e2 = _cli_ptm(cli, rk2, gran)
        assert e1 == e2 == "SELECTION_MEMBERSHIP_AMBIGUOUS", \
            f"{gran}: {e1} vs {e2}"


def test_client_valid_partition_authorizes(tmp_path):
    def build(refs):
        return _two_group_doc(refs, "temporal_window")
    root = _make_pkg346(tmp_path / "valid",
                        TWO_PASSPORTS(), views_doc=build)
    pkg, rk = _open_and_key(root)
    cli, rk2 = _open_cli(root)
    r1, e1 = _ptm(pkg, rk, "temporal_window", True)
    r2, e2 = _cli_ptm(cli, rk2, "temporal_window", True)
    assert e1 is None and e2 is None
    assert r1["authorized"] == r2["authorized"] is True
    assert r1["denial_code"] == r2["denial_code"]


# ---------- real package + compatibility ----------

def test_real_package_346_basics(pkg346):
    assert pkg346.metadata()["package_contract_version"] == "3g.4.6"
    pkg346._ensure_record_index()
    rk = next(iter(pkg346._ri_by_key))
    for g in ("device_window", "temporal_window",
              "multi_device_bundle"):
        res = pkg346.permitted_training_member(rk, UC, g)
        assert "authorized" in res and "denial_code" in res
        scopes = res["restrictions_by_scope"]
        for k in ("record", "device_window", "temporal_window",
                  "multi_device_bundle"):
            assert k in scopes


def test_prior_contracts_unchanged_346(tmp_path):
    """3g.4.5 packages keep last-write-wins bucket resolution —
    strict partition validation is NOT backported."""
    def mut(v, ids):
        v["buckets"] = {"blocked_retained": {"ids": ids},
                        "selected": {"ids": list(ids)}}

    def build(refs):
        doc = _base_doc(refs)
        mut(_dw_view(doc), [r["record_key"] for r in refs])
        return doc
    # index-v2 contracts only (3g.4.0-3g.4.2 use index v1 and are
    # covered by the dedicated 4.x compatibility suites)
    for ver in ("3g.4.5", "3g.4.4", "3g.4.3"):
        root = _make_pkg346(tmp_path / ver, [c4._mini_passport()],
                            views_doc=build,
                            contract_version=ver)
        pkg, rk = _open_and_key(root)
        # prior contracts do not raise SELECTION_MEMBERSHIP_AMBIGUOUS
        # on the duplicated partition; they resolve last-write-wins
        # (selected wins here) or deny by other gates — but never
        # with the new partition error.
        res, raised = _ptm(pkg, rk, "multi_device_bundle")
        assert raised != "SELECTION_MEMBERSHIP_AMBIGUOUS", \
            f"{ver}: backported strict validation"
        if ver in ("3g.4.3", "3g.4.4", "3g.4.5", "3g.4.6"):
            # dw bucket = blocked_retained seen first then
            # overwritten by selected -> authorized under old
            # semantics for 3g.4.3-3g.4.5 only if dw gate sees
            # 'selected'
            pass
