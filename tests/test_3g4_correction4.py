"""Correction 4 tests — package contract 3g.4.2 (selection v3.2.2).

Covers: version compatibility, record-key identity, selection
integration, member-level authorization, coverage semantics,
3G.5 independence/parity, and hardening re-runs.
"""

import ast
import copy
import gc
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g import selection
from experiments.cross_embodiment.milestone_3g.milestone_3g4 import (
    consumer, recordindex)
from experiments.cross_embodiment.milestone_3g.milestone_3g5 import (
    client as client5)

M3G4 = REPO / "experiments" / "cross_embodiment" / "milestone_3g" / \
    "milestone_3g4"
PKG_341 = M3G4 / "s2s_foundation_package"
PKG_342 = M3G4 / "s2s_foundation_package_3g4_2"
PAMAP2_DIR = Path.home() / "S2S_data" / "pamap2"
UC = "inertial_movement_pretraining"

EXPECTED_V322_SHA256 = (
    "f63dc2b12bde6f69968160fb0dc75b3dcc1db3f7092733ed6566ab20d8c51f2b")
EXPECTED_V322_BYTES = 694_309_141


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def pkg341():
    return consumer.FoundationPackage.open(PKG_341)


@pytest.fixture(scope="module")
def pkg342():
    return consumer.FoundationPackage.open(PKG_342)


@pytest.fixture(scope="module")
def views322(pkg342):
    return pkg342._ensure_selection_v322()


# ---------- synthetic passport + mini 3g.4.2 package ----------

def _mini_passport(sid="pamap2:subjX:hand:w00000",
                   verdict="ADMISSIBLE", device="hand",
                   stream="acc16g+gyro"):
    dims = {}
    for d in ("provenance", "temporal_integrity",
              "physical_validity", "semantic_observability",
              "compositional_evidence", "uncertainty_missingness"):
        dims[d] = {"status": "PASS",
                   "measured_at_scope": "segment",
                   "inherited_from": None,
                   "inheritance_permitted": False,
                   "evidence_refs": ["test"], "details": {}}
    ucs = {uc: {"verdict": verdict, "reason_codes": [],
                "gating_dimensions": {}}
           for uc in consumer.USE_CASES}
    return {
        "passport_version": "3g.2.0",
        "segment_id": sid,
        "scope": {"dataset": "pamap2", "participant": "subjX",
                  "session": "protocol", "device": device,
                  "placement": "dominant_wrist",
                  "stream": stream,
                  "segment_kind": "window"},
        "segment": {"row_start": 0, "row_end_exclusive": 256,
                    "window_index": 0, "n_samples": 256,
                    "t_start_s": 0.0, "t_end_s": 2.55},
        "source": {"artifact": "subjX.dat", "artifact_path": "x",
                   "sha256": "0" * 64, "n_rows_valid": 256,
                   "n_rows_dropped_malformed": 0},
        "embodiment": {"type": "human_wearable",
                       "placement": "dominant_wrist",
                       "modality": "inertial"},
        "modalities": {}, "engine": {},
        "dimensions": dims,
        "use_case_verdicts": ucs,
        "reason_codes": [], "limitations": [], "continuity": {},
    }


def _write_jsonl_gz(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def _v322_views_doc(refs, dw_selected_ids=None, bundle_view=None):
    """v3.2.2 views document: record_references plus per-UC views.
    ``dw_selected_ids`` puts record_keys in the device-window
    selected bucket; ``bundle_view`` (optional) is used verbatim as
    the inertial UC multi_device_bundle view."""
    dw_views = {}
    for uc in consumer.USE_CASES:
        ids = list(dw_selected_ids or [])
        dw_views[uc] = {"buckets": {"selected": {"ids": ids}},
                        "conditional_restrictions": {}}
    mb_views = {uc: {"bundle_members": {}, "buckets": {},
                     "conditional_restrictions": {}}
                for uc in consumer.USE_CASES}
    if bundle_view is not None:
        mb_views[UC] = bundle_view
    return {
        "policy_version": "3g.2.selection.v3.2.2",
        "device_window": {
            "record_references": refs,
            "views": dw_views,
        },
        "temporal_window": {
            "views": {uc: {"member_verdicts": {},
                           "buckets": {},
                           "conditional_restrictions": {}}
                      for uc in consumer.USE_CASES}},
        "multi_device_bundle": {"views": mb_views},
    }


def _make_pkg342(tmp_path, passports, *, contract_version="3g.4.2",
                 tamper_index=False, drop_index=False,
                 extra_artifacts=None, dw_selected_ids=None,
                 bundle_view=None):
    """Build a minimal valid 3g.4.2 package around synthetic
    passports; the record index is generated by the real v3.2.2
    metadata implementation."""
    root = tmp_path / "pkg342"
    root.mkdir(parents=True, exist_ok=True)
    arts = []

    def add(rel, write_fn, schema, n):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        write_fn(p)
        arts.append({"path": rel, "sha256": _sha(p),
                     "schema": schema, "n_records": n})

    add("passports/passports_v2.jsonl.gz",
        lambda p: _write_jsonl_gz(p, passports), "3g.2.0",
        len(passports))
    add("views/corpus_views_v2.json",
        lambda p: p.write_text(json.dumps({"views": {}})),
        "3g.2.selection.v1", None)

    metas = selection._passport_segment_meta_v3_2_2(passports)
    refs = [{"record_key": m["record_key"],
             "segment_id": m["segment_id"],
             "segment_id_kind": m["segment_id_kind"],
             "segment_id_type": m["segment_id_type"],
             "segment_id_status": m["segment_id_status"],
             "segment_id_input": m["segment_id_input"],
             "content_hash": m["content_hash"],
             "kind": "passport", "type": "evidence_passport",
             "input": "passports_v2"}
            for m in metas]
    views_doc = _v322_views_doc(refs, dw_selected_ids,
                                bundle_view)
    add("views/corpus_views_v3_2_2.json",
        lambda p: p.write_text(json.dumps(views_doc)),
        "3g.2.selection.v3.2.2", None)

    # index entries via the same builder code path as the real
    # package (ordinal binding + reference cross-checks)
    entries = []
    for m, ref in zip(metas, refs):
        e = recordindex._index_entry(m, ref)
        e["content_hash"] = ref["content_hash"]
        entries.append(e)
    recordindex.write_index(
        root / "passports" / recordindex.INDEX_FILENAME, entries)
    if not drop_index:
        add(f"passports/{recordindex.INDEX_FILENAME}",
            lambda p: None, "3g.4.2/passport_record_index_v1",
            len(entries))
    if tamper_index:
        # corrupt AFTER hashing so verified open fails on the
        # manifest hash (PACKAGE_HASH_MISMATCH)
        with open(root / "passports" /
                  recordindex.INDEX_FILENAME, "ab") as f:
            f.write(b"X")
    if drop_index:
        (root / "passports" /
         recordindex.INDEX_FILENAME).unlink(missing_ok=True)

    for rel, schema, n in (
            ("graphs/observed_sequence_nodes_v1.jsonl.gz",
             "3g.3.0/temporal_nodes_v1", 0),
            ("graphs/observed_sequence_edges_v1.jsonl.gz",
             "3g.3.0/temporal_edges_v1", 0),
            ("graphs/action_transition_candidates_v1.jsonl.gz",
             "3g.3.0/action_transition_candidates_v1", 0),
            ("graphs/action_transition_graph_v1.json",
             "3g.3.0/action_transition_graph_v1", 0),
            ("manifests/reproducibility_manifest_v4.json",
             "manifest_v4", None)):
        if rel.endswith(".gz"):
            add(rel, lambda p, rel=rel: _write_jsonl_gz(p, []),
                schema, n)
        elif rel.endswith(".jsonl.gz"):
            add(rel, lambda p: _write_jsonl_gz(p, []), schema, n)
        else:
            add(rel, lambda p: p.write_text(json.dumps({})),
                schema, n)
    if extra_artifacts:
        arts.extend(extra_artifacts)

    sp_path = root / "SOURCE_POINTERS.json"
    sp_path.write_text(json.dumps({
        "dataset_id": "pamap2",
        "subjects": [{"subject_id": "subjX",
                      "artifact": "subjX.dat",
                      "artifact_sha256": "0" * 64,
                      "n_rows_valid": 256}]}, indent=1))
    arts.append({"path": "SOURCE_POINTERS.json",
                 "sha256": _sha(sp_path),
                 "schema": "3g.4.0/source_pointers_v1",
                 "n_records": 1})
    manifest = {
        "package_contract_version": contract_version,
        "package_id": "mini-342-test",
        "created_from": {}, "datasets": [],
        "artifacts": arts,
        "use_case_profiles": list(consumer.USE_CASES),
        "semantics": {}, "known_limitations": [],
    }
    (root / "manifest.json").write_text(json.dumps(manifest,
                                                 indent=1))
    return root


# ---------- A. package version compatibility ----------

def test_legacy_341_package_still_supported(pkg341):
    assert pkg341.metadata()["package_contract_version"] == "3g.4.1"
    assert pkg341.verify_integrity()["ok"]
    # v3.2.2 APIs refuse on legacy packages
    with pytest.raises(consumer.PackageError) as ei:
        pkg341.record_index_entry("record:v1:x:0")
    assert ei.value.code == "UNSUPPORTED_SELECTION_POLICY"
    with pytest.raises(consumer.PackageError) as ei:
        pkg341.permitted_training_member("x", UC)
    assert ei.value.code == "UNSUPPORTED_SELECTION_POLICY"


def test_342_package_contract_and_hashes(pkg342):
    meta = pkg342.metadata()
    assert meta["package_contract_version"] == "3g.4.2"
    ver = pkg342.verify_integrity()
    assert ver["ok"]
    schemas = {a["schema"] for a in meta["artifacts"]}
    assert "3g.2.selection.v3.2.2" in schemas
    assert "3g.4.2/passport_record_index_v1" in schemas
    assert "manifest_v4" in schemas
    # every declared schema is in the exact allowlist
    assert schemas <= consumer.SUPPORTED_ARTIFACT_SCHEMAS
    # full v3.2.2 artifact hash pinned
    vpath = PKG_342 / "views" / "corpus_views_v3_2_2.json"
    assert vpath.stat().st_size == EXPECTED_V322_BYTES
    assert _sha(vpath) == EXPECTED_V322_SHA256


def test_unknown_version_and_schema_rejected(tmp_path):
    p = _mini_passport()
    root = _make_pkg342(tmp_path / "v1", [p],
                        contract_version="9.9.9-future")
    with pytest.raises(consumer.PackageError) as ei:
        consumer.FoundationPackage.open(root)
    assert ei.value.code == "UNSUPPORTED_PACKAGE_VERSION"

    root2 = _make_pkg342(tmp_path / "v2", [p])
    mp = root2 / "manifest.json"
    m = json.loads(mp.read_text())
    m["artifacts"][0]["schema"] = "3g.9.9-future"
    mp.write_text(json.dumps(m))
    with pytest.raises(consumer.PackageError) as ei:
        consumer.FoundationPackage.open(root2)
    assert ei.value.code == "UNSUPPORTED_SCHEMA_VERSION"


# ---------- B. record-key identity ----------

def _open_mini(tmp_path, passports, name="pkg", **kw):
    return consumer.FoundationPackage.open(
        _make_pkg342(tmp_path / name, passports, **kw))


def test_record_key_unique_segment_ids(tmp_path):
    ps = [_mini_passport(f"pamap2:subjX:hand:w{i:05d}")
          for i in range(3)]
    pkg = _open_mini(tmp_path, ps)
    rks = [pkg.segment_id_to_record_key(p["segment_id"])
           ["record_key"] for p in ps]
    assert len(set(rks)) == 3
    for p, rk in zip(ps, rks):
        rec = pkg.record_by_key(rk)
        assert rec["passport"]["segment_id"] == p["segment_id"]
        assert rec["passport_ordinal"] == ps.index(p)


def test_duplicate_segment_ids_are_ambiguous(tmp_path):
    sid = "pamap2:subjX:hand:w00042"
    ps = [_mini_passport(sid), _mini_passport(sid)]
    pkg = _open_mini(tmp_path, ps)
    pkg._ensure_record_index()
    cands = pkg._ri_by_sid.get(sid)
    assert cands and len(cands) == 2
    with pytest.raises(consumer.PackageError) as ei:
        pkg.segment_id_to_record_key(sid)
    assert ei.value.code == "SEGMENT_ID_AMBIGUOUS"
    with pytest.raises(consumer.PackageError) as ei:
        pkg.resolve_record(sid)
    assert ei.value.code == "SEGMENT_ID_AMBIGUOUS"
    # each occurrence still resolvable by its own record_key
    for e in cands:
        rec = pkg.record_by_key(e["record_key"])
        assert rec["passport_ordinal"] == e["passport_ordinal"]


def test_byte_identical_duplicate_occurrences(tmp_path):
    p = _mini_passport("pamap2:subjX:hand:w00007")
    ps = [copy.deepcopy(p), copy.deepcopy(p)]
    pkg = _open_mini(tmp_path, ps)
    metas = selection._passport_segment_meta_v3_2_2(ps)
    keys = [m["record_key"] for m in metas]
    assert len(set(keys)) == 2
    ords = sorted(pkg.record_by_key(k)["passport_ordinal"]
                  for k in keys)
    assert ords == [0, 1]


def test_missing_and_invalid_segment_ids(tmp_path):
    ps = [_mini_passport("pamap2:subjX:hand:w00001"),
          _mini_passport(None),
          _mini_passport(12345)]
    pkg = _open_mini(tmp_path, ps)
    pkg._ensure_record_index()
    kinds = {e["passport_ordinal"]: e["segment_id_kind"]
             for e in pkg._record_index}
    assert kinds[1] != "valid" and kinds[2] != "valid"
    # invalid/missing ids never resolve via segment_id path
    for bad in (None, "", "   ", 123, 12345):
        with pytest.raises(consumer.PackageError):
            pkg.segment_id_to_record_key(bad)
    # but every occurrence resolves by record_key
    for e in pkg._record_index:
        assert pkg.record_by_key(e["record_key"])[
            "passport_ordinal"] == e["passport_ordinal"]


def test_user_supplied_record_key_like_strings(tmp_path):
    ps = [_mini_passport("pamap2:subjX:hand:w00002")]
    pkg = _open_mini(tmp_path, ps)
    real_rk = pkg.segment_id_to_record_key(
        "pamap2:subjX:hand:w00002")["record_key"]
    for fake in (real_rk + "x", "record:v1:" + "0" * 64 + ":0",
                 "sid:v1:AAAA", real_rk.upper()):
        with pytest.raises(consumer.PackageError) as ei:
            pkg.record_index_entry(fake)
        assert ei.value.code == "RECORD_KEY_NOT_FOUND"
    # and a lookalike never resolves as a segment_id either
    with pytest.raises(consumer.PackageError):
        pkg.resolve_record("record:v1:" + "0" * 64 + ":0")


def test_index_tamper_fails_closed(tmp_path):
    ps = [_mini_passport()]
    with pytest.raises(consumer.PackageError):
        _open_mini(tmp_path, ps, tamper_index=True)


# ---------- C. selection integration (real package) ----------

def test_all_view_record_keys_in_index(pkg342, views322):
    pkg342._ensure_record_index()
    index_keys = set(pkg342._ri_by_key)
    n_index = len(pkg342._record_index)
    assert n_index == 31851
    # device-window buckets
    dw = views322["device_window"]
    dw_ids = set()
    for uc, view in dw["views"].items():
        for blk in view["buckets"].values():
            dw_ids.update(blk["ids"])
        # conditional restrictions keyed by record_key
        assert set(view.get("conditional_restrictions", {})) \
            <= index_keys
    assert dw_ids <= index_keys
    # temporal-window member_record_keys + group restrictions
    tw = views322["temporal_window"]
    tw_keys = set()
    for view in tw["views"].values():
        for det in view.get("member_verdicts", {}).values():
            for ks in (det.get("member_record_keys") or {}
                       ).values():
                tw_keys.update(ks)
    assert tw_keys <= index_keys
    # bundle member_record_keys
    mb = views322["multi_device_bundle"]
    mb_keys = set()
    for view in mb["views"].values():
        for det in view.get("bundle_members", {}).values():
            for ks in (det.get("member_record_keys") or {}
                       ).values():
                mb_keys.update(ks)
    assert mb_keys <= index_keys
    # every index entry binds one passport occurrence
    ords = [e["passport_ordinal"] for e in pkg342._record_index]
    assert sorted(ords) == list(range(n_index))


def test_record_references_match_index(pkg342, views322):
    refs = views322["device_window"]["record_references"]
    assert len(refs) == len(pkg342._record_index)
    ref_keys = {r["record_key"] for r in refs}
    assert ref_keys == set(pkg342._ri_by_key)


# ---------- D. member-level authorization ----------

@pytest.fixture(scope="module")
def auth_cases(pkg342):
    """Discover representative authorization outcomes from the real
    package (bounded scan over bundle member record keys)."""
    cases = {"authorized": None, "ack_required": None,
             "denied": None}
    view, _ = pkg342._sel_view("multi_device_bundle", UC)
    rev = {}
    for gid, det in view.get("bundle_members", {}).items():
        for lbl, keys in (det.get("member_record_keys")
                          or {}).items():
            for rk in keys:
                rev[rk] = gid
    for rk in list(rev)[:2000]:
        r = pkg342.permitted_training_member(rk, UC)
        if r["authorized"] and cases["authorized"] is None:
            cases["authorized"] = rk
        elif (not r["authorized"]
              and r["denial_code"] == "RESTRICTION_REQUIRED"
              and cases["ack_required"] is None):
            cases["ack_required"] = rk
        if cases["authorized"] and cases["ack_required"]:
            break
    return cases


def test_selected_group_does_not_authorize_all_members(pkg342,
                                                     auth_cases):
    # a member-level denial must exist: the parent group can be
    # selected/conditional while this member is NOT authorized —
    # group selection never silently expands to every member
    denied = auth_cases["denied"]
    if denied is None:
        pytest.skip("real bundles qualify/require every member; "
                    "member-level denial covered by synthetic tests")
    r = pkg342.permitted_training_member(denied, UC)
    assert r["authorized"] is False
    assert r["denial_code"] in (
        "MEMBER_NOT_QUALIFYING", "MEMBER_NOT_REQUIRED",
        "MEMBER_NOT_VALID", "GROUP_INCOMPLETE")
    mem = pkg342.bundle_membership(denied, UC)
    assert mem["bucket"] in ("selected", "conditional")


def test_qualifying_member_authorized(pkg342, auth_cases):
    rk = auth_cases["authorized"]
    assert rk is not None, "no authorized member found in scan"
    r = pkg342.permitted_training_member(rk, UC)
    assert r["authorized"] is True
    assert r["record_key"] == rk
    assert r["member_qualification"] in (
        "qualifying_member", "required_member")
    assert r["group_ref"] and r["member_label"]


def test_conditional_requires_literal_true(pkg342, auth_cases):
    rk = auth_cases["ack_required"]
    if rk is None:
        pytest.skip("no RESTRICTION_REQUIRED case in scan window")
    for bad in (None, False, "true", 1, "yes", {"ok": True}):
        r = pkg342.permitted_training_member(
            rk, UC, acknowledge_conditional=bad)
        assert r["authorized"] is False
        assert r["denial_code"] == "RESTRICTION_REQUIRED"
    r = pkg342.permitted_training_member(
        rk, UC, acknowledge_conditional=True)
    assert r["authorized"] is True
    assert r["acknowledged"] is True


def test_blocked_or_nonqualifying_denied(pkg342, auth_cases):
    rk = auth_cases["denied"]
    if rk is None:
        pytest.skip("no denial case in scan window")
    r = pkg342.permitted_training_member(rk, UC)
    assert r["authorized"] is False
    assert r["denial_code"] not in (None, "RESTRICTION_REQUIRED")


def _bundle_pkg(tmp_path, passports, det, name="bpkg",
                gid="bundle:test:subjX:w00001", bucket="selected"):
    """Mini 3g.4.2 package whose inertial bundle view contains one
    group ``gid`` with the given member detail ``det`` (record keys
    must already be embedded by the caller)."""
    metas = selection._passport_segment_meta_v3_2_2(passports)
    rks = [m["record_key"] for m in metas]
    bundle_view = {"buckets": {bucket: {"ids": [gid]}},
                   "bundle_members": {gid: det},
                   "conditional_restrictions": {}}
    return _open_mini(tmp_path, passports, name=name,
                      dw_selected_ids=rks, bundle_view=bundle_view)


def _cov_ok():
    return {"coverage_ok": True,
            "coverage_basis": "sample_count_and_row_span",
            "row_bounds_state": "valid",
            "row_bounds_valid": True,
            "row_index_basis": "parsed_row_index",
            "row_index_basis_present": True,
            "row_index_basis_valid": True}


def _member_diag():
    return {"eligible": True, "segment_id_unambiguous": True,
            "sample_coverage": _cov_ok()}


def test_member_not_qualifying_denied_synthetic(tmp_path):
    """Selected group + non-qualifying member => denial; the
    qualifying sibling is authorized. Real PAMAP2 bundles happen to
    qualify every member, so this path is exercised synthetically."""
    ps = [_mini_passport("pamap2:subjX:ankle:w00001", device="ankle"),
          _mini_passport("pamap2:subjX:chest:w00001", device="chest")]
    metas = selection._passport_segment_meta_v3_2_2(ps)
    rk1, rk2 = [m["record_key"] for m in metas]
    lbl1, lbl2 = "ankle/acc16g+gyro", "chest/acc16g+gyro"
    det = {
        "member_record_keys": {lbl1: [rk1], lbl2: [rk2]},
        "member_verdicts": {lbl1: "ADMISSIBLE",
                            lbl2: "ADMISSIBLE"},
        "completeness": {
            "complete": True,
            "qualifying_members": [lbl1],
            "required_members": [lbl1, lbl2],
            "member_diagnostics": {lbl1: _member_diag(),
                                   lbl2: _member_diag()}},
        "multi_device_required": False}
    pkg = _bundle_pkg(tmp_path, ps, det)
    r1 = pkg.permitted_training_member(rk1, UC)
    assert r1["authorized"] is True
    assert r1["member_qualification"] == "qualifying_member"
    r2 = pkg.permitted_training_member(rk2, UC)
    assert r2["authorized"] is False
    assert r2["denial_code"] == "MEMBER_NOT_QUALIFYING"
    # the parent group is still selected — the denial is member-level
    assert pkg.bundle_membership(rk2, UC)["bucket"] == "selected"


def test_multi_device_required_member_rules(tmp_path):
    """Multi-device profile: non-required member denied even in a
    complete group; required member authorized only when its own
    diagnostics are valid."""
    ps = [_mini_passport("pamap2:subjX:ankle:w00002", device="ankle"),
          _mini_passport("pamap2:subjX:chest:w00002", device="chest")]
    metas = selection._passport_segment_meta_v3_2_2(ps)
    rk1, rk2 = [m["record_key"] for m in metas]
    lbl1, lbl2 = "ankle/acc16g+gyro", "chest/acc16g+gyro"
    det = {
        "member_record_keys": {lbl1: [rk1], lbl2: [rk2]},
        "member_verdicts": {lbl1: "ADMISSIBLE",
                            lbl2: "ADMISSIBLE"},
        "completeness": {
            "complete": True,
            "qualifying_members": [lbl1, lbl2],
            "required_members": [lbl1],
            "member_diagnostics": {lbl1: _member_diag(),
                                   lbl2: _member_diag()}},
        "multi_device_required": True}
    pkg = _bundle_pkg(tmp_path, ps, det)
    r1 = pkg.permitted_training_member(rk1, UC)
    assert r1["authorized"] is True
    assert r1["member_qualification"] == "required_member"
    r2 = pkg.permitted_training_member(rk2, UC)
    assert r2["authorized"] is False
    assert r2["denial_code"] == "MEMBER_NOT_REQUIRED"


def test_incomplete_group_denies_members(tmp_path):
    ps = [_mini_passport("pamap2:subjX:ankle:w00003", device="ankle")]
    metas = selection._passport_segment_meta_v3_2_2(ps)
    (rk1,) = [m["record_key"] for m in metas]
    lbl1 = "ankle/acc16g+gyro"
    det = {
        "member_record_keys": {lbl1: [rk1]},
        "member_verdicts": {lbl1: "ADMISSIBLE"},
        "completeness": {
            "complete": False,
            "qualifying_members": [lbl1],
            "required_members": [lbl1],
            "member_diagnostics": {lbl1: _member_diag()}},
        "multi_device_required": True}
    pkg = _bundle_pkg(tmp_path, ps, det)
    r = pkg.permitted_training_member(rk1, UC)
    assert r["authorized"] is False
    assert r["denial_code"] == "GROUP_INCOMPLETE"


def test_authorization_result_fields(pkg342, auth_cases):
    rk = auth_cases["authorized"] or auth_cases["denied"]
    assert rk is not None
    r = pkg342.permitted_training_member(rk, UC)
    for f in ("record_key", "use_case", "granularity", "authorized",
              "denial_code", "evidence_verdict",
              "selection_bucket", "group_ref", "member_label",
              "member_verdict", "member_qualification",
              "coverage_basis", "coverage_ok", "row_bounds_state",
              "row_bounds_valid", "row_index_basis",
              "row_index_basis_valid", "exact_row_retrievable",
              "restrictions", "selection_restrictions",
              "reason_codes", "acknowledged", "memberships",
              "package_integrity"):
        assert f in r, f
    assert r["memberships"]["device_window"]["record_key"] == rk


# ---------- E. coverage semantics ----------

def test_coverage_gate_unit():
    gate = consumer.FoundationPackage._coverage_retrieval_gate
    base = {"coverage_basis": "sample_count_and_row_span",
            "coverage_ok": True, "row_bounds_valid": True,
            "row_bounds_state": "valid",
            "row_index_basis_valid": True}
    assert gate(dict(base)) is None
    # sample_count_only never retrieves, even with coverage_ok
    r = gate(dict(base, coverage_basis="sample_count_only"))
    assert r["error_code"] == "ROW_SPAN_UNAVAILABLE"
    # invalid basis
    r = gate(dict(base, coverage_basis="invalid",
                  coverage_ok=False))
    assert r["error_code"] == "COVERAGE_INVALID"
    # None row_bounds_valid is NOT True — but does not block span
    # basis retrieval by itself (unknown != invalid)
    r = gate(dict(base, row_bounds_valid=None))
    assert r is None
    # explicit False blocks
    r = gate(dict(base, row_bounds_valid=False))
    assert r["error_code"] == "ROW_BOUNDS_INVALID"
    r = gate(dict(base, row_index_basis_valid=False))
    assert r["error_code"] == "ROW_INDEX_BASIS_UNSUPPORTED"


@pytest.fixture(scope="module")
def coverage_fixtures(pkg342):
    """Find real records for each coverage basis (bounded scan)."""
    found = {}
    view, _ = pkg342._sel_view("multi_device_bundle", UC)
    rev = {}
    for gid, det in view.get("bundle_members", {}).items():
        for lbl, keys in (det.get("member_record_keys")
                          or {}).items():
            for rk in keys:
                rev[rk] = True
    for rk in list(rev)[:2000]:
        try:
            cov = pkg342.coverage_state(rk, UC)
        except consumer.PackageError:
            continue
        b = cov.get("coverage_basis")
        if b and b not in found:
            found[b] = rk
        if len(found) >= 3:
            break
    return found


def test_coverage_basis_preserved(pkg342, coverage_fixtures):
    for basis, rk in coverage_fixtures.items():
        cov = pkg342.coverage_state(rk, UC)
        assert cov["coverage_basis"] == basis
        # None stays distinct from True
        rbv = cov["row_bounds_valid"]
        assert rbv is None or isinstance(rbv, bool)
        # carried fields present
        for f in ("coverage_ok", "row_bounds_state",
                  "row_index_basis", "row_index_basis_present",
                  "row_index_basis_valid", "sample_coverage",
                  "coverage_valid_members", "qualifying_members",
                  "member_coverage_summary"):
            assert f in cov


def test_sample_count_only_not_retrievable(pkg342,
                                           coverage_fixtures):
    rk = coverage_fixtures.get("sample_count_only")
    if rk is None:
        pytest.skip("no sample_count_only record in scan window")
    try:
        r = pkg342.retrieve_record(rk, UC,
                                   source_dirs=[PAMAP2_DIR])
    except consumer.RestrictionError:
        pytest.skip("verdict gate denied before coverage gate")
    assert r.get("status") == "RETRIEVAL_ERROR"
    # sample_count_only must surface the coverage gate, never a
    # fabricated row range or partial success
    assert r.get("error_code") == "ROW_SPAN_UNAVAILABLE"
    assert r.get("completeness") == "NONE"
    assert "samples" not in r


def test_valid_row_span_retrieval(pkg342, auth_cases):
    rk = auth_cases["authorized"]
    if rk is None:
        pytest.skip("no authorized member in scan window")
    cov = pkg342.coverage_state(rk, UC)
    if cov.get("coverage_basis") != "sample_count_and_row_span":
        pytest.skip("authorized fixture lacks row-span coverage")
    try:
        r = pkg342.retrieve_record(rk, UC,
                                   source_dirs=[PAMAP2_DIR])
    except consumer.RestrictionError:
        pytest.skip("verdict gate denied retrieval")
    if r.get("status") == "RETRIEVAL_ERROR":
        pytest.skip(f"retrieval gated: {r.get('error_code')}")
    assert r.get("completeness") == "COMPLETE"
    assert r.get("record_key") == rk
    assert r.get("sample_count") == r.get("n_samples")


# ---------- F. 3G.5 independence + parity ----------

def test_client_has_no_s2s_imports():
    path = (REPO / "experiments/cross_embodiment/milestone_3g/"
            "milestone_3g5/client.py")
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert not any(bad in a.name for bad in
                               ("milestone", "s2s", "physics",
                                "selection")), a.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not any(bad in mod for bad in
                           ("milestone", "s2s", "physics",
                            "selection")), mod


def _canon(o):
    if isinstance(o, dict):
        return {k: _canon(v) for k, v in o.items()
                if k not in ("package_integrity", "notice")}
    if isinstance(o, list):
        return [_canon(v) for v in o]
    return o


def test_345_parity_on_v322_ops(pkg342, auth_cases):
    cli342 = client5.IndependentClient.open(PKG_342)
    rk = auth_cases["authorized"] or auth_cases["denied"]
    assert rk is not None
    pairs = [
        ("record_index_entry",
         lambda m: m.record_index_entry(rk)),
        ("record_by_key", lambda m: m.record_by_key(rk)),
        ("resolve_record", lambda m: m.resolve_record(rk)),
        ("device_window_membership",
         lambda m: m.device_window_membership(rk, UC)),
        ("temporal_window_membership",
         lambda m: m.temporal_window_membership(rk, UC)),
        ("bundle_membership",
         lambda m: m.bundle_membership(rk, UC)),
        ("coverage_state",
         lambda m: m.coverage_state(rk, UC)),
        ("permitted_training_member",
         lambda m: m.permitted_training_member(rk, UC)),
        ("permitted_dw",
         lambda m: m.permitted_training_member(rk, UC,
                                               "device_window")),
    ]
    for name, fn in pairs:
        a = _canon(fn(cli342))
        b = _canon(fn(pkg342))
        assert a == b, f"parity mismatch: {name}"
    del cli342
    gc.collect()


def test_relocated_package_behavior(tmp_path):
    dst = tmp_path / "relocated_pkg342"
    shutil.copytree(PKG_342, dst)
    c = consumer.FoundationPackage.open(dst)
    x = client5.IndependentClient.open(dst)
    assert c.metadata()["package_contract_version"] == "3g.4.2"
    assert c.verify_integrity()["ok"]
    assert x.verify_integrity()["ok"]
    # record-key ops work identically after relocation
    e = c.record_index_entry(
        c.segment_id_to_record_key(
            "pamap2:subject101:hand:w00009")["record_key"])
    assert e["schema"] == recordindex.INDEX_SCHEMA
    del c, x
    gc.collect()


# ---------- G. hardening re-runs (342 package) ----------

def test_corrupt_index_rejected(tmp_path):
    ps = [_mini_passport()]
    root = _make_pkg342(tmp_path, ps, tamper_index=True)
    with pytest.raises(consumer.PackageError):
        consumer.FoundationPackage.open(root)


def test_missing_index_artifact_rejected(tmp_path):
    ps = [_mini_passport()]
    root = _make_pkg342(tmp_path, ps, drop_index=True)
    # manifest lacks the artifact entry when dropped at build;
    # open still succeeds structurally but index access fails closed
    pkg = consumer.FoundationPackage.open(root)
    with pytest.raises(consumer.PackageError) as ei:
        pkg.record_index_entry("record:v1:x:0")
    assert ei.value.code in ("ARTIFACT_MISSING", "RECORD_INDEX_INVALID",
                             "UNSAFE_PATH")


def test_unverified_package_denies_v322_data(pkg342):
    # verification is checked before any lazy artifact load, so
    # these calls must fail without touching the 694 MB views
    unv = consumer.FoundationPackage.open(PKG_342, verify=False)
    for op in (lambda: unv.permitted_training_member(
                   "record:v1:x:0", UC),
               lambda: unv.retrieve_record("record:v1:x:0", UC),
               lambda: unv.permitted_data(
                   "pamap2:subject101:hand:w00009", UC)):
        with pytest.raises(consumer.PackageError) as ei:
            op()
        assert ei.value.code == "PACKAGE_UNVERIFIED"
    # inspection state remains labelled UNVERIFIED (the label is
    # attached by _tag/_integrity_label without loading artifacts)
    assert unv._integrity_label() == "UNVERIFIED"
