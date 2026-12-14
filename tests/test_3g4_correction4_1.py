"""Correction 4.1 tests — package contract 3g.4.3 fail-closed
hardening: strict coverage gate, fail-closed member authorization,
training-retrieval authorization, index-v2 record binding, and
deterministic gzip artifacts."""

import gzip
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from experiments.cross_embodiment.milestone_3g.milestone_3g4 import (
    consumer, recordindex)
from experiments.cross_embodiment.milestone_3g.milestone_3g5 import (
    client as client5)
import test_3g4_correction4 as c4

M3G4 = REPO / "experiments" / "cross_embodiment" / "milestone_3g" / \
    "milestone_3g4"
PKG_343 = M3G4 / "s2s_foundation_package_3g4_3"
UC = c4.UC


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def pkg343():
    return consumer.FoundationPackage.open(PKG_343)


@pytest.fixture(scope="module")
def cli343(tmp_path_factory):
    d = tmp_path_factory.mktemp("cli343")
    dst = d / "pkg"
    shutil.copytree(PKG_343, dst)
    return client5.IndependentClient.open(dst)


def _v2_entries(metas, passports, refs):
    """Index-v2 entries for synthetic passports (same binding code
    path as the real builder)."""
    entries = []
    for m, ref, rec in zip(metas, refs, passports):
        e = recordindex._index_entry(m, ref)
        e["content_hash"] = ref["content_hash"]
        e["schema"] = recordindex.INDEX2_SCHEMA
        e["exported_record_sha256"] = \
            recordindex.exported_record_sha256(rec)
        entries.append(e)
    return entries


def _make_pkg343(tmp_path, passports, *, views_doc=None,
                 index_mutate=None, contract_version="3g.4.3"):
    """Minimal 3g.4.3 package: real index-v2 builder path."""
    root = tmp_path / "pkg343"
    root.mkdir(parents=True, exist_ok=True)
    arts = []

    def add(rel, write_fn, schema, n):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        write_fn(p)
        arts.append({"path": rel, "sha256": _sha(p),
                     "schema": schema, "n_records": n})

    add("passports/passports_v2.jsonl.gz",
        lambda p: c4._write_jsonl_gz(p, passports), "3g.2.0",
        len(passports))
    add("views/corpus_views_v2.json",
        lambda p: p.write_text(json.dumps({"views": {}})),
        "3g.2.selection.v1", None)

    metas = __import__(
        "experiments.cross_embodiment.milestone_3g.selection",
        fromlist=["x"])._passport_segment_meta_v3_2_2(passports)
    refs = [{"record_key": m["record_key"],
             "segment_id": m["segment_id"],
             "segment_id_kind": m["segment_id_kind"],
             "segment_id_type": m["segment_id_type"],
             "segment_id_status": m["segment_id_status"],
             "segment_id_input": m["segment_id_input"],
             "content_hash": m["content_hash"],
             "kind": "passport", "type": "evidence_passport",
             "input": "passports_v2"} for m in metas]
    if views_doc is None:
        views_doc = c4._v322_views_doc(refs)
    elif callable(views_doc):
        views_doc = views_doc(refs)
    add("views/corpus_views_v3_2_2.json",
        lambda p: p.write_text(json.dumps(views_doc)),
        "3g.2.selection.v3.2.2", None)

    entries = _v2_entries(metas, passports, refs)
    if index_mutate:
        entries = index_mutate(entries)
    idx_rel = f"passports/{recordindex.INDEX2_FILENAME}"
    recordindex.write_index(root / idx_rel, entries)
    add(idx_rel, lambda p: None, recordindex.INDEX2_SCHEMA,
        len(entries))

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
        if rel.endswith(".jsonl.gz") or rel.endswith(".gz"):
            add(rel, lambda p: c4._write_jsonl_gz(p, []), schema, n)
        else:
            add(rel, lambda p: p.write_text(json.dumps({})),
                schema, n)

    (root / "SOURCE_POINTERS.json").write_text(json.dumps({
        "schema": "3g.4.0/source_pointers_v1",
        "dataset_id": "pamap2", "subjects": []}))
    arts.append({"path": "SOURCE_POINTERS.json",
                 "sha256": _sha(root / "SOURCE_POINTERS.json"),
                 "schema": "3g.4.0/source_pointers_v1",
                 "n_records": 0})
    (root / "manifest.json").write_text(json.dumps({
        "package_contract_version": contract_version,
        "artifacts": arts}, indent=1, sort_keys=True))
    return root


def _open_pkg(root):
    return consumer.FoundationPackage.open(root)


# ---------- version / schema allowlists ----------

def test_supported_versions_include_343():
    assert "3g.4.3" in consumer.SUPPORTED_PACKAGE_VERSIONS
    assert "3g.4.3" in client5.EXPECTED_CONTRACT_VERSIONS
    assert recordindex.INDEX2_SCHEMA in \
        consumer.SUPPORTED_ARTIFACT_SCHEMAS
    assert recordindex.INDEX2_SCHEMA in client5.SUPPORTED_ARTIFACT_SCHEMAS


def test_unknown_version_still_rejected(tmp_path):
    p = _make_pkg343(tmp_path, [c4._mini_passport()],
                     contract_version="3g.4.9")
    with pytest.raises(consumer.PackageError) as ei:
        _open_pkg(p)
    assert ei.value.code == "UNSUPPORTED_PACKAGE_VERSION"


# ---------- strict coverage gate (10 synthetic cases) ----------

def _cov(**kw):
    base = {"coverage_basis": "sample_count_and_row_span",
            "coverage_ok": True, "row_bounds_state": "valid",
            "row_bounds_valid": True,
            "row_index_basis": "parsed_row_index",
            "row_index_basis_valid": True}
    base.update(kw)
    return base


@pytest.mark.parametrize("cov,code", [
    ({}, "COVERAGE_BASIS_MISSING"),
    ({"coverage_basis": "future_basis_v9"}, "COVERAGE_BASIS_UNKNOWN"),
    (_cov(coverage_basis="sample_count_only"),
     "ROW_SPAN_UNAVAILABLE"),
    (_cov(coverage_basis="invalid"), "COVERAGE_INVALID"),
    (_cov(row_bounds_valid=None), "ROW_BOUNDS_UNAVAILABLE"),
    (_cov(row_bounds_valid=False), "ROW_BOUNDS_UNAVAILABLE"),
    (_cov(row_bounds_state="missing"), "ROW_BOUNDS_UNAVAILABLE"),
    (_cov(coverage_ok=False), "COVERAGE_INVALID"),
    (_cov(row_index_basis="raw_offset"),
     "ROW_INDEX_BASIS_UNSUPPORTED"),
    (_cov(row_index_basis_valid=None),
     "ROW_INDEX_BASIS_UNSUPPORTED"),
    (_cov(coverage_ok=1), "COVERAGE_INVALID"),
])
def test_strict_coverage_gate_denies(cov, code):
    gate = consumer.FoundationPackage._coverage_retrieval_gate_strict(
        cov)
    assert gate is not None and gate["status"] == "RETRIEVAL_ERROR"
    assert gate["error_code"] == code
    gate5 = client5.IndependentClient._coverage_retrieval_gate_strict(
        cov)
    assert gate5 is not None


def test_strict_coverage_gate_allows_valid():
    assert consumer.FoundationPackage \
        ._coverage_retrieval_gate_strict(_cov()) is None
    assert client5.IndependentClient \
        ._coverage_retrieval_gate_strict(_cov()) is None


# ---------- fail-closed member authorization ----------

LBL = "dev/stream"


def _bundle_det(rk, member_diag=None, qualifying=None,
                complete=True, required=None,
                member_verdicts=None, multi_device_required=False):
    """bundle_members[gid] detail dict (consumer contract shape)."""
    md = member_diag if member_diag is not None else {
        LBL: {"role": "required", "eligible": True,
              "segment_id_unambiguous": True,
              "sample_coverage": {"coverage_ok": True,
                                  "coverage_basis":
                                      "sample_count_and_row_span"},
              "record_keys": [rk]}}
    return {
        "member_record_keys": {lbl: d.get("record_keys", [])
                               for lbl, d in md.items()},
        "member_verdicts": member_verdicts or {LBL: "ADMISSIBLE"},
        "member_roles": {lbl: "required" for lbl in md},
        "member_streams": {},
        "multi_device_required": multi_device_required,
        "completeness": {
            "complete": complete,
            "qualifying_members":
                qualifying if qualifying is not None else [LBL],
            "required_members":
                required if required is not None else [],
            "member_diagnostics": md}}


def _uc_bundle_view(det, bucket="selected"):
    return {"bundle_members": {"bundle:g1": det},
            "buckets": {bucket: {"ids": ["bundle:g1"]}},
            "conditional_restrictions": {}}


def _views_with_bundle(bundle_det_builder):
    """bundle_det_builder(rk) -> det; returns views_doc callable."""
    def build(refs):
        ids = [r["record_key"] for r in refs]
        doc = c4._v322_views_doc(refs, dw_selected_ids=ids)
        rk = ids[0] if ids else "record:v1:x:0"
        doc["multi_device_bundle"]["views"][UC] = \
            _uc_bundle_view(bundle_det_builder(rk))
        return doc
    return build


def test_member_authz_missing_diagnostics_denies(tmp_path):
    def b(rk):
        d = _bundle_det(rk)
        d["completeness"]["member_diagnostics"] = {}
        return d
    root = _make_pkg343(
        tmp_path, [c4._mini_passport()],
        views_doc=_views_with_bundle(b))
    pkg = _open_pkg(root)
    pkg._ensure_record_index()
    rk = next(iter(pkg._ri_by_key))
    res = pkg.permitted_training_member(rk, UC, "multi_device_bundle")
    assert res["authorized"] is False
    assert res["denial_code"] == "MEMBER_DIAGNOSTICS_UNAVAILABLE"


def test_member_authz_missing_qualifying_members_denies(tmp_path):
    def b(rk):
        d = _bundle_det(rk)
        del d["completeness"]["qualifying_members"]
        return d
    root = _make_pkg343(tmp_path, [c4._mini_passport()],
                        views_doc=_views_with_bundle(b))
    pkg = _open_pkg(root)
    pkg._ensure_record_index()
    rk = next(iter(pkg._ri_by_key))
    res = pkg.permitted_training_member(rk, UC, "multi_device_bundle")
    assert res["authorized"] is False
    assert res["denial_code"] == "MEMBER_QUALIFICATION_UNAVAILABLE"


def test_member_authz_missing_required_members_denies(tmp_path):
    def b(rk):
        d = _bundle_det(rk, multi_device_required=True)
        del d["completeness"]["required_members"]
        return d
    root = _make_pkg343(tmp_path, [c4._mini_passport()],
                        views_doc=_views_with_bundle(b))
    pkg = _open_pkg(root)
    pkg._ensure_record_index()
    rk = next(iter(pkg._ri_by_key))
    res = pkg.permitted_training_member(rk, UC, "multi_device_bundle")
    assert res["authorized"] is False
    assert res["denial_code"] == "MEMBER_QUALIFICATION_UNAVAILABLE"


def test_member_authz_missing_member_record_keys_denies(tmp_path):
    def b(rk):
        d = _bundle_det(rk)
        d["member_record_keys"] = {}
        return d
    root = _make_pkg343(tmp_path, [c4._mini_passport()],
                        views_doc=_views_with_bundle(b))
    pkg = _open_pkg(root)
    pkg._ensure_record_index()
    rk = next(iter(pkg._ri_by_key))
    # missing member_record_keys removes the record from group
    # membership entirely -> typed fail-closed error
    with pytest.raises(consumer.PackageError) as ei:
        pkg.permitted_training_member(rk, UC, "multi_device_bundle")
    assert ei.value.code == "SELECTION_MEMBERSHIP_UNAVAILABLE"


def test_member_authz_missing_group_view_denies(tmp_path):
    """No bundle view at all -> group membership unavailable."""
    p = c4._mini_passport()
    def vb(refs):
        return c4._v322_views_doc(
            refs, dw_selected_ids=[r["record_key"] for r in refs])
    root = _make_pkg343(tmp_path, [p], views_doc=vb)
    pkg = _open_pkg(root)
    pkg._ensure_record_index()
    rk = next(iter(pkg._ri_by_key))
    with pytest.raises(consumer.PackageError) as ei:
        pkg.permitted_training_member(rk, UC, "multi_device_bundle")
    assert ei.value.code == "SELECTION_MEMBERSHIP_UNAVAILABLE"


def test_member_qualification_never_none_when_authorized(tmp_path):
    root = _make_pkg343(
        tmp_path, [c4._mini_passport()],
        views_doc=_views_with_bundle(lambda rk: _bundle_det(rk)))
    pkg = _open_pkg(root)
    pkg._ensure_record_index()
    rk = next(iter(pkg._ri_by_key))
    res = pkg.permitted_training_member(rk, UC, "multi_device_bundle")
    if res["authorized"]:
        assert res["member_qualification"] is not None


# ---------- temporal-window qualification ----------

def test_temporal_window_requires_bundle_qualification(tmp_path):
    """Temporal selected + ADMISSIBLE + member of group, but bundle
    qualification absent -> authorized=False (no silent
    member_verdict_only downgrade)."""
    p = c4._mini_passport()

    def vb(refs):
        ids = [r["record_key"] for r in refs]
        rk = ids[0]
        doc = c4._v322_views_doc(refs, dw_selected_ids=ids)
        # temporal view: record is a member, group selected
        doc["temporal_window"]["views"][UC] = {
            "member_verdicts": {"tw:g1": {
                "member_record_keys": {LBL: [rk]},
                "member_verdicts": {LBL: "ADMISSIBLE"},
                "member_roles": {}, "member_streams": {},
                "completeness": None}},
            "buckets": {"selected": {"ids": ["tw:g1"]}},
            "conditional_restrictions": {}}
        # bundle view: record is a member but NOT qualifying
        doc["multi_device_bundle"]["views"][UC] = \
            _uc_bundle_view(_bundle_det(rk, qualifying=[]))
        return doc
    root = _make_pkg343(tmp_path, [p], views_doc=vb)
    pkg = _open_pkg(root)
    pkg._ensure_record_index()
    rk = next(iter(pkg._ri_by_key))
    res = pkg.permitted_training_member(rk, UC, "temporal_window")
    assert res["authorized"] is False


# ---------- index v2 adversarial binding ----------

def _idx_pkg(tmp_path, mutate):
    ps = [c4._mini_passport(sid="s1"), c4._mini_passport(sid="s2")]
    return _make_pkg343(tmp_path, ps, index_mutate=mutate)


def test_index_v2_swap_ordinals_fails(tmp_path):
    def mut(entries):
        if len(entries) >= 2:
            entries[0]["passport_ordinal"], \
                entries[1]["passport_ordinal"] = \
                entries[1]["passport_ordinal"], \
                entries[0]["passport_ordinal"]
        return entries
    root = _idx_pkg(tmp_path, mut)
    pkg = _open_pkg(root)
    with pytest.raises(consumer.PackageError) as ei:
        pkg._ensure_record_index()
    assert ei.value.code == "RECORD_INDEX_INVALID"


def test_index_v2_duplicate_ordinal_fails(tmp_path):
    def mut(entries):
        entries[0]["passport_ordinal"] = entries[0][
            "passport_ordinal"]
        if len(entries) > 1:
            entries[1]["passport_ordinal"] = entries[0][
                "passport_ordinal"]
        return entries
    root = _idx_pkg(tmp_path, mut)
    pkg = _open_pkg(root)
    with pytest.raises(consumer.PackageError):
        pkg._ensure_record_index()


def test_index_v2_delete_row_fails(tmp_path):
    root = _idx_pkg(tmp_path, lambda e: e[:-1])
    pkg = _open_pkg(root)
    with pytest.raises(consumer.PackageError):
        pkg._ensure_record_index()


def test_index_v2_bad_record_hash_fails(tmp_path):
    def mut(entries):
        entries[0]["exported_record_sha256"] = "0" * 64
        return entries
    root = _idx_pkg(tmp_path, mut)
    pkg = _open_pkg(root)
    with pytest.raises(consumer.PackageError) as ei:
        pkg._ensure_record_index()
    assert ei.value.code == "RECORD_INDEX_INVALID"


def test_index_v2_altered_passport_fails(tmp_path):
    """Change a passport field without updating the index -> the
    exported_record_sha256 binding must fail."""
    p1 = c4._mini_passport(sid="s1")
    p2 = c4._mini_passport(sid="s2")
    root = tmp_path / "pkgx"
    # build normally then tamper passport post-manifest is caught by
    # hash; instead tamper BEFORE manifest by rebuilding manually:
    root = _make_pkg343(tmp_path, [p1, p2])
    # rewrite passports file with altered record, fix manifest hash
    recs = [json.loads(l) for l in gzip.open(
        root / "passports/passports_v2.jsonl.gz", "rt")]
    recs[0]["scope"]["device"] = "tampered"
    c4._write_jsonl_gz(root / "passports/passports_v2.jsonl.gz",
                       recs)
    man = json.loads((root / "manifest.json").read_text())
    for a in man["artifacts"]:
        if a["path"].endswith("passports_v2.jsonl.gz"):
            a["sha256"] = _sha(
                root / "passports/passports_v2.jsonl.gz")
    (root / "manifest.json").write_text(json.dumps(man))
    pkg = _open_pkg(root)
    with pytest.raises(consumer.PackageError) as ei:
        pkg._ensure_record_index()
    assert ei.value.code == "RECORD_INDEX_INVALID"


# ---------- deterministic gzip ----------

def test_deterministic_gzip_index(tmp_path):
    p = c4._mini_passport()
    metas = __import__(
        "experiments.cross_embodiment.milestone_3g.selection",
        fromlist=["x"])._passport_segment_meta_v3_2_2([p])
    refs = [{"record_key": m["record_key"],
             "segment_id": m["segment_id"],
             "segment_id_kind": m["segment_id_kind"],
             "segment_id_type": m["segment_id_type"],
             "segment_id_status": m["segment_id_status"],
             "segment_id_input": m["segment_id_input"],
             "content_hash": m["content_hash"],
             "kind": "passport", "type": "evidence_passport",
             "input": "passports_v2"} for m in metas]
    entries = _v2_entries(metas, [p], refs)
    a = tmp_path / "a.jsonl.gz"
    b = tmp_path / "b.jsonl.gz"
    recordindex.write_index(a, entries)
    time.sleep(1.1)
    recordindex.write_index(b, entries)
    assert a.read_bytes() == b.read_bytes()
    assert _sha(a) == _sha(b)


def test_deterministic_passport_export(tmp_path):
    from experiments.cross_embodiment.milestone_3g.milestone_3g4 \
        import export
    src = REPO / "experiments/cross_embodiment/milestone_3g/" \
        "outputs/v2/passports_v2.jsonl.gz"
    if not src.exists():
        pytest.skip("source passports absent")
    a = tmp_path / "a.jsonl.gz"
    b = tmp_path / "b.jsonl.gz"
    export.export_passports_deterministic(src, a)
    time.sleep(1.1)
    export.export_passports_deterministic(src, b)
    assert a.read_bytes() == b.read_bytes()
    assert _sha(a) == _sha(b)


# ---------- retrieval authorization ----------

def test_retrieve_training_record_denies_without_membership(tmp_path):
    """v3.4.3 training retrieval on a record absent from group views
    must fail closed (TRAINING_AUTHORIZATION_DENIED), and unknown
    granularity raises."""
    p = c4._mini_passport()
    root = _make_pkg343(tmp_path, [p])
    pkg = _open_pkg(root)
    pkg._ensure_record_index()
    rk = next(iter(pkg._ri_by_key))
    with pytest.raises(consumer.PackageError) as ei:
        pkg.retrieve_training_record(rk, UC, "bogus_granularity")
    assert ei.value.code == "GRANULARITY_UNKNOWN"
    # record absent from all selection views -> typed fail-closed
    # error (never rows)
    with pytest.raises(consumer.PackageError) as ei:
        pkg.retrieve_training_record(rk, UC, "device_window")
    assert ei.value.code == "SELECTION_MEMBERSHIP_UNAVAILABLE"
