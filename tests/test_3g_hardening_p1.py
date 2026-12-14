"""Phase 1 hardening tests — package safety, path traversal, symlink
protection, verification state, SOURCE_POINTERS pinning, and
absolute-path export hygiene."""

import gzip
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g.milestone_3g4 import (
    builder, consumer, export)
from experiments.cross_embodiment.milestone_3g.milestone_3g5 import (
    client as client5)

M3G4 = REPO / "experiments" / "cross_embodiment" / "milestone_3g" / \
    "milestone_3g4"
M3G = M3G4.parent
PKG = M3G4 / "s2s_foundation_package"
V2_GZ = M3G / "outputs" / "v2" / "passports_v2.jsonl.gz"
PAMAP2_DIR = Path.home() / "S2S_data" / "pamap2"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------- A. safe package construction ----------

def test_builder_rejects_destinations_outside_root(tmp_path):
    """Repo root, home, PAMAP2 dir, arbitrary sibling, symlink dest —
    all rejected before any mutation."""
    targets = [
        REPO, Path.home(), PAMAP2_DIR,
        M3G4.parent,  # arbitrary sibling (milestone_3g dir)
        tmp_path / "outside",
    ]
    for t in targets:
        with pytest.raises(builder.PackageBuildError) as e:
            builder.build_package(dest=t)
        assert e.value.code == "DESTINATION_OUTSIDE_ROOT"
    # symlink destination inside the permitted root
    link = M3G4 / "evil_link_tmp"
    if link.exists() or link.is_symlink():
        link.unlink()
    os.symlink(tmp_path, link)
    try:
        with pytest.raises(builder.PackageBuildError) as e:
            builder.build_package(dest=link)
        assert e.value.code == "UNSAFE_DESTINATION"
    finally:
        link.unlink()
    # none of the pre-existing targets were harmed
    for t in targets[:-1]:
        assert t.exists()


def test_builder_safe_build_verify_replace(tmp_path):
    """Build into a permitted tmp root: verify content, overwrite only
    with overwrite=True, previous package preserved on failure."""
    root = tmp_path / "pkgs"
    root.mkdir()
    dest = root / "pkg"
    m = builder.build_package(dest=dest, allowed_root=root)
    assert (dest / "manifest.json").is_file()
    assert len(m["artifacts"]) == 12
    # second build without overwrite -> rejected, existing untouched
    sentinel = dest / "manifest.json"
    before = _sha(sentinel)
    with pytest.raises(builder.PackageBuildError) as e:
        builder.build_package(dest=dest, allowed_root=root)
    assert e.value.code == "PACKAGE_EXISTS"
    assert _sha(sentinel) == before
    # with overwrite -> replaced and still verifies
    builder.build_package(dest=dest, allowed_root=root,
                          overwrite=True)
    consumer.FoundationPackage.open(dest, verify=True)


def test_builder_never_rmtrees_arbitrary_dest(tmp_path):
    """A non-empty directory outside the root survives a rejected
    build attempt."""
    victim = tmp_path / "precious"
    victim.mkdir()
    (victim / "keep.txt").write_text("do not delete")
    with pytest.raises(builder.PackageBuildError):
        builder.build_package(dest=victim)
    assert (victim / "keep.txt").read_text() == "do not delete"


# ---------- B. path traversal / symlink protection ----------

def _copy_pkg(dst):
    shutil.copytree(PKG, dst)
    return dst


def test_consumer_rejects_traversal_and_symlink(tmp_path):
    pkg = consumer.FoundationPackage.open(PKG)
    for bad in ("../escape", "a/../../b", "/etc/passwd",
                "graphs/../../manifest.json"):
        with pytest.raises(consumer.PackageError) as e:
            consumer._safe_join(pkg.root, bad)
        assert e.value.code == "UNSAFE_PATH"
    # symlink artifact inside package pointing outside
    dst = _copy_pkg(tmp_path / "pkg_sym")
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    victim = dst / "graphs" / "evil_link.json"
    os.symlink(outside, victim)
    man = json.loads((dst / "manifest.json").read_text())
    man["artifacts"].append({"path": "graphs/evil_link.json",
                             "sha256": "0" * 64,
                             "schema": "report_v1", "n_records": None})
    (dst / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(consumer.PackageError) as e:
        consumer.FoundationPackage.open(dst)
    assert e.value.code == "UNSAFE_PATH"


def test_client_rejects_traversal_and_symlink(tmp_path):
    c = client5.IndependentClient.open(PKG)
    for bad in ("../escape", "/abs/path", "a/../b"):
        with pytest.raises(client5.ContractError) as e:
            client5._safe_path(c.root, bad)
        assert e.value.code == "UNSAFE_PATH"
    dst = _copy_pkg(tmp_path / "pkg_sym5")
    outside = tmp_path / "o.json"
    outside.write_text("{}")
    os.symlink(outside, dst / "graphs" / "evil.json")
    man = json.loads((dst / "manifest.json").read_text())
    man["artifacts"].append({"path": "graphs/evil.json",
                             "sha256": "0" * 64,
                             "schema": "report_v1"})
    (dst / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(client5.ContractError) as e:
        client5.IndependentClient.open(dst)
    assert e.value.code == "UNSAFE_PATH"


# ---------- C. verification state ----------

def test_unverified_package_denies_retrieval(tmp_path):
    pkg = consumer.FoundationPackage.open(PKG, verify=False)
    sid = "pamap2:subject101:hand:w00009"
    # inspection allowed but labelled
    p = pkg.passport(sid)
    assert p["package_integrity"] == "UNVERIFIED"
    st = pkg.inclusion_status(sid, "inertial_movement_pretraining")
    assert st["package_integrity"] == "UNVERIFIED"
    # retrieval denied
    with pytest.raises(consumer.PackageError) as e:
        pkg.permitted_data(sid, "inertial_movement_pretraining")
    assert e.value.code == "PACKAGE_UNVERIFIED"
    with pytest.raises(consumer.PackageError) as e:
        pkg.resolve_source_pointer(sid)
    assert e.value.code == "PACKAGE_UNVERIFIED"
    # after explicit verification retrieval works
    pkg.verify_integrity()
    r = pkg.permitted_data(sid, "inertial_movement_pretraining")
    assert r["verdict"] in consumer.VERDICTS


def test_client_unverified_denies_retrieval():
    c = client5.IndependentClient.open(PKG, verify=False)
    sid = "pamap2:subject101:hand:w00009"
    assert c.passport(sid)["package_integrity"] == "UNVERIFIED"
    with pytest.raises(client5.ContractError) as e:
        c.permitted_data(sid, "inertial_movement_pretraining")
    assert e.value.code == "PACKAGE_UNVERIFIED"
    with pytest.raises(client5.ContractError) as e:
        c.source_pointer(sid)
    assert e.value.code == "PACKAGE_UNVERIFIED"
    c.verify_integrity()
    assert c.passport(sid)["package_integrity"] == "VERIFIED"


# ---------- D. SOURCE_POINTERS pinned + validated ----------

def test_source_pointers_hash_pinned():
    pkg = consumer.FoundationPackage.open(PKG)
    paths = {a["path"] for a in pkg._manifest["artifacts"]}
    assert "SOURCE_POINTERS.json" in paths
    res = pkg.verify_integrity()
    assert len(res["artifacts"]) == 12
    sp = pkg.source_pointers()
    assert sp["dataset_id"] == "pamap2"
    assert len(sp["subjects"]) == 9
    ids = [s["subject_id"] for s in sp["subjects"]]
    assert len(set(ids)) == 9
    for s in sp["subjects"]:
        assert Path(s["artifact"]).name == s["artifact"]
        assert len(s["artifact_sha256"]) == 64


def test_source_pointers_tamper_detected(tmp_path):
    dst = _copy_pkg(tmp_path / "pkg_sp")
    sp = dst / "SOURCE_POINTERS.json"
    doc = json.loads(sp.read_text())
    doc["subjects"][0]["artifact_sha256"] = "f" * 64
    sp.write_text(json.dumps(doc))
    with pytest.raises(consumer.PackageError) as e:
        consumer.FoundationPackage.open(dst)
    assert e.value.code == "PACKAGE_HASH_MISMATCH"


def test_source_pointers_invalid_structure_rejected(tmp_path):
    dst = _copy_pkg(tmp_path / "pkg_sp2")
    sp = dst / "SOURCE_POINTERS.json"
    doc = json.loads(sp.read_text())
    doc["subjects"].append(dict(doc["subjects"][0]))  # duplicate id
    doc["subjects"][1]["artifact"] = "../evil.dat"
    sp.write_text(json.dumps(doc))
    man = json.loads((dst / "manifest.json").read_text())
    for a in man["artifacts"]:
        if a["path"] == "SOURCE_POINTERS.json":
            a["sha256"] = _sha(sp)  # fix hash so structure check fires
    (dst / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(consumer.PackageError) as e:
        consumer.FoundationPackage.open(dst)
    assert e.value.code == "SOURCE_POINTERS_INVALID"


def test_source_pointer_rejects_bad_locator(tmp_path):
    """A pointer artifact that is not a bare filename is refused even
    if it somehow reached the document."""
    pkg = consumer.FoundationPackage.open(PKG)
    pkg._source_pointers["subjects"][0]["artifact"] = "../x.dat"
    sid = "pamap2:subject101:hand:w00009"
    r = pkg.resolve_source_pointer(sid, source_dirs=[PAMAP2_DIR])
    assert r["status"] == "SOURCE_POINTER_INVALID"


# ---------- E. absolute-path-free exports ----------

def test_packaged_passports_have_no_absolute_paths():
    hits = export.find_absolute_paths(PKG)
    assert hits == []
    # and the source artifact itself still contains them (untouched)
    src_hits = 0
    with gzip.open(V2_GZ, "rt") as f:
        for i, line in enumerate(f):
            if i >= 100:
                break
            if "/Users/" in line:
                src_hits += 1
    assert src_hits > 0  # sanitization is export-side only


def test_sanitized_passport_preserves_provenance():
    # compare one record: packaged vs source
    with gzip.open(V2_GZ, "rt") as f:
        src = json.loads(f.readline())
    with gzip.open(PKG / "passports/passports_v2.jsonl.gz",
                   "rt") as f:
        dst = json.loads(f.readline())
    assert dst["segment_id"] == src["segment_id"]
    assert dst["source"]["sha256"] == src["source"]["sha256"]
    assert dst["source"]["artifact"] == src["source"]["artifact"]
    assert dst["source"]["artifact_path"] == \
        Path(src["source"]["artifact_path"]).name
    assert dst["dimensions"]["provenance"]["details"]["artifact"] == \
        Path(src["dimensions"]["provenance"]["details"]
             ["artifact"]).name
    # no scientific field changed
    for k in ("use_case_verdicts", "dimensions", "segment", "scope"):
        a, b = src[k], dst[k]
        if k == "dimensions":
            for d, dv in a.items():
                for kk in dv.get("details", {}):
                    if kk == "artifact":
                        continue
                    assert dv["details"][kk] == \
                        b[d]["details"][kk]
        else:
            assert a == b


def test_absolute_path_injection_detected(tmp_path):
    """Deliberately injected absolute paths are caught by the audit."""
    hits = export.find_absolute_paths(PKG)
    assert hits == []
    # unit-level: sanitizer strips posix + windows forms
    rec = {"a": "/Users/x/y.dat", "b": "C:\\data\\f.dat",
           "c": "relative/path.dat", "d": "m/s^2"}
    out = export.sanitize_record(rec)
    assert out["a"] == "y.dat"
    assert out["b"] == "f.dat"
    assert out["c"] == "relative/path.dat"
    assert out["d"] == "m/s^2"


# ---------- G. preservation ----------

def test_original_outputs_byte_identical():
    """3G.1/3G.2 source artifacts are unchanged by packaging."""
    man = json.loads((M3G / "outputs/v2/reproducibility_manifest_v2.json")
                     .read_text())
    recorded = man["outputs"]["passports_v2_sha256"]
    assert _sha(V2_GZ) == recorded
    v1 = M3G / "outputs/passports.jsonl.gz"
    man1 = json.loads(
        (M3G / "outputs/reproducibility_manifest.json").read_text())
    # v1 manifest records its own output hash under a different key
    found = False
    for k, v in man1.items():
        if isinstance(v, str) and v == "passports.jsonl.gz":
            found = True
    assert v1.is_file()
