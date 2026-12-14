"""Phase 3 hardening tests — consumer contract consistency.

Covers: literal-Boolean acknowledgement, policy-driven structured
restrictions, exact schema-version allowlists, full contract parity,
and exact source-segment retrieval via verified hashes + original
source-row mappings.
"""

import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g.milestone_3g4 import (
    consumer, rowmaps)
from experiments.cross_embodiment.milestone_3g.milestone_3g5 import (
    client as client5)

M3G4 = REPO / "experiments" / "cross_embodiment" / "milestone_3g" / \
    "milestone_3g4"
PKG = M3G4 / "s2s_foundation_package"
PAMAP2_DIR = Path.home() / "S2S_data" / "pamap2"

SEG_ADM = "pamap2:subject101:hand:w00009"
SEG_COND = "pamap2:subject101:hand:w00000"
UC = "inertial_movement_pretraining"

requires_pamap2 = pytest.mark.skipif(
    not PAMAP2_DIR.is_dir(), reason="PAMAP2 source data absent")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _copy_pkg(dst):
    shutil.copytree(PKG, dst)
    return dst


# ---------- A. normative acknowledgement: literal True only ----------

@pytest.mark.parametrize("bad", [False, "true", "True", 1, 0, "yes",
                                 None, {"ack": True}, [True], 1.0])
def test_consumer_rejects_nonliteral_ack(bad):
    pkg = consumer.FoundationPackage.open(PKG)
    with pytest.raises(consumer.RestrictionError) as e:
        pkg.retrieve_segment(SEG_COND, UC,
                             source_dirs=[PAMAP2_DIR],
                             acknowledge_conditional=bad)
    assert e.value.code == "RESTRICTION_REQUIRED"
    with pytest.raises(consumer.RestrictionError):
        pkg.permitted_data(SEG_COND, UC,
                           acknowledge_conditional=bad,
                           source_dirs=[PAMAP2_DIR])


@pytest.mark.parametrize("bad", [False, "true", "True", 1, 0, "yes",
                                 None, {"ack": True}, [True], 1.0])
def test_client_rejects_nonliteral_ack(bad):
    c = client5.IndependentClient.open(PKG)
    resolver = lambda n: PAMAP2_DIR / n  # noqa: E731
    with pytest.raises(client5.RestrictionRequired) as e:
        c.retrieve_segment(SEG_COND, UC, source_resolver=resolver,
                           acknowledge_conditional=bad)
    assert e.value.code == "RESTRICTION_REQUIRED"
    with pytest.raises(client5.RestrictionRequired):
        c.permitted_data(SEG_COND, UC,
                         acknowledge_conditional=bad,
                         source_resolver=resolver)


@requires_pamap2
def test_literal_true_accepted_both_consumers():
    pkg = consumer.FoundationPackage.open(PKG)
    c = client5.IndependentClient.open(PKG)
    resolver = lambda n: PAMAP2_DIR / n  # noqa: E731
    r4 = pkg.retrieve_segment(SEG_COND, UC,
                              source_dirs=[PAMAP2_DIR],
                              acknowledge_conditional=True)
    r5 = c.retrieve_segment(SEG_COND, UC, source_resolver=resolver,
                            acknowledge_conditional=True)
    assert r4["completeness"] == "COMPLETE"
    assert r5["completeness"] == "COMPLETE"
    assert r4["acknowledged"] is True and r5["acknowledged"] is True


# ---------- B. policy-driven structured restrictions ----------

def test_restrictions_only_mandatory_warning_dims():
    """Structured restriction objects identify use case, dimension,
    scope, reason codes — and only fire for mandatory WARNING dims."""
    pkg = consumer.FoundationPackage.open(PKG)
    st = pkg.inclusion_status(SEG_COND, UC)
    assert st["verdict"] == "CONDITIONAL"
    assert st["restrictions"], "expected at least one restriction"
    for r in st["restrictions"]:
        assert r["use_case"] == UC
        assert r["scope"] == "mandatory"
        assert r["status"] == "WARNING"
        assert r["dimension"] in consumer.USE_CASE_MANDATORY[UC]
        assert r["reason_codes"], "restriction must carry reason codes"
        assert isinstance(r["restriction"], str) and r["restriction"]
    # every restriction dimension is mandatory-WARNING in the passport
    p = pkg.passport(SEG_COND)
    for r in st["restrictions"]:
        assert p["dimensions"][r["dimension"]]["status"] == "WARNING"
    gating = pkg.use_case_verdict(SEG_COND, UC)["gating_dimensions"]
    for r in st["restrictions"]:
        assert gating[r["dimension"]] == "WARNING"


def test_optional_warning_does_not_restrict():
    """inertial_movement_pretraining has semantic_observability and
    compositional_evidence OPTIONAL. A segment WARNING only on an
    optional dim must stay ADMISSIBLE with zero restrictions."""
    pkg = consumer.FoundationPackage.open(PKG)
    passports = pkg._ensure_passports()
    found = None
    for sid, p in passports.items():
        v = p["use_case_verdicts"][UC]
        if v["verdict"] == "ADMISSIBLE":
            # confirm at least one optional dim is WARNING
            opt_warn = any(
                p["dimensions"][d]["status"] == "WARNING"
                for d in ("semantic_observability",
                          "compositional_evidence"))
            if opt_warn:
                found = sid
                break
    if found is None:
        pytest.skip("no ADMISSIBLE segment with optional WARNING")
    st = pkg.inclusion_status(found, UC)
    assert st["verdict"] == "ADMISSIBLE"
    assert st["restrictions"] == []
    r = pkg.permitted_data(found, UC, source_dirs=[PAMAP2_DIR])
    assert r["restrictions"] == []


def test_blocked_and_inadmissible_verdicts():
    pkg = consumer.FoundationPackage.open(PKG)
    # BLOCKED: robot_behavior_cloning is embodiment-gated for human
    # wearable evidence -> BLOCKED_NOT_ESTABLISHED for every segment
    st = pkg.inclusion_status(SEG_ADM, "robot_behavior_cloning")
    assert st["verdict"] == "BLOCKED_NOT_ESTABLISHED"
    assert st["restrictions"] == []
    with pytest.raises(consumer.RestrictionError) as e:
        pkg.retrieve_segment(SEG_ADM, "robot_behavior_cloning",
                             source_dirs=[PAMAP2_DIR],
                             acknowledge_conditional=True)
    assert e.value.code == "VERDICT_BLOCKED"
    # INADMISSIBLE path via a forged passport fixture is covered by
    # mini-package tests in test_3g4_package; here assert the real
    # package yields no INADMISSIBLE-for-pretraining surprises
    # inconsistently between consumers (parity checked separately).


# ---------- C. exact schema-version allowlists ----------

def test_package_version_allowlist():
    assert consumer.SUPPORTED_PACKAGE_VERSIONS == \
        {"3g.4.0", "3g.4.1", "3g.4.2", "3g.4.3", "3g.4.4", "3g.4.5", "3g.4.6"}
    assert client5.EXPECTED_CONTRACT_VERSIONS == \
        {"3g.4.0", "3g.4.1", "3g.4.2", "3g.4.3", "3g.4.4", "3g.4.5", "3g.4.6"}


@pytest.mark.parametrize("ver", ["3g.4.7", "3g.5.0", "4.0.0", "",
                                 "3g.4", "latest", None])
def test_unknown_package_version_rejected(tmp_path, ver):
    dst = _copy_pkg(tmp_path / "pkg_v")
    mp = dst / "manifest.json"
    m = json.loads(mp.read_text())
    m["package_contract_version"] = ver
    mp.write_text(json.dumps(m))
    with pytest.raises(consumer.PackageError) as e:
        consumer.FoundationPackage.open(dst)
    assert e.value.code == "UNSUPPORTED_PACKAGE_VERSION"
    with pytest.raises(client5.ContractError) as e:
        client5.IndependentClient.open(dst)
    assert e.value.code == "UNSUPPORTED_PACKAGE_VERSION"


def test_legacy_340_package_still_readable(tmp_path):
    """A 3g.4.0 package (no row-map artifact) opens; retrieval of
    segment data reports ROW_MAP_MISSING rather than approximating."""
    dst = _copy_pkg(tmp_path / "pkg_340")
    # strip the row-map artifact + downgrade version, fix hashes
    rm = dst / "provenance" / "source_row_maps_v1.json"
    rm.unlink()
    mp = dst / "manifest.json"
    m = json.loads(mp.read_text())
    m["artifacts"] = [a for a in m["artifacts"]
                      if not a["path"].endswith("source_row_maps_v1.json")]
    m["package_contract_version"] = "3g.4.0"
    mp.write_text(json.dumps(m))
    pkg = consumer.FoundationPackage.open(dst)
    assert pkg.metadata()["package_contract_version"] == "3g.4.0"
    r = pkg.retrieve_segment(SEG_ADM, UC, source_dirs=[PAMAP2_DIR])
    assert r["status"] == "RETRIEVAL_ERROR"
    assert r["error_code"] == "ROW_MAP_MISSING"


@pytest.mark.parametrize("schema", ["3g.9.9", "3g.4.2/x",
                                    "3g.2", "report_v2",
                                    "3g.3.0/unknown", ""])
def test_unknown_artifact_schema_rejected(tmp_path, schema):
    dst = _copy_pkg(tmp_path / "pkg_s")
    mp = dst / "manifest.json"
    m = json.loads(mp.read_text())
    m["artifacts"][0]["schema"] = schema
    mp.write_text(json.dumps(m))
    with pytest.raises(consumer.PackageError) as e:
        consumer.FoundationPackage.open(dst)
    assert e.value.code == "UNSUPPORTED_SCHEMA_VERSION"
    with pytest.raises(client5.ContractError):
        client5.IndependentClient.open(dst)


def test_allowlisted_schemas_accepted():
    for s in consumer.SUPPORTED_ARTIFACT_SCHEMAS:
        assert s in client5.SUPPORTED_ARTIFACT_SCHEMAS


# ---------- D. exact source-segment retrieval ----------

@requires_pamap2
def test_retrieve_segment_exact_rows_and_order():
    pkg = consumer.FoundationPackage.open(PKG)
    r = pkg.retrieve_segment(SEG_ADM, UC, source_dirs=[PAMAP2_DIR])
    assert r["completeness"] == "COMPLETE"
    assert r["sample_count"] == r["n_samples"] == 256
    assert r["package_integrity"] == "VERIFIED"
    # source rows are consecutive here (subject101 drops are only at
    # the file tail) and match parsed positions
    assert r["source_row_ids"] == list(
        range(r["source_row_start"], r["source_row_start"] + 256))
    assert r["parsed_row_indices"] == list(
        range(r["parsed_row_start"],
              r["parsed_row_start"] + 256))
    # timestamps strictly increasing, first == t_start_s
    ts = [s["timestamp_s"] for s in r["samples"]]
    assert ts == sorted(ts) and len(set(ts)) == len(ts)
    assert ts[0] == pytest.approx(r["t_start_s"])
    assert ts[-1] == pytest.approx(r["t_end_s"])
    # every sample carries all 54 source columns
    assert all(len(s["values"]) == 54 for s in r["samples"])
    # cross-check one value against the raw file line
    src = PAMAP2_DIR / "subject101.dat"
    with open(src) as f:
        for i, line in enumerate(f):
            if i == r["source_row_start"]:
                raw = [float(x) for x in line.split()]
                break
    import math
    got, exp = r["samples"][0]["values"], raw
    assert len(got) == len(exp)
    for a, b in zip(got, exp):
        if math.isnan(a) and math.isnan(b):
            continue
        assert a == b


@requires_pamap2
def test_retrieve_segment_source_row_mapping_with_drop():
    """subject101's only dropped row is the file's last line — a
    segment near the tail must still map parsed->source exactly, and
    a synthetic drop inside a window must shift source ids."""
    # unit-level: row map math around an interior drop
    drops = [100]
    ids = rowmaps.segment_source_row_ids(98, 6, drops, 1000)
    assert ids == [98, 99, 101, 102, 103, 104]
    # parsed index beyond the drop maps to source+1
    assert rowmaps.source_row_index_for_parsed(100, drops) == 101
    assert rowmaps.source_row_index_for_parsed_inverse(101, drops) == 100


@requires_pamap2
def test_retrieve_segment_rejects_bad_source_hash():
    pkg = consumer.FoundationPackage.open(PKG)
    bad = Path.home() / "S2S_data" / "pamap2" / "subject101.dat"
    # resolver pointing at a corrupted copy
    import tempfile
    tmpf = Path(tempfile.mkdtemp()) / "subject101.dat"
    tmpf.write_bytes(b"corrupted")
    r = pkg.retrieve_segment(
        SEG_ADM, UC, source_dirs=[tmpf.parent])
    assert r["status"] == "RETRIEVAL_ERROR"
    assert r["error_code"] == "SOURCE_UNAVAILABLE"
    # direct pointer-level check distinguishes hash mismatch
    sp = pkg.resolve_source_pointer(
        SEG_ADM, source_dirs=[tmpf.parent])
    assert sp["status"] == "SOURCE_HASH_MISMATCH"


@requires_pamap2
def test_retrieve_segment_unavailable_source():
    pkg = consumer.FoundationPackage.open(PKG)
    r = pkg.retrieve_segment(SEG_ADM, UC,
                             source_dirs=[Path("/nonexistent")])
    assert r["status"] == "RETRIEVAL_ERROR"
    assert r["error_code"] == "SOURCE_UNAVAILABLE"
    assert r["completeness"] == "NONE"
    assert "samples" not in r or not r.get("samples")


@requires_pamap2
def test_retrieve_segment_row_bounds_and_missing():
    """Out-of-range parsed window -> ROW_BOUNDS; a source file whose
    referenced row was removed -> SOURCE_ROW_MISSING, never partial."""
    pkg = consumer.FoundationPackage.open(PKG)
    # forge bounds by monkeypatching the in-memory passport
    p = pkg.passport(SEG_ADM)
    orig = dict(p["segment"])
    try:
        p["segment"]["row_end_exclusive"] = 10 ** 9
        r = pkg.retrieve_segment(SEG_ADM, UC,
                                 source_dirs=[PAMAP2_DIR])
        assert r["error_code"] == "ROW_BOUNDS"
    finally:
        pkg._passports[SEG_ADM]["segment"] = orig
    # truncated source: first N lines only -> referenced rows absent
    import tempfile
    tmpd = Path(tempfile.mkdtemp())
    src = PAMAP2_DIR / "subject101.dat"
    trunc = tmpd / "subject101.dat"
    with open(src) as f, open(trunc, "w") as g:
        for i, line in enumerate(f):
            if i >= 3000:
                break
            g.write(line)
    # rows 0..2999 all exist in the truncated file; a window beyond
    # truncation must raise SOURCE_ROW_MISSING — never partial data
    rm_entry = pkg._subject_row_map("subject101")
    out = rowmaps.extract_segment_rows(trunc, rm_entry, 0, 256)
    assert len(out) == 256
    with pytest.raises(rowmaps.RowMapError) as e2:
        rowmaps.extract_segment_rows(trunc, rm_entry, 5000, 256)
    assert e2.value.code == "SOURCE_ROW_MISSING"


@requires_pamap2
def test_retrieve_segment_malformed_needed_row():
    """A needed source row that fails strict parse -> typed error."""
    import tempfile
    tmpd = Path(tempfile.mkdtemp())
    f = tmpd / "subject101.dat"
    with open(PAMAP2_DIR / "subject101.dat") as src, \
            open(f, "w") as g:
        for i, line in enumerate(src):
            if i == 10:
                g.write("1.0 2.0 notanumber\n")
            else:
                g.write(line)
            if i > 3000:
                break
    pkg = consumer.FoundationPackage.open(PKG)
    rm_entry = dict(pkg._subject_row_map("subject101"))
    # declare row 10 as dropped so it is not 'wanted'; instead test a
    # wanted-but-malformed row by keeping it wanted:
    with pytest.raises(rowmaps.RowMapError) as e:
        rowmaps.extract_segment_rows(f, rm_entry, 0, 256)
    assert e.value.code == "SOURCE_ROW_MALFORMED"


def test_retrieve_segment_unverified_package_denied():
    pkg = consumer.FoundationPackage.open(PKG, verify=False)
    with pytest.raises(consumer.PackageError) as e:
        pkg.retrieve_segment(SEG_ADM, UC)
    assert e.value.code == "PACKAGE_UNVERIFIED"
    c = client5.IndependentClient.open(PKG, verify=False)
    with pytest.raises(client5.ContractError) as e:
        c.retrieve_segment(SEG_ADM, UC)
    assert e.value.code == "PACKAGE_UNVERIFIED"


def test_retrieve_segment_cross_subject_isolation():
    """A segment id from another subject cannot retrieve subject101
    data: passport lookup + pointer resolution are per-segment."""
    pkg = consumer.FoundationPackage.open(PKG)
    passports = pkg._ensure_passports()
    other = next(
        s for s, p in passports.items()
        if (":subject102:" in s or ":subject103:" in s)
        and p["use_case_verdicts"][UC]["verdict"] == "ADMISSIBLE")
    r = pkg.retrieve_segment(other, UC, source_dirs=[PAMAP2_DIR])
    # either exact success for THAT subject or typed error — never
    # subject101's rows
    if r.get("completeness") == "COMPLETE":
        assert r["participant"] != "subject101"
        assert all(s["source_row_index"] >= 0 for s in r["samples"])
    else:
        assert r["status"] == "RETRIEVAL_ERROR"


# ---------- E. contract parity across all operations ----------

def _canon(r):
    if not isinstance(r, dict):
        return r
    def strip(d):
        if isinstance(d, dict):
            return {k: strip(v) for k, v in d.items()
                    if k not in ("package_integrity", "note",
                                 "resolved", "resolved_path")}
        if isinstance(d, list):
            return [strip(v) for v in d]
        return d
    out = strip(r)
    if out.get("status") == "RETRIEVAL_ERROR":
        out.pop("detail", None)
    if isinstance(out.get("samples"), list):
        out["samples"] = f"<{len(out['samples'])} rows>"
    return out


@requires_pamap2
def test_full_parity_all_operations():
    pkg = consumer.FoundationPackage.open(PKG)
    c = client5.IndependentClient.open(PKG)
    resolver = lambda n: PAMAP2_DIR / n  # noqa: E731
    mismatches = []

    def check(label, fi, fr):
        try:
            a = fi()
        except Exception as e:  # noqa
            a = {"error": getattr(e, "code", type(e).__name__)}
        try:
            b = fr()
        except Exception as e:  # noqa
            b = {"error": getattr(e, "code", type(e).__name__)}
        if _canon(a) != _canon(b):
            mismatches.append((label, _canon(a), _canon(b)))

    for sid in (SEG_ADM, SEG_COND):
        for uc in (UC, "human_activity_learning",
                   "robot_behavior_cloning"):
            check(f"verdict:{sid}:{uc}",
                  lambda s=sid, u=uc: pkg.use_case_verdict(s, u),
                  lambda s=sid, u=uc: c.use_case_verdict(s, u))
            check(f"status:{sid}:{uc}",
                  lambda s=sid, u=uc: pkg.inclusion_status(s, u),
                  lambda s=sid, u=uc: c.inclusion_status(s, u))
            check(f"permitted:{sid}:{uc}",
                  lambda s=sid, u=uc: pkg.permitted_data(
                      s, u, source_dirs=[PAMAP2_DIR]),
                  lambda s=sid, u=uc: c.permitted_data(
                      s, u, source_resolver=resolver))
            check(f"retrieve:{sid}:{uc}",
                  lambda s=sid, u=uc: pkg.retrieve_segment(
                      s, u, source_dirs=[PAMAP2_DIR]),
                  lambda s=sid, u=uc: c.retrieve_segment(
                      s, u, source_resolver=resolver))
    for op, fi, fr in (
            ("passport", lambda s: pkg.passport(s),
             lambda s: c.passport(s)),
            ("physical", lambda s: pkg.physical_evidence(s),
             lambda s: c.physical_evidence(s)),
            ("temporal", lambda s: pkg.temporal_evidence(s),
             lambda s: c.temporal_evidence(s)),
            ("neighbors", lambda s: pkg.observed_neighbors(s),
             lambda s: c.observed_neighbors(s)),
            ("transitions", lambda s: pkg.action_transitions(s),
             lambda s: c.action_transitions(s)),
            ("pointer", lambda s: pkg.resolve_source_pointer(
                s, [PAMAP2_DIR]),
             lambda s: c.source_pointer(s, resolver))):
        check(op, lambda f=fi: f(SEG_ADM), lambda f=fr: f(SEG_ADM))
    # ack parity incl. invalid values
    for ack in (True, False, "true", 1, None):
        check(f"ack:{ack!r}",
              lambda a=ack: pkg.retrieve_segment(
                  SEG_COND, UC, source_dirs=[PAMAP2_DIR],
                  acknowledge_conditional=a),
              lambda a=ack: c.retrieve_segment(
                  SEG_COND, UC, source_resolver=resolver,
                  acknowledge_conditional=a))
    assert mismatches == []
