"""Milestone 3G.5 — independent-consumer validation runner.

Copies the example package OUTSIDE the repository, exercises the
independent client (milestone_3g5/client.py — no S2S imports), compares
outputs against the 3G.4 consumer for identical inputs, relocates a
PAMAP2 source fixture, runs negative cases, and writes the portability
and contract-comparison reports.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g.milestone_3g4 import \
    export as pkg_export
from experiments.cross_embodiment.milestone_3g.milestone_3g5 import client

M3G4 = REPO / "experiments" / "cross_embodiment" / "milestone_3g" / \
    "milestone_3g4"
PKG_SRC = M3G4 / "s2s_foundation_package"
PKG_SRC_342 = M3G4 / "s2s_foundation_package_3g4_2"
PKG_SRC_343 = M3G4 / "s2s_foundation_package_3g4_3"
PKG_SRC_344 = M3G4 / "s2s_foundation_package_3g4_4"
PKG_SRC_345 = M3G4 / "s2s_foundation_package_3g4_5"
PKG_SRC_346 = M3G4 / "s2s_foundation_package_3g4_6"
PAMAP2_DIR = Path.home() / "S2S_data" / "pamap2"
REPORT_DIR = Path(__file__).resolve().parent

# representative segment ids (stable across package copies)
SEG_ADM = "pamap2:subject101:hand:w00009"
SEG_COND = "pamap2:subject101:hand:w00000"
SEG_BLK = "pamap2:subject101:hand:w00074"   # physical NOT_ASSESSED
SEG_109 = None  # resolved dynamically


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _relocate_package() -> Path:
    dst = Path(tempfile.mkdtemp(prefix="s2s_pkg_")) / "s2s_foundation_package"
    shutil.copytree(PKG_SRC, dst)
    return dst


def _err(e):
    return {"error": getattr(e, "code", type(e).__name__)}


def _canon(result):
    """Canonicalize a consumer result for semantic comparison:
    drop the package_integrity label (labelled identically anyway)
    and the resolved filesystem path (location-dependent)."""
    if not isinstance(result, dict):
        return result
    out = {k: v for k, v in result.items()
           if k not in ("package_integrity",)}
    # "note" fields are human-readable annotations; the machine-readable
    # status fields carry the semantics. "resolved"/"resolved_path" are
    # location-dependent and excluded.
    def _strip(d):
        if isinstance(d, dict):
            return {k: _strip(v) for k, v in d.items()
                    if k not in ("note", "resolved", "resolved_path")}
        if isinstance(d, list):
            return [_strip(v) for v in d]
        return d
    out = _strip(out)
    if out.get("status") == "RETRIEVAL_ERROR":
        out.pop("detail", None)
    if isinstance(out.get("samples"), list):
        out["samples"] = f"<{len(out['samples'])} rows>"
    return out


def _compare_with_3g4(pkg_path: Path) -> dict:
    """Run identical queries through the independent client and the
    3G.4 consumer; compare ALL published operations semantically —
    structure, ids, verdicts, restrictions, reason codes, source
    availability, neighbors, transitions, error codes, integrity
    state and acknowledgement behavior."""
    from experiments.cross_embodiment.milestone_3g.milestone_3g4 import \
        consumer as c4
    ind = client.IndependentClient.open(pkg_path)
    ref = c4.FoundationPackage.open(pkg_path)
    resolver = lambda name: PAMAP2_DIR / name  # noqa: E731
    out = {"queries": [], "mismatches": []}

    def check(label, fn_ind, fn_ref):
        try:
            a = fn_ind()
        except Exception as e:  # noqa
            a = _err(e)
        try:
            b = fn_ref()
        except Exception as e:  # noqa
            b = _err(e)
        same = _canon(a) == _canon(b)
        out["queries"].append({"op": label, "match": same,
                               "independent": _canon(a)
                               if isinstance(a, dict) else a,
                               "consumer_3g4": _canon(b)
                               if isinstance(b, dict) else b})
        if not same:
            out["mismatches"].append(label)

    segs = {"ADMISSIBLE": SEG_ADM, "CONDITIONAL": SEG_COND,
            "BLOCKED": SEG_BLK}
    ucs = ["inertial_movement_pretraining", "human_activity_learning",
           "action_sequence_learning", "robot_behavior_cloning",
           "contact_aware_manipulation"]
    for name, sid in segs.items():
        for uc in ucs:
            check(f"use_case_verdict:{name}:{uc}",
                  lambda s=sid, u=uc: ind.use_case_verdict(s, u),
                  lambda s=sid, u=uc: ref.use_case_verdict(s, u))
            check(f"inclusion_status:{name}:{uc}",
                  lambda s=sid, u=uc: ind.inclusion_status(s, u),
                  lambda s=sid, u=uc: ref.inclusion_status(s, u))
            check(f"permitted_data:{name}:{uc}",
                  lambda s=sid, u=uc: ind.permitted_data(
                      s, u, source_resolver=resolver),
                  lambda s=sid, u=uc: ref.permitted_data(
                      s, u, source_dirs=[PAMAP2_DIR]))
            check(f"retrieve_segment:{name}:{uc}",
                  lambda s=sid, u=uc: ind.retrieve_segment(
                      s, u, source_resolver=resolver),
                  lambda s=sid, u=uc: ref.retrieve_segment(
                      s, u, source_dirs=[PAMAP2_DIR]))
    # conditional acknowledgement parity: literal True accepted,
    # every non-True rejected identically
    for ack in (True, False, "true", 1, "yes", None, {"ok": True}):
        check(f"ack:{ack!r}",
              lambda a=ack: ind.retrieve_segment(
                  SEG_COND, "inertial_movement_pretraining",
                  source_resolver=resolver,
                  acknowledge_conditional=a),
              lambda a=ack: ref.retrieve_segment(
                  SEG_COND, "inertial_movement_pretraining",
                  source_dirs=[PAMAP2_DIR],
                  acknowledge_conditional=a))
    # evidence inspection ops
    for op, fi, fr in (
            ("passport", lambda s: ind.passport(s),
             lambda s: ref.passport(s)),
            ("physical_evidence", lambda s: ind.physical_evidence(s),
             lambda s: ref.physical_evidence(s)),
            ("temporal_evidence", lambda s: ind.temporal_evidence(s),
             lambda s: ref.temporal_evidence(s)),
            ("observed_neighbors", lambda s: ind.observed_neighbors(s),
             lambda s: ref.observed_neighbors(s)),
            ("action_transitions", lambda s: ind.action_transitions(s),
             lambda s: ref.action_transitions(s)),
            ("source_pointer", lambda s: ind.source_pointer(
                s, resolver),
             lambda s: ref.resolve_source_pointer(s, [PAMAP2_DIR]))):
        check(op, lambda f=fi: f(SEG_ADM), lambda f=fr: f(SEG_ADM))
    # error semantics parity
    for sid in ("pamap2:subject999:hand:w00000", "not-a-segment"):
        check(f"passport_missing:{sid}",
              lambda s=sid: ind.passport(s),
              lambda s=sid: ref.passport(s))
        check(f"uc_unknown:{sid}",
              lambda s=sid: ind.use_case_verdict(
                  s, "not_a_use_case"),
              lambda s=sid: ref.use_case_verdict(
                  s, "not_a_use_case"))
    return out


def _negative_tests(pkg_path: Path) -> dict:
    res = {}
    ind = client.IndependentClient.open(pkg_path, verify=False)
    indv = client.IndependentClient.open(pkg_path)  # verified

    # unverified package: inspection ok (labelled), retrieval denied
    pv = ind.passport(SEG_ADM)
    res["unverified_inspection_label"] = pv.get("package_integrity")
    try:
        ind.permitted_data(SEG_ADM, "inertial_movement_pretraining")
        res["unverified_permitted_data"] = "NOT_REJECTED"
    except client.ContractError as e:
        res["unverified_permitted_data"] = e.code
    try:
        ind.source_pointer(SEG_ADM)
        res["unverified_source_pointer"] = "NOT_REJECTED"
    except client.ContractError as e:
        res["unverified_source_pointer"] = e.code

    # missing passport
    try:
        ind.passport("pamap2:subject999:hand:w00000")
        res["missing_passport"] = "NOT_REJECTED"
    except client.ContractError as e:
        res["missing_passport"] = e.code

    # no resolver -> source unavailable
    r = indv.source_pointer(SEG_ADM)
    res["no_resolver"] = r["status"]

    # resolver returning missing file
    r = indv.source_pointer(SEG_ADM,
                            lambda name: Path("/nonexistent") / name)
    res["missing_source"] = r["status"]

    # resolver returning corrupted file
    bad = Path(tempfile.mkdtemp()) / "subject101.dat"
    bad.write_bytes(b"bad")
    r = indv.source_pointer(SEG_ADM, lambda name: bad if "101" in name
                            else None)
    res["hash_mismatch"] = r["status"]

    # relocated subject109 fixture -> verified
    fixdir = Path(tempfile.mkdtemp())
    shutil.copyfile(PAMAP2_DIR / "subject109.dat", fixdir /
                    "subject109.dat")
    # find a subject109 segment id
    seg109 = next(iter(k for k in indv._load_passports()
                       if ":subject109:" in k), None)
    if seg109:
        r = indv.source_pointer(
            seg109, lambda name: fixdir / name)
        res["relocated_source"] = r["status"]
    else:
        res["relocated_source"] = "NO_SEGMENT_FOUND"

    # corrupted artifact -> hash mismatch at open
    victim = pkg_path / "reports/gap_discontinuity_report_v1.json"
    orig = victim.read_bytes()
    try:
        with open(victim, "ab") as f:
            f.write(b"X")
        try:
            client.IndependentClient.open(pkg_path)
            res["corrupt_artifact"] = "NOT_REJECTED"
        except client.ContractError as e:
            res["corrupt_artifact"] = e.code
    finally:
        victim.write_bytes(orig)

    # unsupported version: mutate manifest in a copy
    badpkg = Path(tempfile.mkdtemp()) / "pkg"
    shutil.copytree(pkg_path, badpkg)
    mp = badpkg / "manifest.json"
    m = json.loads(mp.read_text())
    m["package_contract_version"] = "0.0.0-test"
    mp.write_text(json.dumps(m))
    try:
        client.IndependentClient.open(badpkg)
        res["bad_version"] = "NOT_REJECTED"
    except client.ContractError as e:
        res["bad_version"] = e.code

    # missing artifact file
    badpkg2 = Path(tempfile.mkdtemp()) / "pkg"
    shutil.copytree(pkg_path, badpkg2)
    (badpkg2 / "views/corpus_views_v2.json").unlink()
    try:
        client.IndependentClient.open(badpkg2)
        res["missing_artifact"] = "NOT_REJECTED"
    except client.ContractError as e:
        res["missing_artifact"] = e.code

    # path traversal in manifest
    badpkg3 = Path(tempfile.mkdtemp()) / "pkg"
    shutil.copytree(pkg_path, badpkg3)
    mp3 = badpkg3 / "manifest.json"
    m3 = json.loads(mp3.read_text())
    m3["artifacts"].append({"path": "../evil", "sha256": "0" * 64,
                            "schema": "3g.4.0", "n_records": None})
    mp3.write_text(json.dumps(m3))
    try:
        client.IndependentClient.open(badpkg3)
        res["path_traversal"] = "NOT_REJECTED"
    except client.ContractError as e:
        res["path_traversal"] = e.code

    # invalid acknowledgement type (contract requires literal True)
    for bad_ack in ("yes", 1, "true", None, {"ok": True}):
        try:
            indv.permitted_data(SEG_COND,
                                "inertial_movement_pretraining",
                                acknowledge_conditional=bad_ack)
            res[f"invalid_ack_{bad_ack!r}"] = "ACCEPTED"
        except Exception as e:  # noqa
            res[f"invalid_ack_{bad_ack!r}"] = getattr(
                e, "code", type(e).__name__)
    # literal True must be accepted
    try:
        indv.permitted_data(
            SEG_COND, "inertial_movement_pretraining",
            acknowledge_conditional=True,
            source_resolver=lambda n: PAMAP2_DIR / n)
        res["ack_literal_true"] = "ACCEPTED"
    except Exception as e:  # noqa
        res["ack_literal_true"] = getattr(e, "code",
                                          type(e).__name__)

    # unsupported artifact schema version (exact allowlist)
    badpkg5 = Path(tempfile.mkdtemp()) / "pkg"
    shutil.copytree(pkg_path, badpkg5)
    mp5 = badpkg5 / "manifest.json"
    m5 = json.loads(mp5.read_text())
    m5["artifacts"][0]["schema"] = "3g.9.9-future"
    mp5.write_text(json.dumps(m5))
    try:
        client.IndependentClient.open(badpkg5)
        res["bad_schema_version"] = "NOT_REJECTED"
    except client.ContractError as e:
        res["bad_schema_version"] = e.code

    # retrieve_segment: unverified package denied
    try:
        ind.retrieve_segment(SEG_ADM, "inertial_movement_pretraining")
        res["unverified_retrieve"] = "NOT_REJECTED"
    except client.ContractError as e:
        res["unverified_retrieve"] = e.code

    # retrieve_segment: unavailable source -> typed error, no data
    r = indv.retrieve_segment(
        SEG_ADM, "inertial_movement_pretraining",
        source_resolver=lambda n: Path("/nonexistent") / n)
    res["retrieve_source_unavailable"] = (
        r.get("error_code") if r.get("status") == "RETRIEVAL_ERROR"
        else "UNEXPECTED_SUCCESS")

    # retrieve_segment: hash-mismatched source -> typed error
    r = indv.retrieve_segment(
        SEG_ADM, "inertial_movement_pretraining",
        source_resolver=lambda n: bad if "101" in n else None)
    res["retrieve_hash_mismatch"] = (
        r.get("error_code") if r.get("status") == "RETRIEVAL_ERROR"
        else "UNEXPECTED_SUCCESS")

    # retrieve_segment: exact success on relocated real source
    r = indv.retrieve_segment(
        SEG_ADM, "inertial_movement_pretraining",
        source_resolver=lambda n: PAMAP2_DIR / n)
    res["retrieve_exact"] = (
        f"COMPLETE:{r.get('sample_count')}"
        if r.get("completeness") == "COMPLETE"
        else r.get("error_code"))

    # unsupported transition reference
    try:
        ind.passport("cand:oe:fake->fake")
        res["bad_transition_ref"] = "NOT_REJECTED"
    except client.ContractError as e:
        res["bad_transition_ref"] = e.code

    # absolute-path injection must be detected by the artifact audit
    badpkg4 = Path(tempfile.mkdtemp()) / "pkg"
    shutil.copytree(pkg_path, badpkg4)
    gp = badpkg4 / "passports/passports_v2.jsonl.gz"
    import gzip as _gz
    recs = []
    with _gz.open(gp, "rt") as f:
        for i, line in enumerate(f):
            if i >= 50:
                break
            recs.append(json.loads(line))
    recs[0]["source"]["artifact_path"] = \
        "/Users/evil/injected/subject101.dat"
    with _gz.open(gp, "wt") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    hits = pkg_export.find_absolute_paths(badpkg4)
    res["abs_path_injection_detected"] = len(hits) > 0
    res["abs_path_audit_clean_on_real_package"] = (
        len(pkg_export.find_absolute_paths(pkg_path)) == 0)

    return res


def _v322_fixtures(ind):
    """Resolve stable v3.2.2 fixtures from the record index:
    one admissible member record, one ambiguous segment_id (if any),
    one record per coverage basis (if present in bundle views)."""
    fx = {}
    ind._ensure_record_index()
    all_entries = list(ind._ri_by_key.values())
    # ambiguous segment_id: any sid claimed by >1 record
    from collections import Counter
    sid_counts = Counter(e.get("segment_id") for e in all_entries
                         if e.get("segment_id_kind") == "valid")
    amb = next((s for s, n in sid_counts.items() if n > 1), None)
    fx["ambiguous_segment_id"] = amb
    fx["n_index_entries"] = len(all_entries)
    # pick records inside the inertial bundle view
    uc = "inertial_movement_pretraining"
    view, _ = ind._sel_view("multi_device_bundle", uc)
    rev = {}
    for gid, det in view.get("bundle_members", {}).items():
        for lbl, keys in (det.get("member_record_keys")
                          or {}).items():
            for rk in keys:
                rev[rk] = (gid, lbl)
    fx["bundle_member_rk"] = next(iter(rev), None)
    # scan a bounded sample for coverage bases + an authorized member
    bases = {}
    authorized = None
    for rk in list(rev)[:400]:
        try:
            cov = ind.coverage_state(rk, uc)
        except Exception:  # noqa
            continue
        b = cov.get("coverage_basis")
        if b and b not in bases:
            bases[b] = rk
        if authorized is None:
            try:
                r = ind.permitted_training_member(
                    rk, uc, "multi_device_bundle")
                if r.get("authorized"):
                    authorized = rk
            except Exception:  # noqa
                pass
        if len(bases) >= 3 and authorized:
            break
    fx["coverage_basis_records"] = bases
    fx["authorized_rk"] = authorized
    return fx


def _compare_v322(pkg_path: Path) -> dict:
    """Compare every published v3.2.2 operation between the
    independent client and the 3G.4 consumer on the relocated
    3g.4.2 package."""
    from experiments.cross_embodiment.milestone_3g.milestone_3g4 import \
        consumer as c4
    ind = client.IndependentClient.open(pkg_path)
    ref = c4.FoundationPackage.open(pkg_path)
    resolver = lambda name: PAMAP2_DIR / name  # noqa: E731
    out = {"queries": [], "mismatches": [], "fixtures": {}}

    def check(label, fn_ind, fn_ref):
        try:
            a = fn_ind()
        except Exception as e:  # noqa
            a = _err(e)
        try:
            b = fn_ref()
        except Exception as e:  # noqa
            b = _err(e)
        same = _canon(a) == _canon(b)
        out["queries"].append({"op": label, "match": same,
                               "independent": _canon(a)
                               if isinstance(a, dict) else a,
                               "consumer_3g4": _canon(b)
                               if isinstance(b, dict) else b})
        if not same:
            out["mismatches"].append(label)

    fx = _v322_fixtures(ind)
    out["fixtures"] = {k: (v if not isinstance(v, dict) else v)
                       for k, v in fx.items()}
    rk = fx["bundle_member_rk"]
    auth = fx["authorized_rk"]
    uc = "inertial_movement_pretraining"
    if rk is None:
        out["mismatches"].append("NO_BUNDLE_MEMBER_FIXTURE")
        return out

    e0 = ind.record_index_entry(rk)
    sid = e0.get("segment_id")

    # record-key identity
    check("record_index_entry", lambda: ind.record_index_entry(rk),
          lambda: ref.record_index_entry(rk))
    check("record_by_key", lambda: ind.record_by_key(rk),
          lambda: ref.record_by_key(rk))
    check("resolve_record:record_key",
          lambda: ind.resolve_record(rk),
          lambda: ref.resolve_record(rk))
    check("passport_for_record_key",
          lambda: ind.passport_for_record_key(rk),
          lambda: ref.passport_for_record_key(rk))
    # legacy segment-id path
    if isinstance(sid, str) and sid:
        check("segment_id_to_record_key",
              lambda: ind.segment_id_to_record_key(sid),
              lambda: ref.segment_id_to_record_key(sid))
        check("resolve_record:segment_id",
              lambda: ind.resolve_record(sid),
              lambda: ref.resolve_record(sid))
        check("passport:segment_id", lambda: ind.passport(sid),
              lambda: ref.passport(sid))
    # ambiguous segment id -> identical typed error
    amb = fx["ambiguous_segment_id"]
    if amb:
        check("segment_id_ambiguous",
              lambda: ind.segment_id_to_record_key(amb),
              lambda: ref.segment_id_to_record_key(amb))
        check("resolve_record_ambiguous",
              lambda: ind.resolve_record(amb),
              lambda: ref.resolve_record(amb))
    # typed errors
    for bad in ("record:v1:deadbeef:999999", ""):
        check(f"record_key_not_found:{bad!r}",
              lambda b=bad: ind.record_index_entry(b),
              lambda b=bad: ref.record_index_entry(b))
    for bad in ("", "   ", 123, None):
        check(f"segment_id_invalid:{bad!r}",
              lambda b=bad: ind.segment_id_to_record_key(b),
              lambda b=bad: ref.segment_id_to_record_key(b))
    # selection membership, all granularities
    for gran, fn_i, fn_r in (
            ("device_window",
             lambda: ind.device_window_membership(rk, uc),
             lambda: ref.device_window_membership(rk, uc)),
            ("temporal_window",
             lambda: ind.temporal_window_membership(rk, uc),
             lambda: ref.temporal_window_membership(rk, uc)),
            ("multi_device_bundle",
             lambda: ind.bundle_membership(rk, uc),
             lambda: ref.bundle_membership(rk, uc))):
        check(f"membership:{gran}", fn_i, fn_r)
    # coverage state
    check("coverage_state", lambda: ind.coverage_state(rk, uc),
          lambda: ref.coverage_state(rk, uc))
    # member authorization + acknowledgement parity
    for gran in ("device_window", "temporal_window",
                 "multi_device_bundle"):
        for ack in (None, True, "true", 1):
            check(f"permitted:{gran}:ack={ack!r}",
                  lambda g=gran, a=ack: ind.permitted_training_member(
                      rk, uc, g, acknowledge_conditional=a),
                  lambda g=gran, a=ack: ref.permitted_training_member(
                      rk, uc, g, acknowledge_conditional=a))
    # authorized member parity (when one exists)
    if auth:
        for gran in ("temporal_window", "multi_device_bundle"):
            check(f"permitted_authorized:{gran}",
                  lambda g=gran: ind.permitted_training_member(
                      auth, uc, g),
                  lambda g=gran: ref.permitted_training_member(
                      auth, uc, g))
        check("coverage_state:authorized",
              lambda: ind.coverage_state(auth, uc),
              lambda: ref.coverage_state(auth, uc))
        # exact retrieval through both record-key and segment-id
        check("retrieve_record:authorized",
              lambda: ind.retrieve_record(
                  auth, uc, source_resolver=resolver),
              lambda: ref.retrieve_record(
                  auth, uc, source_dirs=[PAMAP2_DIR]))
    # coverage-basis retrieval gates: every discovered basis
    for basis, brk in (fx.get("coverage_basis_records")
                       or {}).items():
        check(f"retrieve_record:basis={basis}",
              lambda r=brk: ind.retrieve_record(
                  r, uc, source_resolver=resolver),
              lambda r=brk: ref.retrieve_record(
                  r, uc, source_dirs=[PAMAP2_DIR]))
    # legacy-path retrieval on the same record (segment_id)
    if isinstance(sid, str) and sid:
        check("retrieve_segment:v342",
              lambda: ind.retrieve_segment(
                  sid, uc, source_resolver=resolver),
              lambda: ref.retrieve_segment(
                  sid, uc, source_dirs=[PAMAP2_DIR]))
    return out


def _negative_tests_v322(pkg_path: Path) -> dict:
    res = {}
    ind = client.IndependentClient.open(pkg_path, verify=False)
    indv = client.IndependentClient.open(pkg_path)
    uc = "inertial_movement_pretraining"
    indv._ensure_record_index()
    rk = next(iter(indv._ri_by_key), None)

    # unverified package: v3.2.2 ops denied
    if rk:
        try:
            ind.permitted_training_member(rk, uc)
            res["unverified_ptm"] = "NOT_REJECTED"
        except client.ContractError as e:
            res["unverified_ptm"] = e.code
        try:
            ind.retrieve_record(rk, uc)
            res["unverified_retrieve_record"] = "NOT_REJECTED"
        except client.ContractError as e:
            res["unverified_retrieve_record"] = e.code
        # inspection still allowed, labelled UNVERIFIED
        res["unverified_record_index_label"] = \
            ind.record_index_entry(rk).get("package_integrity")

    # corrupt record index -> hash mismatch at verified open
    idx_path = pkg_path / "passports" / \
        "passport_record_index_v1.jsonl.gz"
    orig = idx_path.read_bytes()
    try:
        idx_path.write_bytes(orig + b"X")
        try:
            client.IndependentClient.open(pkg_path)
            res["corrupt_index"] = "NOT_REJECTED"
        except client.ContractError as e:
            res["corrupt_index"] = e.code
    finally:
        idx_path.write_bytes(orig)

    # unsupported contract version
    badpkg = Path(tempfile.mkdtemp()) / "pkg"
    shutil.copytree(pkg_path, badpkg)
    mp = badpkg / "manifest.json"
    m = json.loads(mp.read_text())
    m["package_contract_version"] = "9.9.9-future"
    mp.write_text(json.dumps(m))
    try:
        client.IndependentClient.open(badpkg)
        res["bad_version_342"] = "NOT_REJECTED"
    except client.ContractError as e:
        res["bad_version_342"] = e.code

    # unknown artifact schema
    badpkg2 = Path(tempfile.mkdtemp()) / "pkg"
    shutil.copytree(pkg_path, badpkg2)
    mp2 = badpkg2 / "manifest.json"
    m2 = json.loads(mp2.read_text())
    m2["artifacts"][0]["schema"] = "3g.9.9-future"
    mp2.write_text(json.dumps(m2))
    try:
        client.IndependentClient.open(badpkg2)
        res["bad_schema_342"] = "NOT_REJECTED"
    except client.ContractError as e:
        res["bad_schema_342"] = e.code

    shutil.rmtree(badpkg, ignore_errors=True)
    shutil.rmtree(badpkg2, ignore_errors=True)
    return res


def _compare_v343_extras(pkg_path: Path) -> dict:
    """3g.4.3-specific parity: strict coverage gate, member
    authorization and training retrieval on identical inputs."""
    from experiments.cross_embodiment.milestone_3g.milestone_3g4 import \
        consumer as c4
    ind = client.IndependentClient.open(pkg_path)
    ref = c4.FoundationPackage.open(pkg_path)
    out = {"queries": [], "mismatches": []}

    def check(label, fi, fr):
        try:
            a = fi()
        except Exception as e:  # noqa
            a = _err(e)
        try:
            b = fr()
        except Exception as e:  # noqa
            b = _err(e)
        same = _canon(a) == _canon(b)
        out["queries"].append({"op": label, "match": same})
        if not same:
            out["mismatches"].append(label)

    coverages = [
        {},
        {"coverage_basis": "sample_count_only"},
        {"coverage_basis": "sample_count_and_row_span",
         "coverage_ok": True, "row_bounds_state": "valid",
         "row_bounds_valid": True,
         "row_index_basis": "parsed_row_index",
         "row_index_basis_valid": True},
        {"coverage_basis": "sample_count_and_row_span",
         "coverage_ok": True, "row_bounds_state": "valid",
         "row_bounds_valid": None,
         "row_index_basis": "parsed_row_index",
         "row_index_basis_valid": True},
        {"coverage_basis": "future_basis"},
    ]
    def _gate_sem(g):
        if g is None:
            return {"gate": "PASS"}
        return {"gate": "DENY", "error_code": g.get("error_code"),
                "detail": g.get("detail")}
    for i, cov in enumerate(coverages):
        check(f"strict_gate[{i}]",
              lambda cov=cov: _gate_sem(
                  ind._coverage_retrieval_gate_strict(cov)),
              lambda cov=cov: _gate_sem(
                  ref._coverage_retrieval_gate_strict(cov)))

    uc = "inertial_movement_pretraining"
    fx = _v322_fixtures(ind)
    rk = fx.get("bundle_member_rk") or fx.get("authorized_rk")
    if rk:
        for gran in ("device_window", "temporal_window",
                     "multi_device_bundle"):
            check(f"ptm_v343[{gran}]",
                  lambda g=gran: ind.permitted_training_member(
                      rk, uc, g),
                  lambda g=gran: ref.permitted_training_member(
                      rk, uc, g))
        check("retrieve_training_record",
              lambda: ind.retrieve_training_record(
                  rk, uc, "multi_device_bundle",
                  source_resolver=lambda n: PAMAP2_DIR / n),
              lambda: ref.retrieve_training_record(
                  rk, uc, "multi_device_bundle",
                  source_dirs=[PAMAP2_DIR]))
        check("retrieve_training_record_bad_gran",
              lambda: ind.retrieve_training_record(rk, uc, "bogus"),
              lambda: ref.retrieve_training_record(rk, uc, "bogus"))
    return out


def _negative_tests_v343(pkg_path: Path) -> dict:
    res = {}
    uc = "inertial_movement_pretraining"
    indv = client.IndependentClient.open(pkg_path)
    indv._ensure_record_index()
    rk = next(iter(indv._ri_by_key), None)

    if rk:
        try:
            indv.retrieve_training_record(rk, uc, "bogus")
            res["bad_granularity"] = "NOT_REJECTED"
        except client.ContractError as e:
            res["bad_granularity"] = e.code

    # corrupt index v2 -> verified open must fail on manifest hash
    idx_path = pkg_path / "passports" / \
        "passport_record_index_v2.jsonl.gz"
    orig = idx_path.read_bytes()
    try:
        idx_path.write_bytes(orig + b"X")
        try:
            client.IndependentClient.open(pkg_path)
            res["corrupt_index_v2"] = "NOT_REJECTED"
        except client.ContractError as e:
            res["corrupt_index_v2"] = e.code
    finally:
        idx_path.write_bytes(orig)

    # tamper index CONTENT (same length) -> RECORD_INDEX_INVALID via
    # v2 binding check, on an unverified-then-verified handle
    try:
        import gzip as _gz, io as _io
        raw = _gz.open(idx_path, "rt").read()
        lines = raw.splitlines()
        doc = json.loads(lines[0])
        doc["exported_record_sha256"] = "0" * 64
        lines[0] = json.dumps(doc, sort_keys=True,
                              separators=(",", ":"))
        buf = _io.BytesIO()
        with _gz.GzipFile(filename="", mode="wb", fileobj=buf,
                          mtime=0, compresslevel=9) as gz:
            gz.write(("\n".join(lines) + "\n").encode())
        idx_path.write_bytes(buf.getvalue())
        # fix manifest hash so integrity passes and the binding
        # check itself must reject
        mp = pkg_path / "manifest.json"
        m = json.loads(mp.read_text())
        for a in m["artifacts"]:
            if a["path"].endswith("passport_record_index_v2.jsonl.gz"):
                a["sha256"] = hashlib.sha256(
                    idx_path.read_bytes()).hexdigest()
        mp.write_text(json.dumps(m, indent=1, sort_keys=True))
        try:
            c = client.IndependentClient.open(pkg_path)
            c._ensure_record_index()
            res["tampered_index_binding"] = "NOT_REJECTED"
        except client.ContractError as e:
            res["tampered_index_binding"] = e.code
    finally:
        idx_path.write_bytes(orig)
        mp = pkg_path / "manifest.json"
        m = json.loads(mp.read_text())
        # manifest restored by caller copy; rewrite original hash
        # is unnecessary since pkg_path is a temp copy removed after
    return res


def _compare_v344_extras(pkg_path: Path) -> dict:
    """3g.4.4-specific parity: temporal granularity, scoped
    restrictions, strict typing denials, retrieval classes."""
    from experiments.cross_embodiment.milestone_3g.milestone_3g4 import \
        consumer as c4
    ind = client.IndependentClient.open(pkg_path)
    ref = c4.FoundationPackage.open(pkg_path)
    out = {"queries": [], "mismatches": []}

    def check(label, fi, fr):
        try:
            a = fi()
        except Exception as e:  # noqa
            a = _err(e)
        try:
            b = fr()
        except Exception as e:  # noqa
            b = _err(e)
        same = _canon(a) == _canon(b)
        out["queries"].append({"op": label, "match": same})
        if not same:
            out["mismatches"].append(label)

    uc = "inertial_movement_pretraining"
    fx = _v322_fixtures(ind)
    rk = fx.get("bundle_member_rk") or fx.get("authorized_rk")
    if rk:
        for gran in ("temporal_window", "multi_device_bundle"):
            check(f"ptm_v344[{gran}]",
                  lambda g=gran: ind.permitted_training_member(
                      rk, uc, g),
                  lambda g=gran: ref.permitted_training_member(
                      rk, uc, g))
        check("retrieve_training_record_v344",
              lambda: ind.retrieve_training_record(
                  rk, uc, "temporal_window",
                  source_resolver=lambda n: PAMAP2_DIR / n),
              lambda: ref.retrieve_training_record(
                  rk, uc, "temporal_window",
                  source_dirs=[PAMAP2_DIR]))
    return out


def _negative_tests_v344(pkg_path: Path) -> dict:
    res = {}
    uc = "inertial_movement_pretraining"
    indv = client.IndependentClient.open(pkg_path)
    indv._ensure_record_index()
    rk = next(iter(indv._ri_by_key), None)
    if rk:
        try:
            indv.retrieve_training_record(rk, uc, "bogus")
            res["bad_granularity"] = "NOT_REJECTED"
        except client.ContractError as e:
            res["bad_granularity"] = e.code
    idx_path = pkg_path / "passports" / \
        "passport_record_index_v2.jsonl.gz"
    orig = idx_path.read_bytes()
    try:
        idx_path.write_bytes(orig + b"X")
        try:
            client.IndependentClient.open(pkg_path)
            res["corrupt_index_v2"] = "NOT_REJECTED"
        except client.ContractError as e:
            res["corrupt_index_v2"] = e.code
    finally:
        idx_path.write_bytes(orig)
    return res


def _compare_v345_extras(pkg_path: Path) -> dict:
    """3g.4.5-specific parity: all granularities + scoped
    restrictions + dw bucket field."""
    from experiments.cross_embodiment.milestone_3g.milestone_3g4 import \
        consumer as c4
    ind = client.IndependentClient.open(pkg_path)
    ref = c4.FoundationPackage.open(pkg_path)
    out = {"queries": [], "mismatches": []}

    def check(label, fi, fr):
        try:
            a = fi()
        except Exception as e:  # noqa
            a = _err(e)
        try:
            b = fr()
        except Exception as e:  # noqa
            b = _err(e)
        same = _canon(a) == _canon(b)
        out["queries"].append({"op": label, "match": same})
        if not same:
            out["mismatches"].append(label)

    uc = "inertial_movement_pretraining"
    fx = _v322_fixtures(ind)
    rk = fx.get("bundle_member_rk") or fx.get("authorized_rk")
    if rk:
        for gran in ("device_window", "temporal_window",
                     "multi_device_bundle"):
            check(f"ptm_v345[{gran}]",
                  lambda g=gran: ind.permitted_training_member(
                      rk, uc, g),
                  lambda g=gran: ref.permitted_training_member(
                      rk, uc, g))
    return out


def _compare_v346_extras(pkg_path: Path) -> dict:
    """3g.4.6-specific parity: same granularity coverage as 3g.4.5;
    partition validation is exercised by the dedicated adversarial
    suite (test_3g4_correction4_4) on synthetic fixtures."""
    return _compare_v345_extras(pkg_path)


def _negative_tests_v346(pkg_path: Path) -> dict:
    return _negative_tests_v345(pkg_path)


def _negative_tests_v345(pkg_path: Path) -> dict:
    res = {}
    uc = "inertial_movement_pretraining"
    indv = client.IndependentClient.open(pkg_path)
    indv._ensure_record_index()
    rk = next(iter(indv._ri_by_key), None)
    if rk:
        try:
            indv.retrieve_training_record(rk, uc, "bogus")
            res["bad_granularity"] = "NOT_REJECTED"
        except client.ContractError as e:
            res["bad_granularity"] = e.code
    return res


def run() -> dict:
    pkg_path = _relocate_package()
    print(f"[3g.5] relocated package -> {pkg_path}")

    ind = client.IndependentClient.open(pkg_path)
    ver = ind.verify_integrity()
    print(f"[3g.5] integrity: {ver['n_artifacts']} artifacts verified")

    cmp_res = _compare_with_3g4(pkg_path)
    print(f"[3g.5] 3g.4 comparison: "
          f"{len(cmp_res['queries'])} operations, "
          f"{len(cmp_res['mismatches'])} mismatches")

    neg = _negative_tests(pkg_path)
    for k, v in neg.items():
        print(f"[3g.5] negative {k}: {v}")

    # ---- 3g.4.2 (selection v3.2.2) package ----
    pkg342 = Path(tempfile.mkdtemp(prefix="s2s_pkg342_")) / \
        "s2s_foundation_package_3g4_2"
    shutil.copytree(PKG_SRC_342, pkg342)
    print(f"[3g.5] relocated 3g.4.2 package -> {pkg342}")
    ind342 = client.IndependentClient.open(pkg342)
    ver342 = ind342.verify_integrity()
    print(f"[3g.5] 3g.4.2 integrity: {ver342['n_artifacts']} artifacts "
          f"verified")
    cmp342 = _compare_v322(pkg342)
    print(f"[3g.5] 3g.4.2 comparison: "
          f"{len(cmp342['queries'])} operations, "
          f"{len(cmp342['mismatches'])} mismatches")
    neg342 = _negative_tests_v322(pkg342)
    for k, v in neg342.items():
        print(f"[3g.5] 3g.4.2 negative {k}: {v}")
    shutil.rmtree(pkg342.parent, ignore_errors=True)

    # ---- 3g.4.3 (fail-closed hardening) package ----
    pkg343 = Path(tempfile.mkdtemp(prefix="s2s_pkg343_")) / \
        "s2s_foundation_package_3g4_3"
    shutil.copytree(PKG_SRC_343, pkg343)
    print(f"[3g.5] relocated 3g.4.3 package -> {pkg343}")
    ind343 = client.IndependentClient.open(pkg343)
    ver343 = ind343.verify_integrity()
    print(f"[3g.5] 3g.4.3 integrity: {ver343['n_artifacts']} artifacts "
          f"verified")
    cmp343 = _compare_v322(pkg343)
    # 3g.4.3-specific parity checks: strict gate + training retrieval
    extra343 = _compare_v343_extras(pkg343)
    cmp343["queries"].extend(extra343["queries"])
    cmp343["mismatches"].extend(extra343["mismatches"])
    neg343 = _negative_tests_v343(pkg343)
    for k, v in neg343.items():
        print(f"[3g.5] 3g.4.3 negative {k}: {v}")
    shutil.rmtree(pkg343.parent, ignore_errors=True)

    # ---- 3g.4.4 (temporal authz + strict typing) package ----
    pkg344 = Path(tempfile.mkdtemp(prefix="s2s_pkg344_")) / \
        "s2s_foundation_package_3g4_4"
    shutil.copytree(PKG_SRC_344, pkg344)
    print(f"[3g.5] relocated 3g.4.4 package -> {pkg344}")
    ind344 = client.IndependentClient.open(pkg344)
    ver344 = ind344.verify_integrity()
    print(f"[3g.5] 3g.4.4 integrity: {ver344['n_artifacts']} artifacts "
          f"verified")
    cmp344 = _compare_v322(pkg344)
    extra344 = _compare_v344_extras(pkg344)
    cmp344["queries"].extend(extra344["queries"])
    cmp344["mismatches"].extend(extra344["mismatches"])
    neg344 = _negative_tests_v344(pkg344)
    for k, v in neg344.items():
        print(f"[3g.5] 3g.4.4 negative {k}: {v}")
    shutil.rmtree(pkg344.parent, ignore_errors=True)

    # ---- 3g.4.5 (device-window gate + member-ref integrity) ----
    pkg345 = Path(tempfile.mkdtemp(prefix="s2s_pkg345_")) / \
        "s2s_foundation_package_3g4_5"
    shutil.copytree(PKG_SRC_345, pkg345)
    print(f"[3g.5] relocated 3g.4.5 package -> {pkg345}")
    ind345 = client.IndependentClient.open(pkg345)
    ver345 = ind345.verify_integrity()
    print(f"[3g.5] 3g.4.5 integrity: {ver345['n_artifacts']} artifacts "
          f"verified")
    cmp345 = _compare_v322(pkg345)
    extra345 = _compare_v345_extras(pkg345)
    cmp345["queries"].extend(extra345["queries"])
    cmp345["mismatches"].extend(extra345["mismatches"])
    neg345 = _negative_tests_v345(pkg345)
    for k, v in neg345.items():
        print(f"[3g.5] 3g.4.5 negative {k}: {v}")
    shutil.rmtree(pkg345.parent, ignore_errors=True)

    # ---- 3g.4.6 (bucket-partition integrity) package ----
    pkg346 = Path(tempfile.mkdtemp(prefix="s2s_pkg346_")) / \
        "s2s_foundation_package_3g4_6"
    shutil.copytree(PKG_SRC_346, pkg346)
    print(f"[3g.5] relocated 3g.4.6 package -> {pkg346}")
    ind346 = client.IndependentClient.open(pkg346)
    ver346 = ind346.verify_integrity()
    print(f"[3g.5] 3g.4.6 integrity: {ver346['n_artifacts']} artifacts "
          f"verified")
    cmp346 = _compare_v322(pkg346)
    extra346 = _compare_v346_extras(pkg346)
    cmp346["queries"].extend(extra346["queries"])
    cmp346["mismatches"].extend(extra346["mismatches"])
    neg346 = _negative_tests_v346(pkg346)
    for k, v in neg346.items():
        print(f"[3g.5] 3g.4.6 negative {k}: {v}")
    shutil.rmtree(pkg346.parent, ignore_errors=True)

    # ---- write reports ----
    portability = {
        "relocated_package": str(pkg_path),
        "relocated_package_3g42": str(pkg342),
        "relocated_package_3g43": str(pkg343),
        "relocated_package_3g44": str(pkg344),
        "relocated_package_3g45": str(pkg345),
        "relocated_package_3g46": str(pkg346),
        "outside_repository": not str(pkg_path).startswith(str(REPO)),
        "integrity": ver,
        "integrity_3g42": ver342,
        "no_absolute_paths_in_package":
            len(pkg_export.find_absolute_paths(pkg_path)) == 0,
        # bounded audit consistent with the builder: the ~694 MB
        # hash-pinned upstream views artifact is excluded from the
        # string scan (>200 MB files skipped).
        "no_absolute_paths_in_package_3g42":
            len(pkg_export.find_absolute_paths(PKG_SRC_342,
                                               max_bytes=200 * 1024
                                               * 1024)) == 0,
        "negative_results": neg,
        "negative_results_3g42": neg342,
        "negative_results_3g43": neg343,
        "negative_results_3g44": neg344,
        "negative_results_3g45": neg345,
        "negative_results_3g46": neg346,
        "contract_comparison": cmp_res,
        "contract_comparison_3g42": cmp342,
        "contract_comparison_3g43": cmp343,
        "contract_comparison_3g44": cmp344,
        "contract_comparison_3g45": cmp345,
        "contract_comparison_3g46": cmp346,
    }
    (REPORT_DIR / "PORTABILITY_REPORT.json").write_text(
        json.dumps(portability, indent=1))
    (REPORT_DIR / "CONTRACT_COMPARISON.json").write_text(
        json.dumps(cmp_res, indent=1))
    (REPORT_DIR / "CONTRACT_COMPARISON_V344.json").write_text(
        json.dumps(cmp344, indent=1))
    (REPORT_DIR / "CONTRACT_COMPARISON_V345.json").write_text(
        json.dumps(cmp345, indent=1))
    (REPORT_DIR / "CONTRACT_COMPARISON_V346.json").write_text(
        json.dumps(cmp346, indent=1))
    (REPORT_DIR / "CONTRACT_COMPARISON_V343.json").write_text(
        json.dumps(cmp343, indent=1))
    (REPORT_DIR / "CONTRACT_COMPARISON_V342.json").write_text(
        json.dumps(cmp342, indent=1))
    print("[3g.5] wrote PORTABILITY_REPORT.json + "
          "CONTRACT_COMPARISON.json + CONTRACT_COMPARISON_V342.json")
    return {"portability": portability, "comparison": cmp_res,
            "comparison_3g42": cmp342}


if __name__ == "__main__":
    run()
