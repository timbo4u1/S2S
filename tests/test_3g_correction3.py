"""Audit Correction 3 — selection topology & completeness tests.

Verifies selection.py v3 (``build_corpus_views_v3`` and the
``*_v3`` granularity functions): canonical G_obs identity semantics,
(device_id, stream_id) membership granularity, per-device stream
requirements, validated sample coverage, and completeness-gated
verdict aggregation. Synthetic fixtures only, except the final
real-data regression.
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

UC_BUNDLE = "human_activity_learning"      # multi-device required
UC_SINGLE = "inertial_movement_pretraining"  # single-device optional
UC_SYNC = "contact_aware_manipulation"     # requires_synchronization

REAL_PASSPORTS = (REPO / "experiments" / "cross_embodiment"
                  / "milestone_3g" / "outputs" / "v2"
                  / "passports_v2.jsonl.gz")


def _passport(sid, subj="subjA", dev="hand", stream="acc16g+gyro",
              widx=0, dataset="dsX", session="sess1",
              embodiment="human_wearable", dataset_version=None,
              n_samples=256, row_bounds=True,
              rs=None, re_=None, verdict="ADMISSIBLE",
              verdicts=None, scope_extra=None, omit=()):
    """Minimal passport carrying every field the v3 selection path
    reads. ``omit`` removes named scope keys (unknown identity);
    ``scope_extra`` injects alias keys (conflict detection)."""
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
    """One passport per device (optionally extra streams)."""
    ps = []
    for i, d in enumerate(devices):
        st = (streams or {}).get(d, "acc16g+gyro")
        if isinstance(st, (list, tuple)):
            for j, s in enumerate(st):
                ps.append(_passport(
                    f"pamap2:{subj}:{d}:{s}:w{widx:05d}",
                    subj=subj, dev=d, stream=s, widx=widx, **kw))
        else:
            ps.append(_passport(
                f"pamap2:{subj}:{d}:{st}:w{widx:05d}",
                subj=subj, dev=d, stream=st, widx=widx, **kw))
    return ps


def _bundle_detail(views, uc=UC_BUNDLE):
    v = views["views"][uc]
    assert v["n_bundles"] == 1
    bid = next(iter(v["bundle_members"]))
    return v, bid, v["bundle_members"][bid]


def _bucket_of(views, uc=UC_BUNDLE):
    v = views["views"][uc]
    for b, blk in v["buckets"].items():
        if blk["ids"]:
            return b, blk["ids"][0]
    return None, None


# ================= A. unknown & conflicting identity =================

def test_unknown_session_not_admissible():
    ps = _bundle(omit=("session",))
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    assert md["completeness"]["identity"]["missing_identity_dims"] == \
        ["session_id"]
    assert v["buckets"]["blocked_retained"]["count"] == 1
    assert bid in v["buckets"]["blocked_retained"]["ids"]
    assert any("session_id" in r
               for r in v["conditional_restrictions"][bid])


def test_unknown_participant_not_admissible():
    ps = _bundle(omit=("participant",))
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    assert "participant_id" in \
        md["completeness"]["identity"]["missing_identity_dims"]
    assert bid in v["buckets"]["blocked_retained"]["ids"]


def test_unknown_dataset_not_admissible():
    ps = _bundle(omit=("dataset",))
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    assert "dataset_id" in \
        md["completeness"]["identity"]["missing_identity_dims"]
    assert bid in v["buckets"]["blocked_retained"]["ids"]


def test_unknown_embodiment_not_admissible():
    ps = _bundle(embodiment=None)
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    assert "embodiment_id" in \
        md["completeness"]["identity"]["missing_identity_dims"]
    assert bid in v["buckets"]["blocked_retained"]["ids"]


def test_unknown_device_not_valid_member():
    ps = _bundle()
    ps[0]["scope"].pop("device")          # hand -> unknown device
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    comp = md["completeness"]
    assert comp["missing_devices"] == ["hand"]
    diag = comp["member_diagnostics"]["unknown/acc16g+gyro"]
    assert diag["unknown_device_or_stream"] is True
    assert diag["valid_required_member"] is False
    assert bid in v["buckets"]["blocked_retained"]["ids"]


def test_unknown_stream_not_valid_member():
    ps = _bundle()
    ps[0]["scope"].pop("stream")          # hand -> unknown stream
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    comp = md["completeness"]
    assert "hand/acc16g+gyro" in \
        comp["missing_required_members"]
    assert bid in v["buckets"]["blocked_retained"]["ids"]


def test_conflicting_identity_aliases_detected():
    ps = _bundle(scope_extra={"dataset_id": "dsOTHER"})
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    ident = md["completeness"]["identity"]
    assert "dataset_id" in ident["conflicting_identity_dims"]
    assert bid in v["buckets"]["blocked_retained"]["ids"]
    # obs_graph reports the same conflict — canonical semantics agree
    assert obs_graph.scope_identity_conflicts(ps[0]) == ["dataset_id"]


def test_dataset_version_exemption_consistent():
    # dataset_version absent -> "unknown" but EXEMPT (G_obs parity);
    # complete bundle still reaches CONDITIONAL (WARNING cap), not
    # BLOCKED for identity reasons.
    ps = _bundle()  # no dataset_version anywhere
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    assert md["completeness"]["identity"]["identity_ok"] is True
    assert md["completeness"]["identity"]["dataset_version"] == \
        "unknown"
    assert bid in v["buckets"]["conditional"]["ids"]


def test_different_participants_never_merge():
    ps = _bundle(subj="subjA") + _bundle(subj="subjB")
    views = selection.bundle_views_v3(ps)
    assert views["n_bundles"] == 2
    v = views["views"][UC_BUNDLE]
    ids = v["buckets"]["conditional"]["ids"]
    assert len(ids) == 2
    parts = {md["participant_id"] for md in
             (v["bundle_members"][i] for i in ids)}
    assert parts == {"subjA", "subjB"}


def test_different_sessions_never_merge():
    ps = (_bundle(subj="subjA", session="sess1")
          + _bundle(subj="subjA", session="sess2"))
    views = selection.bundle_views_v3(ps)
    assert views["n_bundles"] == 2


def test_known_identity_control_admissible_path():
    ps = _bundle()
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    assert md["completeness"]["complete"] is True
    # association WARNING caps at CONDITIONAL — never ADMISSIBLE
    assert bid in v["buckets"]["conditional"]["ids"]
    assert v["buckets"]["selected"]["count"] == 0


# ================= B. multiple streams per device =================

def test_two_streams_same_device_preserved():
    ps = _bundle(streams={"hand": ["acc16g+gyro", "gyro"]})
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    members = md["members"]
    assert "hand/acc16g+gyro" in members
    assert "hand/gyro" in members
    assert "chest/acc16g+gyro" in members
    assert "ankle/acc16g+gyro" in members
    assert len(members) == 4  # nothing overwritten


def test_multiple_streams_no_overwrite():
    ps = _bundle(streams={"hand": ["acc16g+gyro", "gyro"],
                          "chest": ["acc16g+gyro", "mag"]})
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    seg_ids = [sid for lbl in md["members"].values()
               for sid in lbl]
    assert len(seg_ids) == len(set(seg_ids)) == 5


def test_duplicate_device_stream_window_detected():
    ps = _bundle()
    dup = _passport("pamap2:subjA:hand:acc16g+gyro:w00000:dup",
                    subj="subjA", dev="hand", widx=0)
    ps.append(dup)  # same (dev,stream,widx) as hand member
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    comp = md["completeness"]
    diag = comp["member_diagnostics"]["hand/acc16g+gyro"]
    assert diag["duplicate_or_conflicting"] is True
    assert diag["n_passports"] == 2
    assert "hand/acc16g+gyro" in comp["ambiguous_required_members"]
    assert bid in v["buckets"]["blocked_retained"]["ids"]


def test_conflicting_duplicate_records_fail_closed():
    # duplicate member whose second record carries a DIFFERENT
    # n_samples — conflicting membership must not pick a winner
    ps = _bundle()
    dup = _passport("pamap2:subjA:hand:acc16g+gyro:w00000:dup2",
                    subj="subjA", dev="hand", widx=0, n_samples=128,
                    rs=0, re_=128)
    ps.append(dup)
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    assert "hand/acc16g+gyro" in \
        md["completeness"]["ambiguous_required_members"]
    assert bid in v["buckets"]["blocked_retained"]["ids"]


def test_output_order_deterministic():
    ps = _bundle(subj="subjA") + _bundle(subj="subjB", widx=1)
    ps += _bundle(streams={"hand": ["acc16g+gyro", "gyro"]},
                  subj="subjC")
    v1 = selection.bundle_views_v3(list(ps))
    v2 = selection.bundle_views_v3(list(reversed(ps)))
    b1 = v1["views"][UC_BUNDLE]["bundle_members"]
    b2 = v2["views"][UC_BUNDLE]["bundle_members"]
    assert json.dumps(b1, sort_keys=True) == \
        json.dumps(b2, sort_keys=True)


# ================= C. per-device stream requirements =================

def test_per_device_requirements_declared():
    req = selection.USE_CASE_DEVICE_REQUIREMENTS_V3[UC_BUNDLE]
    assert set(req["required_devices"]) == {"hand", "chest", "ankle"}
    for dev in ("hand", "chest", "ankle"):
        contract = selection.DEVICE_STREAM_REQUIREMENTS[dev]
        assert contract["required_streams"] == ("acc16g+gyro",)
    # derived globals preserved for compatibility
    assert selection.REQUIRED_BUNDLE_DEVICES == ("hand", "chest",
                                               "ankle")
    assert selection.REQUIRED_BUNDLE_STREAMS == ("acc16g+gyro",)


def test_missing_stream_on_one_device_detected():
    # hand carries ONLY 'mag' — acc16g+gyro exists on chest/ankle but
    # must not satisfy hand's requirement
    ps = _bundle(streams={"hand": "mag"})
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    comp = md["completeness"]
    assert "hand/acc16g+gyro" in comp["missing_required_members"]
    assert "mag" in comp["unexpected_streams"].get("hand", [])
    assert bid in v["buckets"]["blocked_retained"]["ids"]


def test_unexpected_streams_represented_nonblocking():
    ps = _bundle(streams={"hand": ["acc16g+gyro", "mag"]})
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    comp = md["completeness"]
    assert comp["unexpected_streams"] == {"hand": ["mag"]}
    assert comp["complete"] is True       # extra stream doesn't gate
    assert bid in v["buckets"]["conditional"]["ids"]


def test_optional_streams_do_not_invalidate(monkeypatch):
    monkeypatch.setitem(
        selection.DEVICE_STREAM_REQUIREMENTS["hand"],
        "optional_streams", ("mag",))
    ps = _bundle(streams={"hand": ["acc16g+gyro", "mag"]})
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    comp = md["completeness"]
    assert comp["unexpected_streams"] == {}
    assert comp["complete"] is True
    assert bid in v["buckets"]["conditional"]["ids"]


def test_requirements_resolve_deterministically():
    v1 = selection.bundle_views_v3(_bundle())
    v2 = selection.bundle_views_v3(_bundle())
    r1 = v1["views"][UC_BUNDLE]["use_case_device_requirements"]
    r2 = v2["views"][UC_BUNDLE]["use_case_device_requirements"]
    assert json.dumps(r1, sort_keys=True) == \
        json.dumps(r2, sort_keys=True)
    assert set(r1) == set(spec.USE_CASES)


# ================= D. sample & temporal coverage =================

def _cov(views):
    v, bid, md = _bundle_detail(views)
    return md["completeness"]


def test_missing_n_samples_fails_closed():
    ps = _bundle(n_samples=None)
    views = selection.bundle_views_v3(ps)
    comp = _cov(views)
    for lbl in ("hand/acc16g+gyro", "chest/acc16g+gyro",
                "ankle/acc16g+gyro"):
        assert comp["sample_coverage"][lbl]["coverage_ok"] is False
        assert "n_samples_missing_or_non_integer" in \
            comp["sample_coverage"][lbl]["problems"]
        assert lbl in comp["invalid_required_members"]
    v, bid, _ = _bundle_detail(views)
    assert bid in v["buckets"]["blocked_retained"]["ids"]


def test_all_missing_samples_not_consistent():
    ps = _bundle(n_samples=None)
    groups = selection._temporal_groups_v3(ps)
    g = next(iter(groups.values()))
    comp = selection._bundle_completeness_v3(
        g, selection.USE_CASE_DEVICE_REQUIREMENTS_V3[UC_BUNDLE])
    counts = {c["n_samples"] for c in
              comp["sample_coverage"].values()}
    # missing counts are None — never collapse into 'consistent'
    assert counts == {None}
    assert comp["coverage_mismatched"] is False  # nothing to compare
    assert comp["complete"] is False


def test_boolean_n_samples_rejected():
    ps = _bundle(n_samples=True)
    comp = _cov(selection.bundle_views_v3(ps))
    assert all(c["coverage_ok"] is False for c in
               comp["sample_coverage"].values())


def test_zero_and_negative_samples_rejected():
    for bad in (0, -5):
        ps = _bundle(n_samples=bad)
        comp = _cov(selection.bundle_views_v3(ps))
        assert all("n_samples_non_positive" in c["problems"]
                   for c in comp["sample_coverage"].values())


def test_different_sample_counts_detected():
    ps = _bundle()
    ps[0]["segment"]["n_samples"] = 255   # hand only
    ps[0]["segment"]["row_end_exclusive"] = \
        ps[0]["segment"]["row_start"] + 255
    views = selection.bundle_views_v3(ps)
    comp = _cov(views)
    assert comp["coverage_mismatched"] is True
    v, bid, _ = _bundle_detail(views)
    assert bid in v["buckets"]["blocked_retained"]["ids"]
    assert any("sample_coverage_mismatch" in r
               for r in v["conditional_restrictions"][bid])


def test_span_mismatch_rejected():
    ps = _bundle(n_samples=256, rs=0, re_=255)  # span 255 != 256
    comp = _cov(selection.bundle_views_v3(ps))
    assert all("n_samples_span_mismatch" in c["problems"]
               for c in comp["sample_coverage"].values())


def test_missing_row_bounds_distinguished():
    ps = _bundle(row_bounds=False)
    comp = _cov(selection.bundle_views_v3(ps))
    for lbl, c in comp["sample_coverage"].items():
        assert c["row_bounds"] == "unavailable"
        assert c["row_bounds_valid"] is None     # not True
        assert c["coverage_ok"] is True          # n_samples still ok
    # and a validated case shows the contrast
    comp2 = _cov(selection.bundle_views_v3(_bundle()))
    for c in comp2["sample_coverage"].values():
        assert c["row_bounds"] == "present"
        assert c["row_bounds_valid"] is True


def test_same_window_index_not_sample_sync():
    # identical window_index + identical n_samples still yields only
    # CONDITIONAL — WARNING association is never upgraded to PASS
    ps = _bundle()
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    assert md["completeness"]["complete"] is True
    assert bid in v["buckets"]["conditional"]["ids"]
    assert v["association_evidence"]["status"] == "WARNING"


# ================= E. verdict semantics =================

def test_missing_mandatory_device_blocks():
    ps = _bundle(devices=("hand", "chest"))
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    assert md["completeness"]["missing_devices"] == ["ankle"]
    assert bid in v["buckets"]["blocked_retained"]["ids"]


def test_missing_mandatory_stream_blocks():
    ps = _bundle(streams={"ankle": "mag"})
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    assert "ankle/acc16g+gyro" in \
        md["completeness"]["missing_required_members"]
    assert bid in v["buckets"]["blocked_retained"]["ids"]


def test_incomplete_bundle_blocked_not_conditional():
    # v2 kept incomplete bundles CONDITIONAL; v3 must BLOCK them
    ps = _bundle(devices=("hand", "chest"))
    v3 = selection.bundle_views_v3(ps)
    v2 = selection.bundle_views_v2(ps)
    bid3 = next(iter(v3["views"][UC_BUNDLE]["bundle_members"]))
    bid2 = next(iter(v2["views"][UC_BUNDLE]["bundle_members"]))
    b3 = next(b for b, blk in
              v3["views"][UC_BUNDLE]["buckets"].items()
              if bid3 in blk["ids"])
    b2 = next(b for b, blk in
              v2["views"][UC_BUNDLE]["buckets"].items()
              if bid2 in blk["ids"])
    assert b3 == "blocked_retained"
    assert b2 == "conditional"   # documents the corrected divergence


def test_identity_ambiguity_blocks_admissible():
    ps = _bundle(scope_extra={"session_id": "sessDIFF"})
    views = selection.temporal_window_views_v3(ps)
    tw = views["views"][UC_BUNDLE]
    tid = next(iter(tw["member_verdicts"]))
    md = tw["member_verdicts"][tid]
    assert md["identity"]["identity_ok"] is False
    assert tid in tw["buckets"]["blocked_retained"]["ids"]


def test_single_device_uc_not_blocked_by_optionals():
    ps = _bundle(devices=("hand",))
    views = selection.bundle_views_v3(ps)
    v = views["views"][UC_SINGLE]
    bid = next(iter(v["bundle_members"]))
    md = v["bundle_members"][bid]
    assert md["multi_device_required"] is False
    # optional devices absent -> not a completeness failure
    assert md["completeness"]["missing_devices"] == []
    # member verdict ADMISSIBLE + WARNING assoc -> CONDITIONAL
    assert bid in v["buckets"]["conditional"]["ids"]


def test_complete_bundle_expected_verdict():
    ps = _bundle()
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    assert md["completeness"]["complete"] is True
    assert md["member_verdicts"] == {
        "hand/acc16g+gyro": "ADMISSIBLE",
        "chest/acc16g+gyro": "ADMISSIBLE",
        "ankle/acc16g+gyro": "ADMISSIBLE"}
    assert bid in v["buckets"]["conditional"]["ids"]


def test_warning_association_never_pass():
    ps = _bundle()
    views = selection.bundle_views_v3(ps)
    for uc, v in views["views"].items():
        assert v["association_evidence"]["status"] == "WARNING"
        assert v["buckets"]["selected"]["count"] == 0


# ================= extras =================

def test_unknown_members_not_discarded():
    ps = _bundle(omit=("session",))
    views = selection.temporal_window_views_v3(ps)
    tw = views["views"][UC_BUNDLE]
    tid = next(iter(tw["member_verdicts"]))
    md = tw["member_verdicts"][tid]
    # all three members still represented — nothing silently dropped
    assert len(md["member_streams"]) == 3
    assert md["n_passports"] == 3


def test_member_verdicts_worst_of():
    ps = _bundle(verdicts=None)
    ps[2]["use_case_verdicts"][UC_BUNDLE]["verdict"] = \
        "INADMISSIBLE"
    views = selection.bundle_views_v3(ps)
    v, bid, md = _bundle_detail(views)
    # completeness ok but worst member verdict dominates
    assert md["member_verdicts"]["ankle/acc16g+gyro"] == \
        "INADMISSIBLE"
    assert bid in v["buckets"]["excluded"]["ids"]


def test_temporal_window_does_not_claim_bundle_completeness():
    ps = _bundle(devices=("hand",))
    views = selection.temporal_window_views_v3(ps)
    tw = views["views"][UC_BUNDLE]
    tid = next(iter(tw["member_verdicts"]))
    md = tw["member_verdicts"][tid]
    # single-device window is still a valid temporal window (worst-of
    # member verdict); temporal windows carry no bundle-completeness
    # or association cap — chronology granularity only
    assert md["n_members"] == 1
    assert "completeness" not in md
    assert tid in tw["buckets"]["selected"]["ids"]


# ================= real-data regression =================

@pytest.mark.skipif(not REAL_PASSPORTS.exists(),
                    reason="3G.2 passports not present")
def test_real_data_v2_vs_v3_comparison():
    passports = []
    with gzip.open(REAL_PASSPORTS, "rt") as f:
        for line in f:
            if line.strip():
                passports.append(json.loads(line))
    assert len(passports) == 31851
    v2 = selection.bundle_views_v2(passports)
    v3 = selection.bundle_views_v3(passports)
    for uc in spec.USE_CASES:
        b2 = v2["views"][uc]["buckets"]
        b3 = v3["views"][uc]["buckets"]
        # v3 may move bundles conditional->blocked (completeness
        # gating) but must never increase 'selected'
        assert b3["selected"]["count"] <= b2["selected"]["count"]
        # same number of groups (identity dims unchanged for
        # well-formed passports)
        assert v3["views"][uc]["n_bundles"] == \
            v2["views"][uc]["n_bundles"]
    # every v3 bundle id exists in v2 (same group keys)
    ids2 = set(v2["views"][UC_BUNDLE]["bundle_members"])
    ids3 = set(v3["views"][UC_BUNDLE]["bundle_members"])
    assert ids3 == ids2
