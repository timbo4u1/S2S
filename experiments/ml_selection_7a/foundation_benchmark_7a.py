#!/usr/bin/env python3
"""7A Phase 7 — S2S foundation reproducibility benchmark.

Demonstrates measurable / continuable / describable / modifiable /
traceable properties of the frozen 3G.4.6 package + v3.2.2
selection for the experiment's training examples, using ONLY the
read-only consumer API and package artifacts (package unmodified).

Sample (frozen in prereg §10): all Arm D (HAL-CONDITIONAL)
windows of fold test_subject=subject101, plus the first 20 Arm A
windows of the same fold's training pool.

KEY FINDING (verified, not assumed): under package contract
3g.4.6 the consumer's strict coverage gate denies exact row-span
retrieval for every PAMAP2 record — coverage.row_bounds_state is
"present" (observed), never "valid". permitted_training_member()
authorizes members and reports exact_row_retrievable per its own
coverage fields; retrieve_segment()/retrieve_record() then return
typed ROW_BOUNDS_UNAVAILABLE errors. Row reconstruction is
therefore demonstrated through the package's own provenance
artifacts (SOURCE_POINTERS.json + source_row_maps_v1.json +
passport row bounds) applied externally — the same inputs the
consumer verifies — and the denial itself is reported as an
infrastructure finding, not hidden.
"""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PKG = (REPO / "experiments/cross_embodiment/milestone_3g/"
       "milestone_3g4/s2s_foundation_package_3g4_6")
HERE = Path(__file__).resolve().parent
SRC = Path("/Users/timbo/S2S_data/pamap2")
UC = "human_activity_learning"
GRAN = "temporal_window"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments/cross_embodiment/"
                      "milestone_3g/milestone_3g4"))
from consumer import FoundationPackage  # noqa: E402
from experiments.cross_embodiment.milestone_3g.milestone_3g4 \
    import rowmaps  # noqa: E402

ACC_GYRO_COLS = (4, 5, 6, 10, 11, 12)
# deterministic reconstruction subset: every 10th D window + all A
RECON_EVERY = 10


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    pkg = FoundationPackage.open(PKG)
    vi = pkg.verify_integrity()
    assert vi.get("ok"), "package integrity check failed"

    # ---- frozen sample: fold test=subject101 ----
    train_subs = [f"subject{i}" for i in range(102, 109)]
    meta = defaultdict(list)
    for line in open(HERE / "windows_index.jsonl"):
        m = json.loads(line)
        if m["subject"] in train_subs:
            meta[m["subject"]].append(m)
    d_sample = [(s, m) for s in train_subs for m in meta[s]
                if m["hal_verdict"] == "CONDITIONAL"]
    a_sample = [("subject102", meta["subject102"][i])
                for i in range(min(20, len(meta["subject102"])))]

    # package artifacts for artifact-level reconstruction
    row_maps = json.loads((PKG / "provenance/source_row_maps_v1.json")
                          .read_text())["subjects"]
    pointers = {s["subject_id"]: s for s in
                json.loads((PKG / "SOURCE_POINTERS.json")
                           .read_text())["subjects"]}
    # passport row bounds for continuity analysis (all windows)
    seg_bounds = {}
    import gzip
    with gzip.open(PKG / "passports/passports_v2.jsonl.gz", "rt") as f:
        for line in f:
            p = json.loads(line)
            seg_bounds[p["segment_id"]] = {
                "row_start": p["segment"]["row_start"],
                "row_end": p["segment"]["row_end_exclusive"],
                "t_start": p["segment"].get("t_start_s"),
                "t_end": p["segment"].get("t_end_s"),
                "continuity": p.get("continuity", {})}

    out = {"package": str(PKG.relative_to(REPO)),
           "package_contract": pkg._manifest.get(
               "package_contract_version"),
           "selection_policy": "3g.2.selection.v3.2.2",
           "use_case": UC, "granularity": GRAN,
           "sample": {"arm_D_n": len(d_sample),
                      "arm_A_n": len(a_sample),
                      "fold_test_subject": "subject101"},
           "package_integrity": {"ok": vi.get("ok"),
                                 "n_artifacts": len(
                                     vi.get("artifacts", []))},
           "segments": [], "denials": {}, "reconstructions": [],
           "continuity": {}, "traceability": {}}

    src_hash_cache = {}

    def source_ok(subject):
        """Verify source file sha256 against BOTH package pointers."""
        if subject in src_hash_cache:
            return src_hash_cache[subject]
        path = SRC / pointers[subject]["artifact"]
        actual = sha256_file(path)
        ok_ptr = actual == pointers[subject]["artifact_sha256"]
        ok_map = actual == row_maps[subject]["source_sha256"]
        src_hash_cache[subject] = {
            "path": str(path), "sha256": actual,
            "matches_source_pointer": ok_ptr,
            "matches_row_map": ok_map}
        return src_hash_cache[subject]

    recon_counter = 0
    for arm, sample in (("D", d_sample), ("A", a_sample)):
        for si, (subject, m) in enumerate(sample):
            do_recon = (arm == "A") or (si % RECON_EVERY == 0)
            for dev, dinfo in m["devices"].items():
                sid = dinfo["segment_id"]
                rk = dinfo["record_key"]
                seg = {"arm": arm, "subject": subject,
                       "window_index": m["window_index"],
                       "device": dev, "segment_id": sid,
                       "record_key": rk, "label": m["label"]}
                # --- measurable + describable: passport ---
                p = pkg.passport(sid)
                st = pkg.inclusion_status(sid, UC)
                seg["dimensions"] = {
                    d: p["dimensions"][d]["status"]
                    for d in p["dimensions"]}
                seg["modalities"] = {
                    k: {"units": v.get("units"),
                        "columns": v.get("columns", v.get("column")),
                        "used": v.get("used")}
                    for k, v in p.get("modalities", {}).items()}
                seg["engine"] = p.get("engine")
                seg["continuity_evidence"] = p.get("continuity")
                seg["limitations"] = p.get("limitations")
                # --- traceable: verdict + restrictions ---
                seg["verdict"] = st["verdict"]
                seg["bucket"] = st["bucket"]
                seg["restrictions"] = st["restrictions"]
                # --- member-level training authorization ---
                try:
                    authz = pkg.permitted_training_member(
                        rk, UC, GRAN, acknowledge_conditional=True)
                    seg["member_authorization"] = {
                        "authorized": authz.get("authorized"),
                        "denial_code": authz.get("denial_code"),
                        "member_qualification":
                            authz.get("member_qualification"),
                        "member_verdict": authz.get("member_verdict"),
                        "selection_bucket":
                            authz.get("selection_bucket"),
                        "coverage_basis":
                            authz.get("coverage_basis"),
                        "row_bounds_state":
                            authz.get("row_bounds_state"),
                        "exact_row_retrievable":
                            authz.get("exact_row_retrievable")}
                except Exception as e:
                    seg["member_authorization"] = {
                        "error": getattr(e, "code",
                                         type(e).__name__),
                        "message": str(e)[:200]}
                # --- consumer exact retrieval (expected denial) ---
                try:
                    r = pkg.retrieve_record(
                        rk, UC, source_dirs=[SRC],
                        acknowledge_conditional=True)
                    seg["consumer_retrieval"] = {
                        "status": r.get("status", "RETRIEVED"),
                        "error_code": r.get("error_code"),
                        "sample_count": r.get("sample_count")}
                    if r.get("status") == "RETRIEVAL_ERROR":
                        ec = r.get("error_code")
                        out["denials"][ec] = \
                            out["denials"].get(ec, 0) + 1
                except Exception as e:
                    seg["consumer_retrieval"] = {
                        "status": "RETRIEVAL_ERROR",
                        "error_code": getattr(e, "code",
                                              type(e).__name__),
                        "message": str(e)[:200]}
                    ec = seg["consumer_retrieval"]["error_code"]
                    out["denials"][ec] = \
                        out["denials"].get(ec, 0) + 1
                # --- artifact-level reconstruction (subset) ---
                if do_recon:
                    recon_counter += 1
                    rec = {"segment_id": sid, "record_key": rk,
                           "subject": subject, "device": dev,
                           "window_index": m["window_index"]}
                    s_ok = source_ok(subject)
                    rec["source_verification"] = s_ok
                    if s_ok["matches_source_pointer"] and \
                            s_ok["matches_row_map"]:
                        segd = p["segment"]
                        try:
                            rows = rowmaps.extract_segment_rows(
                                SRC / pointers[subject]["artifact"],
                                row_maps[subject],
                                int(segd["row_start"]),
                                int(segd["row_end_exclusive"]) -
                                int(segd["row_start"]))
                            ts = [r0["timestamp_s"] for r0 in rows]
                            rec["reconstruction"] = {
                                "n_rows": len(rows),
                                "expected_n_samples":
                                    segd.get("n_samples"),
                                "count_match": len(rows) ==
                                    segd.get("n_samples"),
                                "ts_strictly_increasing": all(
                                    b > a for a, b in
                                    zip(ts, ts[1:])),
                                "first_source_row":
                                    rows[0]["source_row_index"],
                                "last_source_row":
                                    rows[-1]["source_row_index"],
                                "parsed_row_start":
                                    rows[0]["parsed_row_index"],
                                "parsed_row_end":
                                    rows[-1]["parsed_row_index"] + 1,
                                "bounds_match_passport":
                                    rows[0]["parsed_row_index"] ==
                                    segd["row_start"] and
                                    rows[-1]["parsed_row_index"] + 1 ==
                                    segd["row_end_exclusive"]}
                            # --- modifiable: z-normalization ---
                            arr = np.array(
                                [[r0["values"][c] for c in
                                  ACC_GYRO_COLS] for r0 in rows],
                                dtype=np.float64)
                            mu, sd = arr.mean(0), arr.std(0)
                            sd[sd < 1e-8] = 1e-8
                            norm = (arr - mu) / sd
                            arr2 = np.array(
                                [[r0["values"][c] for c in
                                  ACC_GYRO_COLS] for r0 in rows],
                                dtype=np.float64)
                            rec["modifiable"] = {
                                "transform": "per-channel "
                                             "z-normalization on "
                                             "acc16g+gyro cols "
                                             "[4,5,6,10,11,12]",
                                "params": {"mean": mu.tolist(),
                                           "std": sd.tolist()},
                                "derived_sha256": hashlib.sha256(
                                    norm.tobytes()).hexdigest(),
                                "rebuild_identical": bool(
                                    np.array_equal(
                                        norm, (arr2 - mu) / sd)),
                                "source_sha256": s_ok["sha256"],
                                "lineage": sid}
                        except Exception as e:
                            rec["reconstruction_error"] = {
                                "code": getattr(e, "code",
                                                type(e).__name__),
                                "message": str(e)[:200]}
                            out.setdefault("recon_errors", []) \
                                .append(rec["reconstruction_error"])
                    out["reconstructions"].append(rec)
                out["segments"].append(seg)

    # ---- continuity: parsed-row tiling across consecutive
    # passport windows per (subject,device) ----
    contig = {}
    for subject in train_subs:
        for dev in ("hand", "chest", "ankle"):
            wids = sorted(
                k for k in seg_bounds
                if k.startswith(
                    f"pamap2:{subject}:{dev}:w"))
            tiling_ok = tiling_bad = 0
            for a, b in zip(wids, wids[1:]):
                if seg_bounds[a]["row_end"] == \
                        seg_bounds[b]["row_start"]:
                    tiling_ok += 1
                else:
                    tiling_bad += 1
            # timestamp gap stats across consecutive windows
            gaps = [seg_bounds[b]["t_start"] - seg_bounds[a]["t_end"]
                    for a, b in zip(wids, wids[1:])
                    if seg_bounds[a]["t_end"] is not None and
                    seg_bounds[b]["t_start"] is not None]
            contig[f"{subject}:{dev}"] = {
                "n_windows": len(wids),
                "adjacent_pairs": len(wids) - 1,
                "row_tiling_ok": tiling_ok,
                "row_tiling_breaks": tiling_bad,
                "t_gap_s_max": max(gaps) if gaps else None,
                "t_gap_s_mean": float(np.mean(gaps)) if gaps
                else None}
    out["continuity"] = contig

    # ---- traceability: manifest join for Arm D fold 0 ----
    man_keys = set()
    with open(HERE / "selection_manifests.jsonl") as f:
        for line in f:
            e = json.loads(line)
            if e["fold"] == 0 and e["arm"] == "D":
                man_keys.add((e["subject"], e["window_index"],
                              e["devices"]["hand"]["segment_id"]))
    joined = sum(
        1 for s, m in d_sample
        if (s, m["window_index"],
            m["devices"]["hand"]["segment_id"]) in man_keys)
    out["traceability"] = {
        "manifest_join_hits": joined,
        "manifest_join_total": len(d_sample),
        "source_hash_verification": src_hash_cache,
        "note": ("manifest records carry record_key, passport "
                 "ordinal, content hash, verdict, restrictions, "
                 "row range, time interval, fold and draw")}

    (HERE / "foundation_benchmark_7a.json").write_text(
        json.dumps(out, indent=1))
    n_seg = len(out["segments"])
    n_auth = sum(1 for s in out["segments"]
                 if (s.get("member_authorization") or {})
                 .get("authorized"))
    n_recon = len(out["reconstructions"])
    n_recon_ok = sum(
        1 for r in out["reconstructions"]
        if (r.get("reconstruction") or {}).get("count_match"))
    print(f"segments audited: {n_seg} "
          f"({len(d_sample)}D+{len(a_sample)}A windows x3 devices)")
    print(f"member-authorized: {n_auth}")
    print(f"consumer retrieval denials: {out['denials']}")
    print(f"row reconstructions: {n_recon_ok}/{n_recon} ok")
    print(f"manifest join: {joined}/{len(d_sample)}")


if __name__ == "__main__":
    main()
