#!/usr/bin/env python3
"""7A.1 end-to-end retrieval & reconstruction proof.

Uses ONLY the remediated consumer
(consumer_3g4_7.FoundationPackageRowBoundsFix) — no external
provenance scripts substitute for the consumer path. The
rowmaps module is used solely as an INDEPENDENT cross-check
field comparator (it is also what the consumer calls internally;
the comparison verifies the consumer's own output).

Sample: up to 2 CONDITIONAL windows per subject per distinct
activity label (subjects 101-108, all 3 devices) + known
INADMISSIBLE / BLOCKED / no-ack denial cases.

Per record verifies: consumer retrieval succeeds, exact source
file + SHA-256 (consumer-enforced), row boundaries vs passport,
temporal ordering, field-for-field equality with independent
row-map extraction, segment identity, determinism (second
retrieve identical), and prohibition enforcement.
"""
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
M3G4 = REPO / "experiments/cross_embodiment/milestone_3g/" \
    "milestone_3g4"
PKG = M3G4 / "s2s_foundation_package_3g4_6"
HERE = Path(__file__).resolve().parent
IDX = REPO / "experiments/ml_selection_7a/windows_index.jsonl"
SRC = Path("/Users/timbo/S2S_data/pamap2")
UC = "human_activity_learning"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(M3G4))
from consumer_3g4_7 import open_rowbounds_fixed  # noqa: E402
from consumer import RestrictionError  # noqa: E402
from experiments.cross_embodiment.milestone_3g.milestone_3g4 \
    import rowmaps  # noqa: E402

NAMES = {0: "LYING", 1: "SITTING", 2: "STANDING", 3: "WALKING",
         4: "RUNNING", 5: "CYCLING", 6: "NORDIC", 7: "STAIRS"}
# known denial fixtures (verified in 7A benchmark)
DENIALS = [
    ("INADMISSIBLE", "sid:v1:cGFtYXAyOnN1YmplY3QxMDE6aGFuZDp3MDAwMjA="),
    ("BLOCKED_NOT_ESTABLISHED",
     "sid:v1:cGFtYXAyOnN1YmplY3QxMDM6aGFuZDp3MDAwMjA="),
]


def canon(row):
    # NaN-safe: float('nan') != float('nan'); source rows contain
    # literal "nan" fields (e.g. missing activityID), so compare
    # values through a NaN-normalizing representation.
    vals = tuple("NaN" if v != v else v for v in row["values"])
    return (row["source_row_index"], row["parsed_row_index"],
            row["timestamp_s"], vals)


def main():
    pkg = open_rowbounds_fixed(PKG)
    # sample: up to 2 conditional windows per (subject,label)
    by = defaultdict(list)
    for line in open(IDX):
        m = json.loads(line)
        if m["hal_verdict"] == "CONDITIONAL":
            by[(m["subject"], m["label"])].append(m)
    sample = []
    for (s, l), ms in sorted(by.items()):
        sample.extend((s, m) for m in ms[:2])
    print(f"sample windows: {len(sample)} "
          f"({len(set(s for s,_ in sample))} subjects, "
          f"{len(set(l for _,m in sample for l in [m['label']]))} "
          f"classes)")

    # passport bounds for cross-check
    bounds = {}
    with gzip.open(PKG / "passports/passports_v2.jsonl.gz",
                   "rt") as f:
        for line in f:
            p = json.loads(line)
            bounds[p["segment_id"]] = p["segment"]
    row_maps = json.loads(
        (PKG / "provenance/source_row_maps_v1.json")
        .read_text())["subjects"]
    pointers = {s["subject_id"]: s for s in json.loads(
        (PKG / "SOURCE_POINTERS.json").read_text())["subjects"]}

    out = {"consumer_revision": pkg.CONSUMER_REVISION,
           "package": str(PKG.relative_to(REPO)),
           "use_case": UC, "records": [], "denials": [],
           "summary": {}}
    n_ok = n_fail = 0
    det_checked = det_ok = 0

    for subject, m in sample:
        for dev, dinfo in m["devices"].items():
            sid = dinfo["segment_id"]
            rk = dinfo["record_key"]
            rec = {"subject": subject, "device": dev,
                   "window_index": m["window_index"],
                   "label": m["label"], "label_name": NAMES[m["label"]],
                   "segment_id": sid, "record_key": rk,
                   "verdict": dinfo["verdict"]}
            try:
                r1 = pkg.retrieve_record(
                    rk, UC, source_dirs=[SRC],
                    acknowledge_conditional=True)
                assert r1.get("status") != "RETRIEVAL_ERROR", \
                    r1.get("error_code")
                rows = r1["samples"]
                checks = {
                    "sample_count_256":
                        r1["sample_count"] == 256,
                    "ts_strictly_increasing": all(
                        b["timestamp_s"] > a["timestamp_s"]
                        for a, b in zip(rows, rows[1:])),
                    "bounds_match_passport":
                        r1["parsed_row_start"] ==
                        bounds[sid]["row_start"] and
                        r1["parsed_row_end_exclusive"] ==
                        bounds[sid]["row_end_exclusive"],
                    "n_samples_field":
                        r1["sample_count"] ==
                        bounds[sid]["n_samples"],
                    "source_sha256_present":
                        bool(r1.get("source_sha256")),
                    "record_key_echo":
                        r1.get("record_key") == rk,
                    "verdict_conditional":
                        r1["verdict"] == "CONDITIONAL",
                    "acknowledged": r1["acknowledged"] is True,
                    "completeness": r1["completeness"] ==
                        "COMPLETE",
                }
                # independent field-for-field cross-check
                seg = bounds[sid]
                exp = rowmaps.extract_segment_rows(
                    SRC / pointers[subject]["artifact"],
                    row_maps[subject], int(seg["row_start"]),
                    int(seg["row_end_exclusive"]) -
                    int(seg["row_start"]))
                checks["field_for_field_match"] = (
                    [canon(x) for x in rows] ==
                    [canon(x) for x in exp])
                # determinism: second retrieval identical
                r2 = pkg.retrieve_record(
                    rk, UC, source_dirs=[SRC],
                    acknowledge_conditional=True)
                checks["deterministic_retrieval"] = (
                    [canon(x) for x in r2["samples"]] ==
                    [canon(x) for x in rows])
                det_checked += 1
                det_ok += int(checks["deterministic_retrieval"])
                rec["checks"] = checks
                rec["ok"] = all(checks.values())
                n_ok += int(rec["ok"])
                n_fail += int(not rec["ok"])
            except Exception as e:
                rec["error"] = {"code": getattr(e, "code",
                                                type(e).__name__),
                                "message": str(e)[:200]}
                n_fail += 1
            out["records"].append(rec)

    # ---- prohibition enforcement ----
    for expect, rk in DENIALS:
        try:
            pkg.retrieve_record(rk, UC, source_dirs=[SRC],
                                acknowledge_conditional=True)
            out["denials"].append({"record_key": rk,
                                   "expected": expect,
                                   "result": "RETRIEVED (!!)"})
        except RestrictionError as e:
            out["denials"].append({"record_key": rk,
                                   "expected": expect,
                                   "result": "DENIED",
                                   "code": getattr(e, "code", "?")})
        except Exception as e:
            out["denials"].append({"record_key": rk,
                                   "expected": expect,
                                   "result": "ERROR",
                                   "code": getattr(e, "code",
                                                   type(e).__name__)})
    # CONDITIONAL without acknowledgement must deny
    try:
        pkg.retrieve_record(out["records"][0]["record_key"], UC,
                            source_dirs=[SRC])
        out["denials"].append({"record_key": "first-record",
                               "expected": "RESTRICTION_REQUIRED",
                               "result": "RETRIEVED (!!)"})
    except RestrictionError as e:
        out["denials"].append({
            "record_key": out["records"][0]["record_key"],
            "expected": "RESTRICTION_REQUIRED",
            "result": "DENIED", "code": getattr(e, "code", "?")})

    out["summary"] = {
        "records_attempted": len(out["records"]),
        "records_verified": n_ok,
        "records_failed": n_fail,
        "determinism_checks": det_checked,
        "determinism_ok": det_ok,
        "denial_cases": out["denials"],
        "subjects": sorted({r["subject"] for r in out["records"]}),
        "devices": sorted({r["device"] for r in out["records"]}),
        "classes": sorted({r["label"] for r in out["records"]}),
    }
    (HERE / "retrieval_proof_7a1.json").write_text(
        json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1)[:1200])


if __name__ == "__main__":
    main()
