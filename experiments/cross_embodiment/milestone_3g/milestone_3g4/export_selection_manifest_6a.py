#!/usr/bin/env python3
"""Milestone 6A — compact derived selection manifest exporter.

Emits ``selection_manifest_v1.csv``: one row per
(record_key, use_case, granularity[, group_ref]) decision, joined from
the APPROVED package artifacts only. This is a pure projection — it
re-implements NO selection logic; bucket decisions are copied verbatim
from the v3.2.2 views artifact and cross-checked against the record
index. Traceability fields pin the source artifact SHA-256, package
contract version and selection policy version.

Usage:
  python3 export_selection_manifest_6a.py --package <pkg_dir> \
      --out selection_manifest_v1.csv [--verify N]

--verify N additionally opens the package consumer and compares the
manifest's device_window bucket for N sampled record_keys against
``device_window_membership`` (authoritative package output).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

MANIFEST_SCHEMA = "selection_manifest_v1"
GRANS = ("device_window", "temporal_window", "multi_device_bundle")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_jsonl_gz(path: Path) -> Iterator[Dict[str, Any]]:
    with gzip.open(path, "rt") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _passport_brief(rec: Dict[str, Any]) -> Dict[str, Any]:
    scope = rec.get("scope") or {}
    pv = (rec.get("dimensions") or {}).get("physical_validity") or {}
    det = pv.get("details") or {}
    ucv = rec.get("use_case_verdicts") or {}
    verdicts = {uc: (v or {}).get("verdict")
                for uc, v in ucv.items()}
    seg = rec.get("segment") or {}
    return {
        "dataset": scope.get("dataset"),
        "subject": scope.get("participant"),
        "device": scope.get("device"),
        "stream": scope.get("stream"),
        "session": scope.get("session"),
        "window_index": seg.get("window_index"),
        "t_start_s": seg.get("t_start_s"),
        "t_end_s": seg.get("t_end_s"),
        "n_samples": seg.get("n_samples"),
        "uc_verdicts": verdicts,
        "physical_tier_ref": det.get("engine_tier_reference"),
        "physical_score_ref": det.get("engine_score_reference"),
        "laws_failed": ";".join(det.get("laws_failed") or []),
        "laws_not_assessed":
            ";".join(det.get("laws_not_assessed") or []),
        "low_confidence_passes":
            ";".join(det.get("low_confidence_passes") or []),
        "n_laws_assessed": det.get("n_laws_assessed"),
        "assessment_status_ref":
            det.get("assessment_status_reference"),
    }


def _group_rows(view: Dict[str, Any], groups_key: str,
                granularity: str, use_case: str,
                rk_to_groups: Dict[str, list]) -> Iterator[Dict]:
    """Emit one manifest dict per (record_key, group) membership."""
    groups = view.get(groups_key) or {}
    buckets = view.get("buckets") or {}
    cr = view.get("conditional_restrictions") or {}
    gid_bucket = {}
    for b, blk in buckets.items():
        for gid in (blk or {}).get("ids") or []:
            gid_bucket[gid] = b
    for rk, hits in rk_to_groups.items():
        for gid, lbl in hits:
            det = groups.get(gid) or {}
            comp = det.get("completeness") or {}
            md = (comp.get("member_diagnostics") or {}).get(lbl) or {}
            cov = md.get("sample_coverage") or {}
            yield {
                "use_case": use_case,
                "granularity": granularity,
                "group_ref": gid,
                "member_label": lbl,
                "bucket": gid_bucket.get(gid),
                "conditional_restrictions":
                    ";".join(cr.get(gid) or []),
                "member_complete": comp.get("complete"),
                "member_qualifying":
                    ";".join(comp.get("qualifying_members") or []),
                "coverage_basis": cov.get("coverage_basis"),
                "coverage_ok": cov.get("coverage_ok"),
            }


def export(package: Path, out_csv: Path,
           verify: int = 0) -> Dict[str, Any]:
    pkg = Path(package)
    manifest = json.loads((pkg / "manifest.json").read_text())
    contract = manifest.get("package_contract_version")
    policy = None

    # locate artifacts
    views_rel = next(a["path"] for a in manifest["artifacts"]
                     if a["path"].endswith("corpus_views_v3_2_2.json"))
    idx_rel = next(a["path"] for a in manifest["artifacts"]
                   if a["path"].endswith("passport_record_index_v2.jsonl.gz"))
    pps_rel = next(a["path"] for a in manifest["artifacts"]
                   if a["path"].endswith("passports_v2.jsonl.gz"))
    views_sha = _sha256_file(pkg / views_rel)

    views_doc = json.loads((pkg / views_rel).read_text())
    policy = views_doc.get("policy_version")

    # index: record_key -> segment_id, passport_ordinal
    idx = {}
    for e in _iter_jsonl_gz(pkg / idx_rel):
        idx[e["record_key"]] = {
            "segment_id": e.get("segment_id"),
            "passport_ordinal": e.get("passport_ordinal"),
            "exported_record_sha256":
                e.get("exported_record_sha256"),
        }

    # passports by ordinal
    pp_ord = {}
    for i, rec in enumerate(_iter_jsonl_gz(pkg / pps_rel)):
        pp_ord[i] = _passport_brief(rec)

    # device-window bucket maps + INVERTED group membership maps
    # per UC (record_key -> [(gid, label)]); built once, not per row
    dw_views = views_doc["device_window"]["views"]
    tw_views = views_doc["temporal_window"]["views"]
    mb_views = views_doc["multi_device_bundle"]["views"]

    def _dw_bucket_map(dv):
        m = {}
        for b, blk in (dv.get("buckets") or {}).items():
            for rk in (blk or {}).get("ids") or []:
                m[rk] = b
        return m

    def _rk_hits(gv, gkey):
        m = {}
        for gid, det in (gv.get(gkey) or {}).items():
            for lbl, keys in ((det or {}).get(
                    "member_record_keys") or {}).items():
                for rk in (keys or []):
                    m.setdefault(rk, []).append((gid, lbl))
        return m

    def _gid_bucket(gv):
        m = {}
        for b, blk in (gv.get("buckets") or {}).items():
            for gid in (blk or {}).get("ids") or []:
                m[gid] = b
        return m

    uc_tables = {}
    for uc in sorted(dw_views.keys()):
        dv = dw_views[uc]
        twv = tw_views.get(uc) or {}
        mbv = mb_views.get(uc) or {}
        uc_tables[uc] = {
            "dw_bucket": _dw_bucket_map(dv),
            "dw_cr": dv.get("conditional_restrictions") or {},
            "tw_hits": _rk_hits(twv, "member_verdicts"),
            "tw_groups": twv.get("member_verdicts") or {},
            "tw_gbucket": _gid_bucket(twv),
            "tw_cr": twv.get("conditional_restrictions") or {},
            "mb_hits": _rk_hits(mbv, "bundle_members"),
            "mb_groups": mbv.get("bundle_members") or {},
            "mb_gbucket": _gid_bucket(mbv),
            "mb_cr": mbv.get("conditional_restrictions") or {},
        }

    # record_key -> [(gid,label)] per granularity, per UC built lazily
    fields = [
        "record_key", "segment_id", "dataset", "subject", "device",
        "stream", "session", "window_index", "t_start_s", "t_end_s",
        "n_samples", "use_case", "granularity", "group_ref",
        "member_label", "bucket", "evidence_verdict",
        "member_complete", "member_qualifying", "coverage_basis",
        "coverage_ok", "conditional_restrictions",
        "physical_tier_ref", "physical_score_ref", "laws_failed",
        "laws_not_assessed", "low_confidence_passes",
        "n_laws_assessed", "assessment_status_ref",
        "selection_artifact_sha256", "package_contract_version",
        "selection_policy_version", "manifest_schema",
    ]

    n_rows = 0
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rk, meta in idx.items():
            brief = pp_ord.get(meta["passport_ordinal"], {})
            base = {
                "record_key": rk,
                "segment_id": meta.get("segment_id"),
                "dataset": brief.get("dataset"),
                "subject": brief.get("subject"),
                "device": brief.get("device"),
                "stream": brief.get("stream"),
                "session": brief.get("session"),
                "window_index": brief.get("window_index"),
                "t_start_s": brief.get("t_start_s"),
                "t_end_s": brief.get("t_end_s"),
                "n_samples": brief.get("n_samples"),
                "physical_tier_ref": brief.get("physical_tier_ref"),
                "physical_score_ref": brief.get("physical_score_ref"),
                "laws_failed": brief.get("laws_failed"),
                "laws_not_assessed": brief.get("laws_not_assessed"),
                "low_confidence_passes":
                    brief.get("low_confidence_passes"),
                "n_laws_assessed": brief.get("n_laws_assessed"),
                "assessment_status_ref":
                    brief.get("assessment_status_ref"),
                "selection_artifact_sha256": views_sha,
                "package_contract_version": contract,
                "selection_policy_version": policy,
                "manifest_schema": MANIFEST_SCHEMA,
            }
            ucv = brief.get("uc_verdicts") or {}
            for uc in sorted(uc_tables.keys()):
                tab = uc_tables[uc]
                bucket = tab["dw_bucket"].get(rk)
                row = dict(base)
                row.update({
                    "use_case": uc, "granularity": "device_window",
                    "group_ref": "", "member_label": "",
                    "bucket": bucket,
                    "evidence_verdict": ucv.get(uc),
                    "member_complete": "", "member_qualifying": "",
                    "coverage_basis": brief.get(
                        "assessment_status_ref"),
                    "coverage_ok": "",
                    "conditional_restrictions": ";".join(
                        tab["dw_cr"].get(rk) or []),
                })
                w.writerow(row); n_rows += 1

                # group granularities: find groups containing rk
                for gran, hits, groups, gbucket, gcr in (
                        ("temporal_window", tab["tw_hits"],
                         tab["tw_groups"], tab["tw_gbucket"],
                         tab["tw_cr"]),
                        ("multi_device_bundle", tab["mb_hits"],
                         tab["mb_groups"], tab["mb_gbucket"],
                         tab["mb_cr"])):
                    hits = hits.get(rk, [])
                    if not hits:
                        # emit an explicit no-membership row so the
                        # manifest never silently drops a record
                        row = dict(base)
                        row.update({
                            "use_case": uc, "granularity": gran,
                            "group_ref": "", "member_label": "",
                            "bucket": "NO_GROUP_MEMBERSHIP",
                            "evidence_verdict": ucv.get(uc),
                            "member_complete": "",
                            "member_qualifying": "",
                            "coverage_basis": "",
                            "coverage_ok": "",
                            "conditional_restrictions": "",
                        })
                        w.writerow(row); n_rows += 1
                    else:
                        for gid, lbl in hits:
                            det = groups.get(gid) or {}
                            comp = det.get("completeness") or {}
                            md = (comp.get("member_diagnostics")
                                  or {}).get(lbl) or {}
                            cov = md.get("sample_coverage") or {}
                            row = dict(base)
                            row.update({
                                "use_case": uc,
                                "granularity": gran,
                                "group_ref": gid,
                                "member_label": lbl,
                                "bucket": gbucket.get(gid),
                                "evidence_verdict": ucv.get(uc),
                                "member_complete": comp.get(
                                    "complete"),
                                "member_qualifying": ";".join(
                                    comp.get("qualifying_members")
                                    or []),
                                "coverage_basis":
                                    cov.get("coverage_basis"),
                                "coverage_ok": cov.get(
                                    "coverage_ok"),
                                "conditional_restrictions": ";".join(
                                    gcr.get(gid) or []),
                            })
                            w.writerow(row); n_rows += 1

    meta = {
        "manifest_schema": MANIFEST_SCHEMA,
        "package_dir": str(pkg),
        "package_contract_version": contract,
        "selection_policy_version": policy,
        "views_artifact": views_rel,
        "views_artifact_sha256": views_sha,
        "index_artifact": idx_rel,
        "passports_artifact": pps_rel,
        "record_keys": len(idx),
        "rows": n_rows,
        "csv": str(out_csv),
        "csv_sha256": _sha256_file(out_csv),
        "note": ("Derived projection of the approved package; "
                 "contains NO selection logic. Bucket decisions "
                 "are copied verbatim from the v3.2.2 views "
                 "artifact."),
    }
    out_csv.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=1))

    if verify:
        verify_report = _verify(pkg, out_csv, verify, idx)
        meta["verify"] = verify_report
        out_csv.with_suffix(".meta.json").write_text(
            json.dumps(meta, indent=1))
    return meta


def _verify(pkg: Path, csv_path: Path, n: int,
            idx: Dict[str, Any]) -> Dict[str, Any]:
    """Compare manifest dw buckets against the consumer's
    authoritative membership for a deterministic sample."""
    from experiments.cross_embodiment.milestone_3g.milestone_3g4 \
        import consumer
    c = consumer.FoundationPackage.open(pkg)
    c._require_verified()
    keys = sorted(idx.keys())
    step = max(1, len(keys) // n)
    sample = keys[::step][:n]
    # read manifest buckets from CSV for sampled keys
    want = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if (row["granularity"] == "device_window"
                    and row["record_key"] in set(sample)):
                want[(row["record_key"], row["use_case"])] = \
                    row["bucket"]
    mismatches = []
    checked = 0
    for uc in consumer.USE_CASES:
        for rk in sample:
            m = want.get((rk, uc))
            if m is None:
                continue
            try:
                auth = c.device_window_membership(rk, uc)["bucket"]
            except Exception as e:
                auth = f"ERROR:{e}"
            checked += 1
            if auth != m:
                mismatches.append({"record_key": rk, "use_case": uc,
                                   "manifest": m,
                                   "consumer": auth})
    return {"sampled_record_keys": len(sample),
            "comparisons": checked,
            "mismatches": mismatches[:20],
            "n_mismatches": len(mismatches)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verify", type=int, default=0,
                    help="sample size for consumer agreement check")
    args = ap.parse_args()
    meta = export(args.package, args.out, args.verify)
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
