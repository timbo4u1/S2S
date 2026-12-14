"""Milestone 3G.2 — passport hardening, exhaustive verification and
versioned corpus views.

Reads the ORIGINAL 3G.1 outputs (never modified), verifies them,
produces hardened 3g.2.0 passports, re-verifies, and emits versioned
selection views under outputs/v2/.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g import (harden, passport,
                                                     selection, spec,
                                                     verifier, views)

M3G_DIR = Path(__file__).resolve().parent
OUT_V1 = M3G_DIR / "outputs"
OUT_V2 = OUT_V1 / "v2"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_passports(path: Path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(data_dir: str = None) -> dict:
    OUT_V2.mkdir(parents=True, exist_ok=True)
    v1_path = OUT_V1 / "passports.jsonl.gz"
    v1_manifest = json.loads(
        (OUT_V1 / "reproducibility_manifest.json").read_text())

    # --- 1. verify original 3G.1 passports (read-only) ---
    rep_v1 = verifier.verify_file(v1_path)
    rep_v1["note"] = ("expected non-zero 'missing canonical' counts on "
                      "embodiment-blocked robot verdicts — the 3G.1 "
                      "audit finding this milestone corrects in v2")
    (OUT_V2 / "verifier_report_v1.json").write_text(
        json.dumps(rep_v1, indent=1))
    print(f"[3g.2] v1 verify: {rep_v1['n_passports']} passports, "
          f"{rep_v1['n_passports_with_issues']} with issues, "
          f"verdict_mismatches={rep_v1['verdict_mismatches']}", flush=True)

    # --- 2. load, harden, verify v2 ---
    passports = _load_passports(v1_path)
    v2 = harden.harden_all(passports)
    del passports

    v2_tmp = OUT_V2 / "passports_v2.jsonl"
    with open(v2_tmp, "w") as f:
        for p in v2:
            f.write(passport.to_jsonl(p) + "\n")
    with open(v2_tmp, "rb") as fi, \
            gzip.open(str(v2_tmp) + ".gz", "wb") as fo:
        shutil.copyfileobj(fi, fo, 1 << 20)
    v2_tmp.unlink()
    v2_gz = OUT_V2 / "passports_v2.jsonl.gz"

    rep_v2 = verifier.verify_file(v2_gz)
    (OUT_V2 / "verifier_report_v2.json").write_text(
        json.dumps(rep_v2, indent=1))
    print(f"[3g.2] v2 verify: {rep_v2['n_passports']} passports, "
          f"{rep_v2['n_passports_with_issues']} with issues, "
          f"verdict_mismatches={rep_v2['verdict_mismatches']}", flush=True)

    # --- 3. corpus views (granularities A/B/C) ---
    views_doc = selection.build_corpus_views(v2)
    views_doc["input"]["passports_artifact"] = "passports_v2.jsonl.gz"
    views_doc["input"]["passports_sha256"] = _sha256_file(v2_gz)
    views_doc["input"]["source_v1_manifest"] = (
        "outputs/reproducibility_manifest.json (3G.1, unmodified)")
    (OUT_V2 / "corpus_views_v2.json").write_text(
        json.dumps(views_doc))

    summary = views.summarize(v2)
    summary["subjects"] = v1_manifest.get("subjects", [])
    summary["passport_schema_version"] = harden.PASSPORT_SCHEMA_VERSION
    (OUT_V2 / "assessment_summary_v2.json").write_text(
        json.dumps(summary, indent=1))

    manifest = {
        "milestone": "3G.2",
        "passport_schema_version": harden.PASSPORT_SCHEMA_VERSION,
        "selection_policy_version": selection.POLICY_VERSION,
        "spec_version": spec.SPEC_VERSION,
        "engine": {"module": spec.ENGINE_MODULE, "file": spec.ENGINE_FILE,
                   "scoring_version": spec.SCORING_VERSION,
                   "modification": "none (read-only); no engine re-run"},
        "inputs": {
            "v1_passports": "outputs/passports.jsonl.gz",
            "v1_passports_sha256": _sha256_file(v1_path),
            "v1_manifest": "outputs/reproducibility_manifest.json",
            "v1_manifest_sha256": _sha256_file(
                OUT_V1 / "reproducibility_manifest.json"),
        },
        "outputs": {
            "passports_v2": "v2/passports_v2.jsonl.gz",
            "passports_v2_sha256": _sha256_file(v2_gz),
            "verifier_v1": "v2/verifier_report_v1.json",
            "verifier_v2": "v2/verifier_report_v2.json",
            "corpus_views": "v2/corpus_views_v2.json",
            "summary": "v2/assessment_summary_v2.json",
        },
        "totals": {"n_passports": len(v2),
                   "n_temporal_windows":
                       views_doc["temporal_window"]["n_temporal_windows"],
                   "n_bundles":
                       views_doc["multi_device_bundle"]["n_bundles"]},
        "scope": ("passport hardening + explainable corpus views only; "
                  "no model training, no downstream selection claims, "
                  "no universal score"),
    }
    (OUT_V2 / "reproducibility_manifest_v2.json").write_text(
        json.dumps(manifest, indent=1))
    print(f"[3g.2] wrote {OUT_V2} ({len(v2)} passports)", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()
    run(data_dir=args.data_dir)
