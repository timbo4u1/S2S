"""7A.3 — passport hardening + v3.2.2 corpus views for RealWorld.

Mirrors milestone_3g/runner2.py. The frozen selection module is
used UNMODIFIED; only its dataset-provenance constant
ASSOCIATION_EVIDENCE is replaced at call time with the RealWorld
value from spec_rw (the PAMAP2 constant describes a shared
col-0 timestamp that does not exist here). Selection RULES are
byte-identical -> POLICY_VERSION stays 3g.2.selection.v3.2.2.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g import selection
from experiments.cross_embodiment.milestone_3g import (
    verifier as verifier_pamap2)  # unused; rw verifier below
from experiments.cross_embodiment.milestone_realworld import (
    harden_rw as harden, passport_rw as passport,
    spec_rw as spec, views_rw as views,
    verifier_rw as verifier)

HERE = Path(__file__).resolve().parent
OUT_V1 = HERE / "outputs"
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


def run() -> dict:
    OUT_V2.mkdir(parents=True, exist_ok=True)
    v1_path = OUT_V1 / "passports.jsonl.gz"
    v1_manifest = json.loads(
        (OUT_V1 / "reproducibility_manifest.json").read_text())

    rep_v1 = verifier.verify_file(v1_path)
    (OUT_V2 / "verifier_report_v1.json").write_text(
        json.dumps(rep_v1, indent=1))
    print(f"[rw-3g.2] v1 verify: {rep_v1['n_passports']} passports, "
          f"{rep_v1['n_passports_with_issues']} with issues",
          flush=True)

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
    print(f"[rw-3g.2] v2 verify: {rep_v2['n_passports']} passports, "
          f"{rep_v2['n_passports_with_issues']} with issues",
          flush=True)

    # --- inject RealWorld association evidence, build v3.2.2 views
    orig = selection.ASSOCIATION_EVIDENCE
    selection.ASSOCIATION_EVIDENCE = spec.ASSOCIATION_EVIDENCE
    try:
        views_doc = selection.build_corpus_views_v3_2_2(v2)
    finally:
        selection.ASSOCIATION_EVIDENCE = orig
    views_doc["input"]["passports_artifact"] = "passports_v2.jsonl.gz"
    views_doc["input"]["passports_sha256"] = _sha256_file(v2_gz)
    views_doc["input"]["association_evidence_source"] = (
        "spec_rw.ASSOCIATION_EVIDENCE injected at runtime; "
        "selection rules unmodified (3g.2.selection.v3.2.2)")
    (OUT_V2 / "corpus_views_v3_2_2.json").write_text(
        json.dumps(views_doc))

    # legacy v1 compatibility views
    views_doc_v1 = selection.build_corpus_views(v2)
    views_doc_v1["input"]["passports_artifact"] = \
        "passports_v2.jsonl.gz"
    views_doc_v1["input"]["passports_sha256"] = \
        _sha256_file(v2_gz)
    (OUT_V2 / "corpus_views_v2.json").write_text(
        json.dumps(views_doc_v1))

    summary = views.summarize(v2)
    summary["subjects"] = [s["subject_id"]
                           for s in v1_manifest["subjects"]]
    summary["passport_schema_version"] = harden.PASSPORT_SCHEMA_VERSION
    (OUT_V2 / "assessment_summary_v2.json").write_text(
        json.dumps(summary, indent=1))

    manifest = {
        "milestone": "7A.3-realworld-3g.2",
        "passport_schema_version": harden.PASSPORT_SCHEMA_VERSION,
        "selection_policy_version": selection.POLICY_VERSION_V3_2_2,
        "spec_version": spec.SPEC_VERSION,
        "association_evidence": spec.ASSOCIATION_EVIDENCE,
        "engine": {"module": spec.ENGINE_MODULE,
                   "file": spec.ENGINE_FILE,
                   "scoring_version": spec.SCORING_VERSION,
                   "modification": "none (read-only)"},
        "inputs": {
            "v1_passports": "outputs/passports.jsonl.gz",
            "v1_passports_sha256": _sha256_file(v1_path),
            "v1_manifest": "outputs/reproducibility_manifest.json",
        },
        "outputs": {
            "passports_v2": "v2/passports_v2.jsonl.gz",
            "passports_v2_sha256": _sha256_file(v2_gz),
            "verifier_v1": "v2/verifier_report_v1.json",
            "verifier_v2": "v2/verifier_report_v2.json",
            "corpus_views_v322": "v2/corpus_views_v3_2_2.json",
            "corpus_views_v1": "v2/corpus_views_v2.json",
            "summary": "v2/assessment_summary_v2.json",
        },
        "totals": {"n_passports": len(v2),
                   "n_temporal_windows":
                       views_doc["temporal_window"]
                       ["n_temporal_windows"],
                   "n_bundles":
                       views_doc["multi_device_bundle"]["n_bundles"]},
    }
    (OUT_V2 / "reproducibility_manifest_v2.json").write_text(
        json.dumps(manifest, indent=1))
    print(f"[rw-3g.2] wrote {OUT_V2} ({len(v2)} passports)",
          flush=True)
    return summary


if __name__ == "__main__":
    run()
