#!/usr/bin/env python3
"""3G.4.7 structural validation — apply the remediated strict
coverage gate to EVERY producer-emitted sample_coverage record in
corpus_views_v3_2_2.json (all use cases, all bundle members).

No source rows are read; this validates the coverage-evidence
surface exhaustively. Row-level retrieval remains proven
separately by retrieval_proof_7a1.json.
"""
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
M3G4 = REPO / "experiments/cross_embodiment/milestone_3g/" \
    "milestone_3g4"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(M3G4))
from consumer_3g4_7 import (  # noqa: E402
    FoundationPackageRowBoundsFix as F)

VIEWS = (M3G4 / "s2s_foundation_package_3g4_6/views/"
         "corpus_views_v3_2_2.json")
OUT = Path(__file__).resolve().parent / \
    "structural_validation_3g47.json"


def main():
    doc = json.loads(VIEWS.read_text())
    gate = F._coverage_retrieval_gate_strict
    per_uc = {}
    state_hist = Counter()
    basis_hist = Counter()
    n_cov = 0
    for uc, view in doc["multi_device_bundle"]["views"].items():
        members = view.get("bundle_members", {})
        tally = Counter()
        for b in members.values():
            comp = (b.get("completeness") or {})
            for lbl, diag in (comp.get("member_diagnostics")
                              or {}).items():
                cov = diag.get("sample_coverage")
                if not isinstance(cov, dict):
                    tally["NO_COVERAGE_DICT"] += 1
                    continue
                n_cov += 1
                state_hist[(cov.get("row_bounds_state"),
                            cov.get("coverage_basis"),
                            cov.get("coverage_ok"),
                            cov.get("row_bounds_valid"))] += 1
                basis_hist[cov.get("coverage_basis")] += 1
                err = gate(cov)
                tally["PASS" if err is None
                      else err["error_code"]] += 1
        per_uc[uc] = dict(tally)
    out = {"artifact": str(VIEWS.relative_to(REPO)),
           "consumer_revision": F.CONSUMER_REVISION,
           "n_coverage_records": n_cov,
           "per_use_case": per_uc,
           "state_basis_ok_valid_histogram": {
               str(k): v for k, v in state_hist.most_common()},
           "coverage_basis_histogram": dict(basis_hist)}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items()
                      if k != "state_basis_ok_valid_histogram"},
                     indent=1)[:2000])
    print("histogram:", out["state_basis_ok_valid_histogram"])


if __name__ == "__main__":
    main()
