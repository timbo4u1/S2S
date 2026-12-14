"""Exhaustive Evidence Passport verifier for 3G.2.

Re-derives every use-case verdict from the stored dimension statuses and
compares it against the stored verdict — independently of how the
passport was produced. Also checks dimension completeness, canonical
reason-code presence, evidence references, and scope/inheritance
consistency. Read-only: it reports mismatches, never rewrites.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from experiments.cross_embodiment.milestone_realworld import spec_rw as spec

VALID_STATUSES = {"PASS", "WARNING", "NOT_ASSESSED", "REJECTED"}
VALID_VERDICTS = set(spec.USE_CASE_VERDICTS)

# Independent re-statement of the approved verdict rules (plan section 2).
# Kept separate from verdicts.py on purpose: the verifier must not import
# the implementation it is checking.
_GATING = {
    uc: tuple(profile["mandatory"]) for uc, profile in
    spec.USE_CASES.items()}
_REQUIRED_EMBODIMENT = {
    uc: set(profile["required_embodiment_scopes"])
    for uc, profile in spec.USE_CASES.items()}


def _expected_verdict(embodiment_type: str,
                      dims: Dict[str, Dict[str, Any]], uc: str) -> str:
    if embodiment_type not in _REQUIRED_EMBODIMENT[uc]:
        return "BLOCKED_NOT_ESTABLISHED"
    statuses = [dims[d]["status"] for d in _GATING[uc]]
    if "REJECTED" in statuses:
        return "INADMISSIBLE"
    if "NOT_ASSESSED" in statuses:
        return "BLOCKED_NOT_ESTABLISHED"
    if "WARNING" in statuses:
        return "CONDITIONAL"
    return "ADMISSIBLE"


def verify_passport(p: Dict[str, Any]) -> List[str]:
    """Return a list of issue strings; empty means fully consistent."""
    issues: List[str] = []
    sid = p.get("segment_id", "<no segment_id>")

    # --- structure ---
    dims = p.get("dimensions", {})
    for d in spec.DIMENSIONS:
        if d not in dims:
            issues.append(f"{sid}: missing dimension {d}")
            continue
        dim = dims[d]
        st = dim.get("status")
        if st not in VALID_STATUSES:
            issues.append(f"{sid}: dimension {d} invalid status {st!r}")
        if not dim.get("measured_at_scope"):
            issues.append(f"{sid}: dimension {d} missing scope")
        if not isinstance(dim.get("evidence_refs"), list):
            issues.append(f"{sid}: dimension {d} evidence_refs not a list")
        inh = dim.get("inherited_from")
        if dim.get("inheritance_permitted") != (inh is not None):
            issues.append(f"{sid}: dimension {d} inheritance flag "
                          "inconsistent with inherited_from")

    # scope identity
    scope = p.get("scope", {})
    for k in ("dataset", "participant", "device"):
        if not scope.get(k):
            issues.append(f"{sid}: missing scope.{k}")

    emb = p.get("embodiment", {}).get("type")
    if not emb:
        issues.append(f"{sid}: missing embodiment.type")
        emb = ""

    ucs = p.get("use_case_verdicts", {})
    top_codes = set(p.get("reason_codes", []))
    for uc in spec.USE_CASES:
        res = ucs.get(uc)
        if res is None:
            issues.append(f"{sid}: missing use-case verdict {uc}")
            continue
        v = res.get("verdict")
        if v not in VALID_VERDICTS:
            issues.append(f"{sid}: {uc} invalid verdict {v!r}")
            continue
        # verdict re-derivation (only when all gating dims present)
        if all(d in dims for d in _GATING[uc]):
            exp = _expected_verdict(emb, dims, uc)
            if v != exp:
                issues.append(f"{sid}: {uc} verdict {v} != "
                              f"re-derived {exp}")
        codes = res.get("reason_codes", [])
        # canonical code must exist in the UC entry and top-level set
        canon = spec.rc_verdict(uc, v)
        if canon not in codes:
            issues.append(f"{sid}: {uc} missing canonical reason code "
                          f"{canon}")
        if canon not in top_codes:
            issues.append(f"{sid}: {uc} canonical code absent from "
                          "passport reason_codes")
        # every mandatory dimension must carry a DIM: code — but only
        # when the embodiment gate did not short-circuit the verdict
        # (embodiment-blocked verdicts carry UC_BLOCK instead).
        if emb in _REQUIRED_EMBODIMENT[uc]:
            for d in _GATING[uc]:
                if d in dims and \
                        f"DIM:{d}:{dims[d]['status']}" not in codes:
                    issues.append(f"{sid}: {uc} missing DIM code for {d}")
        # non-ADMISSIBLE verdicts need an explanatory code
        if v != "ADMISSIBLE" and not any(
                c.startswith(("REASON:", "UC_BLOCK:")) for c in codes):
            issues.append(f"{sid}: {uc} {v} has no explanatory code")

    return issues


def verify_file(path: Path) -> Dict[str, Any]:
    """Stream-verify a .jsonl or .jsonl.gz passport file."""
    import gzip
    opener = gzip.open if str(path).endswith(".gz") else open
    n = 0
    n_bad = 0
    issue_counter: Dict[str, int] = {}
    verdict_mismatches = 0
    examples: List[str] = []
    with opener(path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n += 1
            p = json.loads(line)
            issues = verify_passport(p)
            if issues:
                n_bad += 1
                for i in issues:
                    key = i.rsplit(":", 1)[-1][:80] \
                        if ":" in i else i[:80]
                    # bucket by issue class, not per-segment detail
                    cls = ("missing canonical" if "canonical" in i
                           else "verdict mismatch" if "!=" in i
                           else "missing DIM" if "DIM code" in i
                           else "explanatory" if "explanatory" in i
                           else "other")
                    issue_counter[cls] = issue_counter.get(cls, 0) + 1
                    if "!=" in i:
                        verdict_mismatches += 1
                    if len(examples) < 50:
                        examples.append(i)
    return {
        "file": str(path),
        "n_passports": n,
        "n_passports_with_issues": n_bad,
        "issue_class_counts": dict(sorted(issue_counter.items(),
                                          key=lambda kv: -kv[1])),
        "verdict_mismatches": verdict_mismatches,
        "issue_examples": examples,
    }
