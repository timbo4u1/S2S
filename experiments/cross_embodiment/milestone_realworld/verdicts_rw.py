"""Use-case verdicts and reason codes for 3G.1.

Implements the plan's four outcomes: ADMISSIBLE / CONDITIONAL /
BLOCKED_NOT_ESTABLISHED / INADMISSIBLE. Evidence statuses are preserved;
the verdict never overwrites them. Per-use-case decisions are independent
— there is no global usability verdict.
"""

from __future__ import annotations

from typing import Any, Dict, List

from experiments.cross_embodiment.milestone_realworld import spec_rw as spec

STATUS_ORDER = {"PASS": 0, "WARNING": 1, "NOT_ASSESSED": 2, "REJECTED": 3}


def evaluate_use_case(uc: str, dimensions: Dict[str, Dict[str, Any]],
                      embodiment_type: str) -> Dict[str, Any]:
    """Compute one use-case verdict from dimension statuses."""
    profile = spec.USE_CASES[uc]
    codes: List[str] = []

    # Embodiment-scope gate: evidence from a human wearable can never
    # establish robot-calibrated physics or robot task semantics.
    if embodiment_type not in profile["required_embodiment_scopes"]:
        codes.append(f"UC_BLOCK:{uc}:EMBODIMENT_SCOPE_UNSUPPORTED:"
                     f"{embodiment_type}")
        codes.append(spec.rc_verdict(uc, "BLOCKED_NOT_ESTABLISHED"))
        return {"verdict": "BLOCKED_NOT_ESTABLISHED",
                "reason_codes": codes,
                "gating_dimensions": {}}

    gating = {}
    for dim in profile["mandatory"]:
        st = dimensions[dim]["status"]
        gating[dim] = st
        codes.append(f"DIM:{dim}:{st}")

    statuses = [gating[d] for d in profile["mandatory"]]
    if "REJECTED" in statuses:
        verdict = "INADMISSIBLE"
    elif "NOT_ASSESSED" in statuses:
        verdict = "BLOCKED_NOT_ESTABLISHED"
    elif "WARNING" in statuses:
        verdict = "CONDITIONAL"
    else:
        verdict = "ADMISSIBLE"

    for dim, st in gating.items():
        detail = dimensions[dim].get("details", {})
        reason = detail.get("reason") or detail.get("laws_failed") or ""
        if isinstance(reason, list):
            reason = ",".join(reason[:3])
        if st != "PASS":
            codes.append(f"REASON:{dim}:{st}:{reason}"[:160])
    codes.append(f"UC:{uc}:{verdict}")
    return {"verdict": verdict, "reason_codes": codes,
            "gating_dimensions": gating}


def evaluate_all(dimensions: Dict[str, Dict[str, Any]],
                 embodiment_type: str) -> Dict[str, Dict[str, Any]]:
    return {uc: evaluate_use_case(uc, dimensions, embodiment_type)
            for uc in spec.USE_CASES}
