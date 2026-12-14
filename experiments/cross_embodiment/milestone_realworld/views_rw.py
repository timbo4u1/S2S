"""Corpus views and summary reporting for 3G.1.

Views are derived exclusively from passports; the raw corpus and the
assessed corpus are never modified. Every segment keeps source references
and temporal order.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List

from experiments.cross_embodiment.milestone_realworld import spec_rw as spec


def build_views(passports: Iterable[Dict[str, Any]]
                ) -> Dict[str, Any]:
    """Group segment IDs by use-case verdict. Order preserved."""
    views: Dict[str, Dict[str, List[str]]] = {
        uc: {v: [] for v in spec.USE_CASE_VERDICTS}
        for uc in spec.USE_CASES}
    for p in passports:
        sid = p["segment_id"]
        for uc, res in p["use_case_verdicts"].items():
            views[uc][res["verdict"]].append(sid)
    return {"spec_version": spec.SPEC_VERSION, "views": views}


def summarize(passports: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(passports)
    dim_status = {d: Counter() for d in spec.DIMENSIONS}
    uc_verdict = {uc: Counter() for uc in spec.USE_CASES}
    per_subject = Counter()
    per_device = Counter()
    per_activity = Counter()
    reason_counter = Counter()
    engine_tiers = Counter()
    law_fail_counter = Counter()

    for p in passports:
        per_subject[p["scope"]["participant"]] += 1
        per_device[p["scope"]["device"]] += 1
        aid = p["dimensions"]["semantic_observability"]["details"].get(
            "activity_id")
        per_activity[str(aid)] += 1
        for d, dim in p["dimensions"].items():
            dim_status[d][dim["status"]] += 1
        for uc, res in p["use_case_verdicts"].items():
            uc_verdict[uc][res["verdict"]] += 1
            reason_counter.update(res["reason_codes"])
        phys = p["dimensions"]["physical_validity"]["details"]
        if phys.get("engine_tier_reference"):
            engine_tiers[phys["engine_tier_reference"]] += 1
        for law in phys.get("laws_failed", []):
            law_fail_counter[law] += 1

    return {
        "spec_version": spec.SPEC_VERSION,
        "n_segments": n,
        "dimension_status_distribution":
            {d: dict(c) for d, c in dim_status.items()},
        "use_case_verdict_distribution":
            {uc: dict(c) for uc, c in uc_verdict.items()},
        "retention_fractions": {
            uc: {v: (c / n if n else 0.0) for v, c in cnt.items()}
            for uc, cnt in uc_verdict.items()},
        "per_subject_windows": dict(sorted(per_subject.items())),
        "per_device_windows": dict(per_device),
        "per_activity_id_windows": dict(sorted(per_activity.items())),
        "engine_tier_reference_distribution": dict(engine_tiers),
        "law_failure_counts": dict(law_fail_counter.most_common()),
        "top_reason_codes": dict(reason_counter.most_common(40)),
    }
