"""Milestone 3G.2 — Evidence Passport hardening (schema 3g.2.0).

Transforms 3G.1 passports (schema 3g.1.0) into hardened 3g.2.0 passports
WITHOUT re-running the PhysicsEngine: law-level results, dimension
statuses and verdicts are preserved verbatim; the transform adds

- a formal schema block and bumped passport_version,
- per-dimension assessment-engine version, reason codes and limitations,
- explicit continuity-gap context (skipped invalid windows, elapsed
  timestamp gap, whether engine continuity spans the gap),
- re-derived use-case verdicts through the corrected verdicts.py so the
  canonical ``UC:<uc>:<verdict>`` reason code is present on every
  verdict (3G.1 audit finding).

Verdict *values* are unchanged — only the reason-code vocabulary is
completed. Original 3G.1 outputs are never modified.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Tuple

from experiments.cross_embodiment.milestone_realworld import (
    passport_rw as passport, spec_rw as spec, verdicts_rw as verdicts)

PASSPORT_SCHEMA_ID = "s2s_evidence_passport"
PASSPORT_SCHEMA_VERSION = "3g.2.0"
PRIOR_PASSPORT_VERSION = "3g.1.0"

# dimension -> engine attribution
_ENGINE_DIMS = {"physical_validity"}
_ADAPTER_MODULE = "experiments.cross_embodiment.milestone_realworld.dimensions_rw"


def _dim_reason_codes(dim: str, dim_obj: Dict[str, Any]) -> List[str]:
    st = dim_obj["status"]
    codes = [f"DIM:{dim}:{st}"]
    det = dim_obj.get("details", {})
    reason = det.get("reason")
    if reason:
        codes.append(f"REASON:{dim}:{st}:{reason}"[:160])
    for k in ("laws_failed",):
        v = det.get(k)
        if isinstance(v, list) and v:
            codes.append(f"REASON:{dim}:{st}:laws_failed="
                         f"{','.join(sorted(v)[:5])}"[:160])
    return codes


def _assessment_engine(dim: str, dim_obj: Dict[str, Any]) -> Dict[str, Any]:
    if dim in _ENGINE_DIMS:
        det = dim_obj.get("details", {})
        if det.get("reason") == "INVALID_INPUT_PRESENT" or \
                det.get("reason") == "ENGINE_NOT_RUN":
            return {"module": spec.ENGINE_MODULE, "file": spec.ENGINE_FILE,
                    "scoring_version": spec.SCORING_VERSION,
                    "status": "not_run"}
        return {"module": spec.ENGINE_MODULE, "file": spec.ENGINE_FILE,
                "scoring_version": spec.SCORING_VERSION,
                "status": "ran"}
    return {"module": _ADAPTER_MODULE, "version": spec.SPEC_VERSION,
            "status": "ran"}


def _dim_limitations(dim: str, dim_obj: Dict[str, Any]) -> List[str]:
    st = dim_obj["status"]
    lim = []
    if st == "NOT_ASSESSED":
        lim.append("dimension not assessed; must not be read as PASS")
    if st == "WARNING":
        lim.append("evidence present but limited; conditional use only")
    if dim == "semantic_observability" and st == "WARNING":
        lim.append("labels are unverified experimenter protocol labels")
    if dim == "compositional_evidence":
        lim.append("composition context (preconditions, object state, "
                   "contact) absent; level-3/4 readiness NOT_ASSESSED")
    if dim == "physical_validity":
        det = dim_obj.get("details", {})
        lim.append("IMU channels only; EMG/PPG/thermal laws NOT_ASSESSED")
    return lim


def harden_dimensions(p: Dict[str, Any]) -> None:
    """Add engine version, reason codes and limitations to each dimension."""
    for dim, dim_obj in p["dimensions"].items():
        dim_obj["assessment_engine"] = _assessment_engine(dim, dim_obj)
        dim_obj["reason_codes"] = _dim_reason_codes(dim, dim_obj)
        dim_obj["limitations"] = _dim_limitations(dim, dim_obj)


def continuity_index(passports: List[Dict[str, Any]]
                     ) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """Group passports by (participant, device), ordered by window index."""
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for p in passports:
        groups[(p["scope"]["participant"], p["scope"]["session"],
                p["scope"]["device"])].append(p)
    for g in groups.values():
        g.sort(key=lambda p: p["segment"]["window_index"])
    return groups


def _is_skipped(p: Dict[str, Any]) -> bool:
    det = p["dimensions"]["physical_validity"].get("details", {})
    return det.get("reason") == "INVALID_INPUT_PRESENT"


def annotate_continuity(passports: List[Dict[str, Any]]) -> None:
    """Attach explicit continuity-gap context to every passport.

    The PhysicsEngine is not re-run and its state semantics are not
    changed: for an assessed window, ``continuity`` records how many
    invalid windows were skipped since the previous assessed window in
    the same (subject, device) stream and the elapsed timestamp gap.
    Engine ``inter_window_continuity`` for that window was computed
    against the last *assessed* window, so it spans the gap.
    """
    for (_subj, _sess, _dev), group in continuity_index(passports).items():
        prev_assessed_t_end = None
        prev_widx = None
        run_skipped = 0
        for p in group:
            widx = p["segment"]["window_index"]
            seg = p["segment"]
            if _is_skipped(p):
                run_skipped += 1
                p["continuity"] = {
                    "role": "skipped_invalid_window",
                    "consecutive_skipped_in_run": run_skipped,
                    "engine_continuity_state": "not_updated",
                    "note": ("engine not run for this window; continuity "
                             "state carries from the last assessed "
                             "window in this stream"),
                }
                continue
            run_skipped = 0
            if prev_assessed_t_end is None:
                p["continuity"] = {
                    "role": "first_assessed_window_in_stream",
                    "windows_before_in_stream": widx,
                    "engine_continuity_state": "initialized",
                    "continuity_check_spans_gap": False,
                }
            else:
                skipped = widx - prev_widx - 1
                gap_s = float(seg["t_start_s"]) - float(prev_assessed_t_end)
                spans = skipped > 0
                p["continuity"] = {
                    "role": "assessed_window",
                    "windows_skipped_since_last_assessed": int(skipped),
                    "elapsed_timestamp_gap_s": round(gap_s, 6),
                    "continuity_check_spans_gap": bool(spans),
                    "engine_continuity_state": "carried",
                }
                if spans:
                    p["continuity"]["limitation"] = (
                        f"inter_window_continuity compared against the "
                        f"last assessed window across {skipped} skipped "
                        f"invalid window(s) / {gap_s:.2f} s; continuity "
                        "conclusions across the gap are limited")
                    p["limitations"].append(
                        "continuity evidence spans skipped invalid "
                        "window(s); see continuity block")
            prev_assessed_t_end = float(seg["t_end_s"])
            prev_widx = widx


def rederive_verdicts(p: Dict[str, Any]) -> None:
    """Recompute use-case verdicts via the corrected verdicts module.

    Verdict values must equal the stored 3G.1 values; only reason codes
    gain the canonical UC:<uc>:<verdict> entries. Mismatches are left in
    place for the verifier to report — never silently rewritten beyond
    this deterministic re-derivation.
    """
    dims = p["dimensions"]
    emb = p["embodiment"]["type"]
    p["use_case_verdicts"] = verdicts.evaluate_all(dims, emb)
    codes = []
    for uc, res in p["use_case_verdicts"].items():
        codes.extend(res["reason_codes"])
    p["reason_codes"] = sorted(set(codes))


def harden_passport(p: Dict[str, Any]) -> Dict[str, Any]:
    """Return a hardened 3g.2.0 copy of a 3G.1 passport."""
    q = dict(p)
    q["passport_version"] = PASSPORT_SCHEMA_VERSION
    q["schema"] = {
        "id": PASSPORT_SCHEMA_ID,
        "version": PASSPORT_SCHEMA_VERSION,
        "dimensions": list(spec.DIMENSIONS),
        "use_case_verdicts": list(spec.USE_CASES),
        "verdict_vocabulary": list(spec.USE_CASE_VERDICTS),
    }
    q["derived_from"] = {
        "milestone": "3G.1",
        "passport_version": PRIOR_PASSPORT_VERSION,
        "transform": "milestone_3g.harden",
        "engine_rerun": False,
    }
    q["dimensions"] = {d: dict(v) for d, v in p["dimensions"].items()}
    harden_dimensions(q)
    q["limitations"] = list(p.get("limitations", []))
    q["continuity"] = {}  # filled by annotate_continuity
    rederive_verdicts(q)
    return q


def harden_all(passports: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = [harden_passport(p) for p in passports]
    annotate_continuity(out)
    return out
