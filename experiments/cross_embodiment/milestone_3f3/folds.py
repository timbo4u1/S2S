"""Frozen fold loading and validation for 3F.3A.1.

Reproduces the deterministic allocation from the technical plan Appendix B
and hard-verifies it against the frozen constants in ``spec.FROZEN_FOLDS``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from experiments.cross_embodiment.milestone_3f2b import mmfit_adapter
from experiments.cross_embodiment.milestone_3f3 import spec

SetKey = Tuple[int, int, str]  # (start_frame, end_frame, activity)


@dataclass(frozen=True)
class LabelSet:
    idx: int
    start_frame: int
    end_frame: int
    repetitions: int
    activity: str
    fold: Optional[int]  # None for the excluded single-set activity


def load_label_sets(data_root: Optional[object] = None,
                    label_rows: Optional[List[dict]] = None
                    ) -> List[LabelSet]:
    """Load w19 labels, assign folds, and validate against the frozen spec.

    ``label_rows`` may inject rows (tests); otherwise read via the 3F.2B
    loader from the resolved data root.
    """
    rows = (label_rows if label_rows is not None
            else mmfit_adapter.load_labels(data_root=data_root,
                                           session=spec.SESSION_ID))
    if len(rows) != spec.EXPECTED_TOTAL_SETS:
        raise ValueError(
            f"expected {spec.EXPECTED_TOTAL_SETS} label sets, got {len(rows)}")

    # Deterministic allocation: per activity sort by start_frame, deal
    # round-robin to folds 0,1,2 (excluded activity gets fold=None).
    by_act: Dict[str, List[dict]] = {}
    for r in rows:
        by_act.setdefault(r["activity"], []).append(r)

    assignment: Dict[SetKey, int] = {}
    for act in spec.RETAINED_ACTIVITIES:
        sets = sorted(by_act.get(act, []), key=lambda r: r["start_frame"])
        for j, r in enumerate(sets):
            assignment[(r["start_frame"], r["end_frame"], act)] = j % 3
    # Any retained-activity set missing from `rows` is an error.
    for act in spec.RETAINED_ACTIVITIES:
        n = len(by_act.get(act, []))
        expected = {"bicep_curls": 4}.get(act, 3)
        if n != expected:
            raise ValueError(f"{act}: expected {expected} sets, got {n}")

    out: List[LabelSet] = []
    for i, r in enumerate(rows):
        key = (r["start_frame"], r["end_frame"], r["activity"])
        if r["activity"] == spec.EXCLUDED_ACTIVITY:
            if key != spec.EXCLUDED_SET:
                raise ValueError(f"unexpected excluded-activity set: {key}")
            fold = None
        else:
            fold = assignment.get(key)
            if fold is None:
                raise ValueError(f"set not covered by frozen allocation: {key}")
        out.append(LabelSet(i, r["start_frame"], r["end_frame"],
                            r["repetitions"], r["activity"], fold))
    return out


def validate_frozen_allocation(sets: List[LabelSet]) -> dict:
    """Assert the computed assignment equals spec.FROZEN_FOLDS exactly."""
    computed: Dict[int, set] = {0: set(), 1: set(), 2: set()}
    for s in sets:
        if s.fold is not None:
            computed[s.fold].add((s.start_frame, s.end_frame, s.activity))
    for f in (0, 1, 2):
        expected = set(spec.FROZEN_FOLDS[f])
        if computed[f] != expected:
            raise AssertionError(
                f"fold {f} mismatch:\n extra={computed[f]-expected}\n"
                f" missing={expected-computed[f]}")
    # Class coverage: every retained activity >=1 held-out set per fold and
    # >=1 set remaining in that fold's train partition.
    coverage = {}
    for f in (0, 1, 2):
        held = {a for _, _, a in spec.FROZEN_FOLDS[f]}
        train_acts = {s.activity for s in sets
                      if s.fold is not None and s.fold != f}
        if held != set(spec.RETAINED_ACTIVITIES):
            raise AssertionError(f"fold {f} missing classes: {held}")
        if train_acts != set(spec.RETAINED_ACTIVITIES):
            raise AssertionError(f"fold {f} train missing classes")
        coverage[f] = {"held_out_sets": len(spec.FROZEN_FOLDS[f]),
                       "train_sets": sum(1 for s in sets
                                         if s.fold is not None and s.fold != f)}
    n_eligible = sum(1 for s in sets if s.fold is not None)
    if n_eligible != spec.EXPECTED_ELIGIBLE_SETS:
        raise AssertionError("eligible set count mismatch")
    return {"folds": coverage, "eligible_sets": n_eligible,
            "excluded_sets": sum(1 for s in sets if s.fold is None)}


def fold_membership(sets: List[LabelSet]) -> Dict[int, dict]:
    """Return {fold: {'test': [LabelSet], 'train': [LabelSet]}}."""
    out = {}
    eligible = [s for s in sets if s.fold is not None]
    for f in (0, 1, 2):
        out[f] = {
            "test": [s for s in eligible if s.fold == f],
            "train": [s for s in eligible if s.fold != f],
        }
    return out
