"""Fail-closed subject/session aggregation for detector-validity
evaluation harnesses (6B.5).

The 6B.4 Opportunity evaluation exposed a bug class: per-subject
counters were overwritten between sessions, corrupting denominators.
This module makes the accumulation contract explicit and testable:

  * every (subject, session) pair is registered exactly once;
  * duplicate or missing session identifiers raise;
  * numerators/denominators are accumulated independently per subject
    across ALL of that subject's sessions before any rate is computed;
  * subject ordering and session ordering cannot change the result;
  * finalisation is idempotent and fails closed on incomplete data.
"""
from __future__ import annotations


class AggregationError(RuntimeError):
    pass


class SubjectAggregator:
    """Accumulate per-window outcomes keyed by (subject, session)."""

    def __init__(self):
        self._sessions = {}   # (subject, session) -> {"det": int, "tot": int}
        self._finalized = False

    def add_session(self, subject, session, detected, total):
        """Register one completed session's window outcomes.

        `detected`/`total` are ints for that session. Calling twice
        for the same (subject, session) raises — silent overwrite is
        exactly the 6B.4 bug.
        """
        if self._finalized:
            raise AggregationError("cannot add after finalize()")
        if not subject or not session:
            raise AggregationError("empty subject/session identifier")
        if not isinstance(detected, int) or not isinstance(total, int):
            raise AggregationError("counters must be int")
        if detected < 0 or total < 0 or detected > total:
            raise AggregationError(
                f"inconsistent counters det={detected} tot={total}")
        key = (subject, session)
        if key in self._sessions:
            raise AggregationError(f"duplicate session {key}")
        self._sessions[key] = {"detected": detected, "total": total}

    def add_window(self, subject, session, deteriorated):
        """Convenience: accumulate window-by-window. Still registers
        the session on first sight so a session with zero windows is
        detectable at finalize time via expect_session()."""
        if self._finalized:
            raise AggregationError("cannot add after finalize()")
        key = (subject, session)
        row = self._sessions.setdefault(key, {"detected": 0, "total": 0})
        if not isinstance(deteriorated, bool):
            raise AggregationError("deteriorated must be bool")
        row["total"] += 1
        row["detected"] += int(deteriorated)

    def expect_session(self, subject, session, min_windows=1):
        """Declare that a session MUST appear. finalize() fails if it
        never did — guards against silently dropped sessions."""
        if self._finalized:
            raise AggregationError("cannot expect after finalize()")
        self._sessions.setdefault(
            (subject, session), {"detected": 0, "total": 0,
                                 "_expected_min": min_windows})

    def finalize(self):
        """Return {subject: {"windows": n, "deteriorated": d, "frr": f}}
        computed only after aggregating ALL sessions of each subject.
        """
        if self._finalized:
            return self._result
        out = {}
        for (subj, sess), row in self._sessions.items():
            if row.get("_expected_min", 0) and row["total"] < row["_expected_min"]:
                raise AggregationError(
                    f"session {subj}/{sess} has {row['total']} windows, "
                    f"expected >= {row['_expected_min']}")
            agg = out.setdefault(subj, {"windows": 0, "deteriorated": 0})
            agg["windows"] += row["total"]
            agg["deteriorated"] += row["detected"]
        for subj, agg in out.items():
            if agg["windows"] == 0:
                agg["frr"] = None
            else:
                agg["frr"] = agg["deteriorated"] / agg["windows"]
        self._result = out
        self._finalized = True
        return out
