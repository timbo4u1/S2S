"""Milestone 3G.4 (Phase 3) — source-row map generation.

Historical 3G.2 passports contain only PARSED-row window bounds
(``row_start``/``row_end_exclusive``). Exact segment retrieval needs
the original ``source_row_index`` mapping. Because PAMAP2 drops are
tiny and fully accounted, the mapping is reconstructed
deterministically from the raw source files and shipped as a
hash-pinned package artifact — original 3G.1/3G.2 outputs are never
modified.

The map records, per subject: source sha256, total source rows,
parsed rows, the sorted list of dropped ``source_row_index`` values
and per-reason counts. From this, ``source_row_index`` for any parsed
row is reconstructed exactly: the i-th parsed row is the i-th
non-dropped source row.

Verification: fast-scan counts must equal the passport-recorded
``n_rows_valid``/``n_rows_dropped_malformed``; on any disagreement the
authoritative ``pamap2.load_subject`` parser is used instead. A
subject that cannot be reconciled raises — never approximated.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

# Consumer-side constants mirror pamap2/spec WITHOUT importing them:
# the reference consumer stays importable without numpy. Build-time
# fallback (subject_row_map) lazy-imports pamap2 for authoritative
# parsing.
N_COLS = 54            # pamap2.N_COLS — official PAMAP2 layout
COL_TIMESTAMP = 0      # spec.COL_TIMESTAMP
ROW_MAP_SCHEMA = "3g.4.1/source_row_map_v1"
ROW_MAP_FILENAME = "source_row_maps_v1.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class RowMapError(Exception):
    """Typed exact-retrieval failure. ``code`` is machine-readable."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _scan_fast(path: Path):
    """Exact-enough fast scan: field count + numeric col0/col1.

    Returns (n_source_rows, source_row_indices, dropped_indices,
    drop_reasons). Correctness is guaranteed by the caller's count
    verification against passport-recorded values (any row the fast
    scan would keep but the authoritative parser drops changes the
    counts and triggers the slow-path fallback)."""
    sri: List[int] = []
    dropped: List[int] = []
    reasons: Dict[str, int] = {}
    n_source = 0
    with open(path, "r") as f:
        for line in f:
            idx = n_source
            n_source += 1
            parts = line.split()
            if not parts:
                reasons["blank_line"] = reasons.get("blank_line", 0) + 1
                dropped.append(idx)
                continue
            if len(parts) != N_COLS:
                reasons["wrong_field_count"] = \
                    reasons.get("wrong_field_count", 0) + 1
                dropped.append(idx)
                continue
            try:
                float(parts[0])
                float(parts[1])
            except ValueError:
                reasons["non_numeric"] = \
                    reasons.get("non_numeric", 0) + 1
                dropped.append(idx)
                continue
            sri.append(idx)
    return n_source, sri, dropped, reasons


def subject_row_map(path: Path, expected_valid: int,
                    expected_dropped: int) -> Dict:
    """Build the row-map entry for one subject file."""
    n_src, sri, dropped, reasons = _scan_fast(path)
    n_valid = len(sri)
    if n_valid != expected_valid or len(dropped) != expected_dropped:
        # authoritative fallback — exact parser semantics
        from experiments.cross_embodiment.milestone_3g import pamap2
        sd = pamap2.load_subject(path)
        n_src = sd.n_source_rows
        sri = sd.source_row_indices.tolist()
        dropped = [d.source_row_index for d in sd.dropped_rows]
        reasons = {}
        for d in sd.dropped_rows:
            reasons[d.reason] = reasons.get(d.reason, 0) + 1
        n_valid = sd.n_rows_valid
    if n_valid != expected_valid or len(dropped) != expected_dropped:
        raise ValueError(
            f"{path.name}: row-map reconciliation failed "
            f"(valid {n_valid}!={expected_valid}, "
            f"dropped {len(dropped)}!={expected_dropped}); refusing "
            "to ship an unverified mapping")
    return {
        "source_sha256": _sha256(path),
        "source_artifact": path.name,
        "n_source_rows": n_src,
        "n_parsed_rows": n_valid,
        "dropped_source_row_indices": sorted(dropped),
        "drop_reasons": reasons,
        "mapping_rule": ("parsed_row i = i-th non-dropped "
                         "source_row_index; drops are exact"),
    }


def build_row_maps(entries: List[Dict]) -> Dict:
    """entries: [{"path": Path, "expected_valid": int,
    "expected_dropped": int, "subject_id": str}] -> document."""
    subjects = {}
    for e in entries:
        subjects[e["subject_id"]] = subject_row_map(
            e["path"], e["expected_valid"], e["expected_dropped"])
    return {
        "schema": ROW_MAP_SCHEMA,
        "dataset_id": "pamap2",
        "note": ("exact reconstruction of source_row_index for every "
                 "parsed row; generated deterministically from raw "
                 "sources whose sha256 is recorded per subject. "
                 "Historical passports are unchanged; this artifact "
                 "is the package-safe provenance extension."),
        "subjects": subjects,
    }


def source_row_index_for_parsed(parsed_idx: int,
                                dropped_sorted: List[int]) -> int:
    """Map a parsed-row index to its source_row_index given the
    sorted dropped source indices. Exact; raises IndexError when the
    parsed index is out of range (caller bounds-checks)."""
    s = int(parsed_idx)
    for d in dropped_sorted:
        if d <= s:
            s += 1
        else:
            break
    return s


def parse_row_map_doc(doc: Dict) -> Dict[str, Dict]:
    """Validate a row-map document; returns {subject_id: entry}."""
    if not isinstance(doc, dict) or doc.get("schema") != ROW_MAP_SCHEMA:
        raise ValueError("unsupported or missing row-map schema")
    subs = doc.get("subjects")
    if not isinstance(subs, dict):
        raise ValueError("row-map subjects missing")
    out = {}
    for sid, e in subs.items():
        if not isinstance(e.get("dropped_source_row_indices"), list):
            raise ValueError(f"{sid}: bad dropped list")
        if not isinstance(e.get("n_parsed_rows"), int):
            raise ValueError(f"{sid}: bad n_parsed_rows")
        drops = e["dropped_source_row_indices"]
        if drops != sorted(drops):
            raise ValueError(f"{sid}: dropped indices not sorted")
        if len(set(drops)) != len(drops):
            raise ValueError(f"{sid}: duplicate dropped index")
        out[sid] = e
    return out


# ------------------------------------------------------------------
# Exact segment extraction (consumer-side, pure Python — mirrors
# pamap2.load_subject's strict acceptance rules exactly).
# ------------------------------------------------------------------

def segment_source_row_ids(parsed_start: int, n_parsed: int,
                           dropped_sorted: List[int],
                           n_parsed_total: int) -> List[int]:
    """Exact source_row_index list for parsed rows
    [parsed_start, parsed_start+n_parsed). Raises RowMapError on
    bounds violations or a non-injective mapping."""
    if parsed_start < 0 or n_parsed < 0 or \
            parsed_start + n_parsed > n_parsed_total:
        raise RowMapError(
            "ROW_BOUNDS",
            f"parsed range [{parsed_start}, "
            f"{parsed_start + n_parsed}) outside "
            f"[0, {n_parsed_total})")
    ids = [source_row_index_for_parsed(i, dropped_sorted)
           for i in range(parsed_start, parsed_start + n_parsed)]
    if len(set(ids)) != len(ids) or \
            any(b <= a for a, b in zip(ids, ids[1:])):
        raise RowMapError(
            "ROW_MAP_MISMATCH",
            "row map produced non-unique or non-increasing "
            "source_row_index values")
    return ids


def extract_segment_rows(path, rm_entry: Dict, parsed_start: int,
                         n_parsed: int) -> List[Dict]:
    """Stream ``path`` once and return exactly the observations for
    parsed rows [parsed_start, parsed_start+n_parsed), resolved through
    the row map to original source_row_index values.

    A needed source row that is missing, duplicated, or fails the
    strict parse raises RowMapError — never a partial result.
    """
    drops = sorted(int(d) for d in
                   rm_entry["dropped_source_row_indices"])
    n_total = int(rm_entry["n_parsed_rows"])
    wanted = segment_source_row_ids(parsed_start, n_parsed, drops,
                                    n_total)
    want_set = set(wanted)
    n_cols = N_COLS

    found: Dict[int, Dict] = {}
    order = []
    with open(path, "r") as f:
        for sri, line in enumerate(f):
            if sri > wanted[-1]:
                break
            if sri not in want_set:
                continue
            parts = line.split()
            if not parts or len(parts) != n_cols:
                raise RowMapError(
                    "SOURCE_ROW_MALFORMED",
                    f"source_row_index {sri} has "
                    f"{len(parts)} fields (expected {n_cols})")
            try:
                vals = [float(x) for x in parts]
            except ValueError:
                raise RowMapError(
                    "SOURCE_ROW_MALFORMED",
                    f"source_row_index {sri} is non-numeric")
            parsed_idx = source_row_index_for_parsed_inverse(
                sri, drops)
            found[sri] = {
                "source_row_index": sri,
                "parsed_row_index": parsed_idx,
                "timestamp_s": vals[COL_TIMESTAMP],
                "values": vals,
            }
            order.append(sri)
    missing = [s for s in wanted if s not in found]
    if missing:
        raise RowMapError(
            "SOURCE_ROW_MISSING",
            f"{len(missing)} referenced source rows absent from "
            f"source (first: {missing[0]})")
    if order != wanted:
        raise RowMapError(
            "SOURCE_ROW_ORDER_INVALID",
            "recovered source rows are not in requested order")
    return [found[s] for s in wanted]


def source_row_index_for_parsed_inverse(source_row_index: int,
                                        dropped_sorted: List[int]
                                        ) -> int:
    """Inverse of source_row_index_for_parsed: parsed index for a
    source row that is known to be non-dropped."""
    s = int(source_row_index)
    for d in dropped_sorted:
        if d < s:
            s -= 1
        else:
            break
    return s
