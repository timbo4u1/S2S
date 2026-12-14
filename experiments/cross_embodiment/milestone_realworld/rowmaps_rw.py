"""RealWorld HAR source-row extraction for consumer_realworld.

Mirrors milestone_3g4/rowmaps.py semantics for the merged
acc+gyro CSV artifact (8 columns: id,t_ms,acc_x,acc_y,acc_z,
gyr_x,gyr_y,gyr_z). Row-map math (dropped-index resolution) is
reused from the frozen rowmaps module; only the CSV parse is
dataset-specific.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from experiments.cross_embodiment.milestone_3g.milestone_3g4 import (
    rowmaps)

N_COLS = 7   # numeric payload cols after id: t_ms + acc3 + gyr3
ROW_MAP_SCHEMA = "3g.4.7-realworld/source_row_map_v1"
ROW_MAP_FILENAME = "source_row_maps_rw.json"


class RowMapError(rowmaps.RowMapError):
    pass


def extract_merged_rows(path, rm_entry: Dict, parsed_start: int,
                        n_parsed: int) -> List[Dict]:
    """Return rows for parsed indices [parsed_start, +n_parsed) of the
    merged CSV, resolved to source_row_index values. Raises
    RowMapError on any missing/malformed/out-of-order row."""
    drops = sorted(int(d) for d in
                   rm_entry["dropped_source_row_indices"])
    n_total = int(rm_entry["n_parsed_rows"])
    wanted = rowmaps.segment_source_row_ids(parsed_start, n_parsed,
                                            drops, n_total)
    want_set = set(wanted)
    found: Dict[int, Dict] = {}
    order = []
    with open(path, "r") as f:
        for sri, line in enumerate(f):
            if sri > wanted[-1]:
                break
            if sri not in want_set:
                continue
            parts = line.split(",")
            if not parts or len(parts) != N_COLS + 1:
                # 8 fields total: id + 7 numeric; header (sri 0) is
                # never a wanted data row
                raise RowMapError(
                    "SOURCE_ROW_MALFORMED",
                    f"source_row_index {sri} has {len(parts)} fields")
            try:
                vals = [float(x) for x in parts[1:]]
            except ValueError:
                raise RowMapError(
                    "SOURCE_ROW_MALFORMED",
                    f"source_row_index {sri} is non-numeric")
            parsed_idx = rowmaps.source_row_index_for_parsed_inverse(
                sri, drops)
            found[sri] = {
                "source_row_index": sri,
                "parsed_row_index": parsed_idx,
                "timestamp_s": vals[0] / 1000.0,
                "values": vals,
            }
            order.append(sri)
    missing = [s for s in wanted if s not in found]
    if missing:
        raise RowMapError(
            "SOURCE_ROW_MISSING",
            f"{len(missing)} referenced source rows absent")
    if order != wanted:
        raise RowMapError(
            "SOURCE_ROW_ORDER_INVALID",
            "recovered source rows are not in requested order")
    return [found[s] for s in wanted]
