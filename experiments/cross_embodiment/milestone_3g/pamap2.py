"""PAMAP2 source access for 3G.1.

Parses the official 54-column .dat format strictly: rows that do not have
exactly 54 numeric fields are counted and dropped (never repaired).
Units are used exactly as documented (accel m/s^2, gyro rad/s) — no
conversion and no magnitude-based inference.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from experiments.cross_embodiment.milestone_3g import spec

N_COLS = 54


def resolve_data_dir(data_dir: Optional[str] = None) -> Path:
    return Path(os.path.expanduser(data_dir or spec.DATA_DIR))


def subject_files(data_dir: Optional[str] = None) -> List[Path]:
    d = resolve_data_dir(data_dir)
    return sorted(d.glob("subject*.dat"),
                  key=lambda p: int("".join(c for c in p.stem if c.isdigit())))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class DroppedRow:
    """Accounting for one source record removed during parsing.

    ``source_row_index`` is the 0-based ordinal of the record line in
    the original file (counting every line, including blank and
    malformed ones). It is NEVER a ``parsed_row_index``.
    """
    source_row_index: int
    reason: str          # blank_line | wrong_field_count | non_numeric
    n_fields: int = 0


@dataclass
class SubjectData:
    subject_id: str
    path: str
    sha256: str
    timestamps_s: np.ndarray          # col0, seconds (parsed rows)
    activity_ids: np.ndarray          # col1 int
    hr_bpm: np.ndarray                # col2
    devices: Dict[str, dict] = field(default_factory=dict)
    # devices[dev] = {"acc16g": (N,3), "gyro": (N,3), "acc6g": (N,3),
    #                 "mag": (N,3), "temp": (N,), "nan_counts": {...}}
    n_rows_valid: int = 0
    n_rows_dropped_malformed: int = 0
    timestamp_audit: dict = field(default_factory=dict)
    # --- Phase-2 source-row provenance ---
    # source_row_indices[i] = original 0-based record ordinal in the
    # file for parsed row i. parsed_row_index (position in the arrays
    # above) must never be presented as a source-row reference.
    source_row_indices: Optional[np.ndarray] = None
    n_source_rows: int = 0           # every line read, incl. dropped
    dropped_rows: List[DroppedRow] = field(default_factory=list)
    source_id: str = ""              # stable dataset:subject identity


def load_subject(path: Path) -> SubjectData:
    """Strict parse: only rows with exactly N_COLS numeric fields
    survive. Every source line gets a stable ``source_row_index``
    before filtering; dropped rows are recorded with reasons."""
    rows = []
    source_idx = []
    dropped: List[DroppedRow] = []
    n_source = 0
    with open(path, "r") as f:
        for line in f:
            sri = n_source
            n_source += 1
            parts = line.split()
            if not parts:
                dropped.append(DroppedRow(sri, "blank_line", 0))
                continue
            if len(parts) != N_COLS:
                dropped.append(DroppedRow(sri, "wrong_field_count",
                                           len(parts)))
                continue
            try:
                rows.append([float(x) for x in parts])
                source_idx.append(sri)
            except ValueError:
                dropped.append(DroppedRow(sri, "non_numeric",
                                           len(parts)))
    if not rows:
        raise ValueError(f"{path}: no valid rows")
    data = np.asarray(rows, dtype=np.float64)
    n = data.shape[0]

    sd = SubjectData(
        subject_id=path.stem,
        path=str(path),
        sha256=file_sha256(path),
        timestamps_s=data[:, spec.COL_TIMESTAMP],
        activity_ids=data[:, spec.COL_ACTIVITY].astype(np.int64),
        hr_bpm=data[:, spec.COL_HR],
        n_rows_valid=n,
        n_rows_dropped_malformed=len(dropped),
        source_row_indices=np.asarray(source_idx, dtype=np.int64),
        n_source_rows=n_source,
        dropped_rows=dropped,
        source_id=f"{spec.DATASET_ID}:{path.stem}",
    )

    # timestamp audit (merged 100 Hz timeline shared by all IMU blocks)
    ts = sd.timestamps_s
    dts = np.diff(ts)
    med = float(np.median(dts)) if n > 1 else None
    sd.timestamp_audit = {
        "n": int(n),
        "monotonic_nondecreasing": bool(np.all(dts > 0)),
        "n_duplicate_or_reversal": int(np.sum(dts <= 0)),
        "n_duplicate": int(np.sum(dts == 0)),
        "n_reversal": int(np.sum(dts < 0)),
        "median_dt_s": med,
        "min_dt_s": float(dts.min()) if n > 1 else None,
        "max_dt_s": float(dts.max()) if n > 1 else None,
        "p01_dt_s": float(np.percentile(dts, 1)) if n > 1 else None,
        "p99_dt_s": float(np.percentile(dts, 99)) if n > 1 else None,
        "n_dt_gt_2x_median": int(np.sum(dts > 2 * med))
        if n > 1 and med else 0,
        "n_dt_gt_5x_median": int(np.sum(dts > 5 * med))
        if n > 1 and med else 0,
        "max_gap_location": {
            "parsed_row_index": int(np.argmax(dts) + 1)
            if n > 1 else None,
            "source_row_index": int(
                sd.source_row_indices[int(np.argmax(dts) + 1)])
            if n > 1 else None,
        } if n > 1 else None,
        "timestamp_quantization": _timestamp_quantization(ts),
        "source_row_provenance": {
            "n_source_rows": n_source,
            "n_parsed_rows": n,
            "n_dropped": len(dropped),
            "drop_reasons": {
                r: sum(1 for d in dropped if d.reason == r)
                for r in ("blank_line", "wrong_field_count",
                          "non_numeric")},
        },
        "nominal_hz": 100.0,
        "caveat": ("merged-file timestamps; the three IMUs' real rates "
                   "differ by <0.4% per official spec — per-device true "
                   "sample times are not separately recorded"),
    }

    for dev, cols in spec.DEVICES.items():
        nan_counts = {}
        for kind, idx in cols.items():
            if isinstance(idx, int):
                arr = data[:, idx]
                nan_counts[kind] = int(np.isnan(arr).sum())
                sd.devices.setdefault(dev, {})[kind] = arr
            else:
                arr = data[:, idx]
                nan_counts[kind] = int(np.isnan(arr).sum())
                sd.devices.setdefault(dev, {})[kind] = arr
        sd.devices[dev]["nan_counts"] = nan_counts
    return sd


def _timestamp_quantization(ts: np.ndarray) -> dict:
    """Describe timestamp decimal precision / quantization step."""
    if ts.size == 0:
        return {"note": "empty"}
    # smallest positive representable increment observed in the data
    uniq = np.unique(np.round(ts, 6))
    diffs = np.diff(uniq)
    diffs = diffs[diffs > 0]
    step = float(diffs.min()) if diffs.size else None
    decimals = max((len(repr(float(x)).split(".")[1].rstrip("0"))
                    for x in ts[:200]), default=0)
    return {"min_positive_increment_s": step,
            "max_decimals_observed_sample": decimals}


def iter_windows(n_rows: int, win: int = spec.WINDOW_SAMPLES):
    """Non-overlapping [start, end) PARSED-row ranges fully inside the
    file. These are positions in the filtered arrays — NOT original
    source-row references. Use ``window_source_rows`` to recover the
    source-row span."""
    for s in range(0, n_rows - win + 1, win):
        yield s, s + win


def window_source_rows(sd: SubjectData, s: int, e: int) -> dict:
    """Map a parsed-row window [s, e) to original source-row indices.

    Returns the inclusive source-row span and whether every source row
    in that span is accounted for (i.e. no dropped rows inside)."""
    if sd.source_row_indices is None:
        return {"basis": "unavailable",
                "note": "parsed rows only; no source-row map"}
    first = int(sd.source_row_indices[s])
    last = int(sd.source_row_indices[e - 1])
    expected = last - first + 1
    actual = e - s
    dropped_inside = expected - actual
    return {
        "basis": "source_row_index",
        "source_row_start": first,
        "source_row_end_inclusive": last,
        "source_row_span": expected,
        "parsed_rows_in_window": actual,
        "dropped_rows_inside_span": int(dropped_inside),
        "consecutive_source_rows": bool(dropped_inside == 0),
    }


def window_activity(activity_ids: np.ndarray, s: int, e: int) -> dict:
    """Mode activity ID + purity inside a window."""
    seg = activity_ids[s:e]
    vals, counts = np.unique(seg, return_counts=True)
    i = int(np.argmax(counts))
    aid = int(vals[i])
    return {"activity_id": aid,
            "activity_purity": float(counts[i] / seg.size),
            "n_distinct_activity_ids": int(len(vals))}
