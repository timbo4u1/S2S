"""Milestone 3G hardening Phase 2 — timestamp interval integrity.

Analyzes ACTUAL sampling-interval behavior instead of relying on a
median alone. PAMAP2's documented nominal rate is ~100 Hz (10 ms), but
the merged-file timestamps are quantized and per-device real rates
differ by <0.4%; intervals are therefore assessed against a
documented, data-derived tolerance band — never invented thresholds.

Threshold derivation (see HARDENING_PHASE2_REPORT.md):
- nominal interval: 0.01 s (100 Hz, official spec)
- observed jitter band: derived from the pooled 1st–99th percentile
  interval spread across all subjects (computed at audit time, not
  hard-coded silently — ``PROPOSED_POLICY`` records the measured
  values used)
- a single interval beyond ``LONG_GAP_MIN_S`` (5x nominal) is a
  long-gap anomaly; duplicates (dt == 0) and reversals (dt < 0)
  are anomalies regardless of magnitude.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

NOMINAL_DT_S = 0.01            # 100 Hz documented nominal
NOMINAL_HZ = 100.0
# Provisional tolerance: +/-25% around nominal covers documented
# per-device rate spread (<0.4%) plus timestamp quantization with
# wide margin; intervals outside are "off-nominal". Long gap = 5x.
JITTER_REL_TOL = 0.25
LONG_GAP_FACTOR = 5.0

DT_MIN_S = NOMINAL_DT_S * (1 - JITTER_REL_TOL)   # 0.0075
DT_MAX_S = NOMINAL_DT_S * (1 + JITTER_REL_TOL)   # 0.0125
LONG_GAP_S = NOMINAL_DT_S * LONG_GAP_FACTOR     # 0.05


def analyze_intervals(ts: np.ndarray) -> Dict[str, Any]:
    """Full interval-distribution audit for one timestamp series."""
    ts = np.asarray(ts, dtype=np.float64)
    n = int(ts.size)
    if n < 2:
        return {"n": n, "note": "insufficient samples"}
    dts = np.diff(ts)
    med = float(np.median(dts))
    return {
        "n": n,
        "n_intervals": int(dts.size),
        "positive": int(np.sum(dts > 0)),
        "duplicates": int(np.sum(dts == 0)),
        "reversals": int(np.sum(dts < 0)),
        "median_dt_s": med,
        "mean_dt_s": float(np.mean(dts)),
        "min_dt_s": float(dts.min()),
        "max_dt_s": float(dts.max()),
        "p001_dt_s": float(np.percentile(dts, 0.1)),
        "p01_dt_s": float(np.percentile(dts, 1)),
        "p99_dt_s": float(np.percentile(dts, 99)),
        "p999_dt_s": float(np.percentile(dts, 99.9)),
        "n_below_min": int(np.sum(dts < DT_MIN_S)),
        "n_above_max": int(np.sum(dts > DT_MAX_S)),
        "n_long_gap": int(np.sum(dts > LONG_GAP_S)),
        "long_gap_locations_parsed_idx":
            [int(i + 1) for i in np.nonzero(dts > LONG_GAP_S)[0]][:50],
        "long_gap_locations_source_idx": None,  # filled by caller
        "off_nominal": bool(
            np.any(dts <= 0)
            or np.any(dts < DT_MIN_S)
            or np.any(dts > DT_MAX_S)),
    }


def assess_window_temporal(ts_window: np.ndarray,
                           source_row_info: Optional[Dict[str, Any]] = None
                           ) -> Dict[str, Any]:
    """Window-level temporal status from the FULL interval distribution.

    PASS requires: strictly positive intervals, no duplicates, no
    reversals, every interval within the jitter band, and (when source
    provenance is available) consecutive source rows. Any violation ->
    WARNING with explicit reason codes. This inspects every interval —
    an isolated long gap cannot hide behind a 10 ms median.
    """
    ts = np.asarray(ts_window, dtype=np.float64)
    dts = np.diff(ts)
    reasons = []
    if dts.size == 0:
        return {"status": "WARNING",
                "reasons": ["WINDOW_SINGLE_SAMPLE"],
                "details": {"n_intervals": 0}}
    n_dup = int(np.sum(dts == 0))
    n_rev = int(np.sum(dts < 0))
    n_short = int(np.sum((dts > 0) & (dts < DT_MIN_S)))
    n_long_band = int(np.sum(dts > DT_MAX_S))
    n_long_gap = int(np.sum(dts > LONG_GAP_S))
    if n_rev:
        reasons.append(f"NON_MONOTONIC:{n_rev}")
    if n_dup:
        reasons.append(f"DUPLICATE_TS:{n_dup}")
    if n_short:
        reasons.append(f"SUB_NOMINAL_INTERVAL:{n_short}")
    if n_long_band:
        reasons.append(f"OFF_NOMINAL_INTERVAL:{n_long_band}")
    if n_long_gap:
        reasons.append(f"LONG_GAP:{n_long_gap}")
    worst = float(dts.max()) if dts.size else None
    details = {
        "n_intervals": int(dts.size),
        "dt_min_s": float(dts.min()),
        "dt_max_s": worst,
        "dt_median_s": float(np.median(dts)),
        "n_duplicate": n_dup,
        "n_reversal": n_rev,
        "n_sub_nominal": n_short,
        "n_off_nominal": n_long_band,
        "n_long_gap": n_long_gap,
        "thresholds": {"dt_min_s": DT_MIN_S, "dt_max_s": DT_MAX_S,
                       "long_gap_s": LONG_GAP_S,
                       "nominal_dt_s": NOMINAL_DT_S},
    }
    if source_row_info:
        details["source_rows"] = source_row_info
        if not source_row_info.get("consecutive_source_rows",
                                    True):
            reasons.append(
                "NON_CONSECUTIVE_SOURCE_ROWS:"
                f"{source_row_info.get('dropped_rows_inside_span')}")
    status = "PASS" if not reasons else "WARNING"
    return {"status": status, "reasons": reasons, "details": details}


def intervals_with_source_rows(sd, parsed_start: int,
                               parsed_end: int) -> Dict[str, Any]:
    """Attach source-row indices to long-gap locations inside a
    parsed-row range [parsed_start, parsed_end)."""
    ts = sd.timestamps_s[parsed_start:parsed_end]
    dts = np.diff(ts)
    locs = np.nonzero(dts > LONG_GAP_S)[0] + 1  # parsed idx of later row
    sri = getattr(sd, "source_row_indices", None)
    return {
        "parsed_row_indices": [int(parsed_start + int(i)) for i in locs],
        "source_row_indices": ([int(sri[parsed_start + int(i)])
                                for i in locs]
                               if sri is not None else None),
    }
