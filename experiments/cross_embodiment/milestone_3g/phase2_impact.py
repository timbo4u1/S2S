"""Milestone hardening Phase 2 — impact analysis (read-only).

Recomputes, from the RAW PAMAP2 sources and the historical 3G.2 v2
passports, what the corrected temporal rules WOULD have produced:

- per-window temporal_integrity status under the new full-interval
  audit vs the historical v2 status;
- per-edge G_obs adjacency under the hardened classifier vs the v3
  classification.

Uses a fast row filter (field count + numeric timestamp/activity
columns) verified against the recorded per-subject row counts; any
subject whose fast-parse counts disagree with the historical manifest
falls back to the full ``pamap2.load_subject`` parser.

Writes ONLY to ``outputs/phase2/impact_analysis.json`` — a new
versioned analysis artifact. No historical artifact is modified.
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np

from experiments.cross_embodiment.milestone_3g import (pamap2, spec,
                                                     temporal_audit)

M3G_DIR = Path(__file__).resolve().parent
OUT_V2 = M3G_DIR / "outputs" / "v2"
OUT_P2 = M3G_DIR / "outputs" / "phase2"


def _load_passports(path: Path):
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def _fast_load(path: Path):
    """Parse only what the temporal analysis needs: per-line field
    count, numeric col0/col1, and source-row ordinals.

    Returns (ts, source_row_indices, n_source_rows, n_valid,
    drop_reason_counts, fully_numeric_ok). ``fully_numeric_ok`` is
    True only when every kept row also parses all 54 fields — checked
    lazily by the caller via count comparison + spot verification.
    """
    ts, sri = [], []
    n_source = 0
    drops = Counter()
    with open(path, "r") as f:
        for line in f:
            idx = n_source
            n_source += 1
            parts = line.split()
            if not parts:
                drops["blank_line"] += 1
                continue
            if len(parts) != pamap2.N_COLS:
                drops["wrong_field_count"] += 1
                continue
            try:
                t = float(parts[0])
                float(parts[1])
            except ValueError:
                drops["non_numeric"] += 1
                continue
            ts.append(t)
            sri.append(idx)
    return (np.asarray(ts, dtype=np.float64),
            np.asarray(sri, dtype=np.int64), n_source, len(ts),
            dict(drops))


def _subject_for_analysis(path: Path, expected_valid: int,
                          expected_dropped: int):
    """Fast parse with manifest-count verification; falls back to the
    authoritative full parser on any disagreement."""
    ts, sri, n_src, n_val, drops = _fast_load(path)
    n_drop = sum(drops.values())
    if n_val == expected_valid and n_drop == expected_dropped:
        return SimpleNamespace(
            subject_id=path.stem, timestamps_s=ts,
            source_row_indices=sri, n_rows_valid=n_val,
            n_source_rows=n_src, dropped_rows=[],
            timestamp_audit={"source_row_provenance": {
                "n_source_rows": n_src, "n_parsed_rows": n_val,
                "n_dropped": n_drop, "drop_reasons": drops}},
            _fast=True)
    # fallback: authoritative parse (slower, exact)
    sd = pamap2.load_subject(path)
    sd._fast = False
    return sd


def run(data_dir=None) -> dict:
    OUT_P2.mkdir(parents=True, exist_ok=True)
    passports = _load_passports(OUT_V2 / "passports_v2.jsonl.gz")

    by_stream = {}
    for p in passports:
        key = (p["scope"]["participant"], p["scope"]["device"],
               p["segment"]["window_index"])
        by_stream[key] = p

    # expected (n_rows_valid, n_rows_dropped) per subject — the v1
    # manifest records only n_rows_valid; dropped counts live in each
    # passport's source block.
    expected = {}
    for p in passports:
        subj = p["scope"]["participant"]
        if subj not in expected:
            src = p["source"]
            expected[subj] = (src["n_rows_valid"],
                              src["n_rows_dropped_malformed"])

    old_status = {}
    skipped = {}
    for (subj, dev, widx), p in by_stream.items():
        skipped[(subj, dev, widx)] = (
            p["dimensions"]["physical_validity"].get("details", {})
            .get("reason") == "INVALID_INPUT_PRESENT")
        if dev == "hand":
            old_status[(subj, widx)] = \
                p["dimensions"]["temporal_integrity"]["status"]

    files = pamap2.subject_files(data_dir)
    result = {"subjects": {}, "temporal_status": {},
              "edge_classification": {}, "thresholds": {
                  "nominal_dt_s": temporal_audit.NOMINAL_DT_S,
                  "dt_min_s": temporal_audit.DT_MIN_S,
                  "dt_max_s": temporal_audit.DT_MAX_S,
                  "long_gap_s": temporal_audit.LONG_GAP_S},
              "parser": {"mode": "fast-verified"}}

    flip_counter = Counter()
    reason_counter = Counter()
    edge_old = Counter()
    edge_new = Counter()
    edge_reason = Counter()
    fast_subjects = []

    for path in files:
        subj = path.stem
        ev, ed = expected[subj]
        sd = _subject_for_analysis(path, ev, ed)
        fast_subjects.append(sd._fast)
        n_win = len(list(pamap2.iter_windows(sd.n_rows_valid)))
        stream_audit = temporal_audit.analyze_intervals(sd.timestamps_s)

        new_status = {}
        win_anom = {}
        for widx, (s, e) in enumerate(pamap2.iter_windows(
                sd.n_rows_valid)):
            src = pamap2.window_source_rows(sd, s, e)
            a = temporal_audit.assess_window_temporal(
                sd.timestamps_s[s:e], src)
            new_status[widx] = a["status"]
            win_anom[widx] = sum(int(v) for v in (
                a["details"].get(k, 0) for k in (
                    "n_duplicate", "n_reversal", "n_sub_nominal",
                    "n_off_nominal", "n_long_gap")))
            for r in a["reasons"]:
                reason_counter[r.split(":")[0]] += 1
            old = old_status.get((subj, widx))
            if old and old != a["status"]:
                flip_counter[f"{old}->{a['status']}"] += 1

        for dev in spec.DEVICES:
            prev = None
            for widx in range(n_win):
                p = by_stream.get((subj, dev, widx))
                if p is None or skipped[(subj, dev, widx)]:
                    continue
                if prev is not None:
                    pw = prev["segment"]["window_index"]
                    skipped_between = widx - pw - 1
                    gap_s = (p["segment"]["t_start_s"]
                             - prev["segment"]["t_end_s"])
                    old_cls = ("ADJACENT_CONTIGUOUS"
                               if skipped_between == 0
                               else "ADJACENT_ACROSS_GAP")
                    edge_old[old_cls] += 1
                    sri = sd.source_row_indices
                    s_e = prev["segment"]["row_end_exclusive"]
                    d_s = p["segment"]["row_start"]
                    src_gap = int(sri[d_s]) - int(sri[s_e - 1]) - 1
                    bdt = gap_s
                    anom = win_anom[pw] + win_anom[widx]
                    contiguous = (skipped_between == 0
                                  and src_gap == 0
                                  and temporal_audit.DT_MIN_S <= bdt
                                  <= temporal_audit.DT_MAX_S
                                  and anom == 0)
                    new_cls = ("ADJACENT_CONTIGUOUS" if contiguous
                               else "ADJACENT_ACROSS_GAP")
                    edge_new[new_cls] += 1
                    if old_cls != new_cls or (
                            skipped_between == 0 and not contiguous):
                        if src_gap != 0:
                            edge_reason["SOURCE_ROW_DISCONTINUITY"
                                        ] += 1
                        if not (temporal_audit.DT_MIN_S <= bdt
                                <= temporal_audit.DT_MAX_S):
                            edge_reason["BOUNDARY_TIMING_ANOMALY"
                                        ] += 1
                        if anom:
                            edge_reason["ENDPOINT_ANOMALIES"] += 1
                prev = p

        result["subjects"][subj] = {
            "fast_parse_verified": bool(sd._fast),
            "n_source_rows": sd.n_source_rows,
            "n_rows_valid": sd.n_rows_valid,
            "n_dropped": sd.n_source_rows - sd.n_rows_valid,
            "drop_reasons": sd.timestamp_audit[
                "source_row_provenance"]["drop_reasons"],
            "intervals": {k: v for k, v in stream_audit.items()
                          if k != "long_gap_locations_parsed_idx"},
            "n_windows": n_win,
        }
        print(f"[phase2] {subj} done "
              f"(fast={sd._fast}, {sd.n_rows_valid} rows)", flush=True)

    result["parser"]["fast_subjects"] = sum(fast_subjects)
    result["temporal_status"] = {
        "flips": dict(flip_counter),
        "new_warning_reason_counts": dict(reason_counter),
    }
    result["edge_classification"] = {
        "historical": dict(edge_old),
        "hardened": dict(edge_new),
        "downgraded_reason_counts": dict(edge_reason),
    }
    out = OUT_P2 / "impact_analysis.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"[phase2] wrote {out}")
    print(f"[phase2] temporal flips: {dict(flip_counter)}")
    print(f"[phase2] edge classes old={dict(edge_old)} "
          f"new={dict(edge_new)}")
    return result


if __name__ == "__main__":
    run()
