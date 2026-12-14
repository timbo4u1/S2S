#!/usr/bin/env python3
"""6B.3 — C5b end-to-end adapter unit-path evaluation on WISDM holdout.

Writes a fixed subset of real WISDM phone data to CSV with
unit-bearing headers and certifies through
adapters/column_detect_v1_4_1.certify_file(engine_version="v1.4.1").
Also exercises adversarial metadata cases on derived copies.
Protocol: HOLDOUT_PROTOCOL_6B3.md section 4C.
"""
import sys, os, json, csv, tempfile
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "s2s_standard_v1_3" / "adapters"))

from experiments.detector_validity_6b3.wisdm_holdout_eval import (
    load_subject, windows_from_blocks, DATA, WIN)
import column_detect_v1_4_1 as ad

OUT = Path(__file__).resolve().parent
SUBJECTS = [1600, 1601, 1602]   # fixed subset, locked in protocol
ACT = "A"                        # walking — first activity block


def write_csv(path, a, g, t, accel_hdr="accel_mps2",
              gyro_hdr="gyro_rad_s", neutral=False,
              ts_hdr="timestamp_ns"):
    """Write accel+gyro CSV. Header tokens exercise _unit_from_header:
    'mps2' -> m/s2, 'rad_s' -> rad/s; neutral=True writes unit-free
    headers so only explicit caller units apply."""
    if neutral:
        hdr = [ts_hdr, "ax", "ay", "az", "gx", "gy", "gz"]
    else:
        hdr = [ts_hdr,
               f"{accel_hdr}_x", f"{accel_hdr}_y", f"{accel_hdr}_z",
               f"{gyro_hdr}_x", f"{gyro_hdr}_y", f"{gyro_hdr}_z"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for i in range(len(t)):
            w.writerow([int(t[i]), a[i, 0], a[i, 1], a[i, 2],
                        g[i, 0], g[i, 1], g[i, 2]])


def main():
    tmp = Path(tempfile.mkdtemp(prefix="wisdm_c5b_"))
    results = {"files": [], "adversarial": {}}

    # --- real-file end-to-end: header-declared units ---
    for subj in SUBJECTS:
        blocks = load_subject(subj)
        blks = blocks.get(ACT) or next(iter(blocks.values()))
        a, g, t = blks[0]
        ws = windows_from_blocks([(a, g, t)])
        # need >= 3 windows for certify_file max_windows
        n_rows = WIN * 3
        aa, gg, tt = a[:n_rows], g[:n_rows], t[:n_rows]
        csv_path = tmp / f"wisdm_{subj}_walk.csv"
        write_csv(csv_path, aa, gg, tt)
        r = ad.certify_file(str(csv_path), segment="hand",
                            accel_columns=[1, 2, 3],
                            gyro_columns=[4, 5, 6],
                            engine_version="v1.4.1",
                            max_windows=3)
        results["files"].append({
            "subject": subj, "file": csv_path.name,
            "tier": r.get("tier"), "pass_rate": r.get("pass_rate"),
            "mean_score": r.get("mean_score"),
            "total_windows": r.get("total_windows"),
            "unit_metadata": r.get("unit_metadata"),
            "detected_hz": r.get("detected_hz"),
            "timestamp_source": r.get("timestamp_source"),
            "timestamp_unit": r.get("timestamp_unit"),
            "gyro_availability": r.get("gyro_window_availability"),
            "error": r.get("error"),
            "engine_version": r.get("engine_version"),
        })

    # --- same data, explicit caller units (authoritative path) ---
    subj = SUBJECTS[0]
    blocks = load_subject(subj)
    blks = blocks.get(ACT) or next(iter(blocks.values()))
    a, g, t = blks[0]
    n_rows = WIN * 2
    aa, gg, tt = a[:n_rows], g[:n_rows], t[:n_rows]

    def run_case(name, neutral=False, **kw):
        p = tmp / f"case_{name}.csv"
        write_csv(p, aa, gg, tt, neutral=neutral)
        r = ad.certify_file(str(p), segment="hand",
                            accel_columns=kw.pop("accel_columns", [1, 2, 3]),
                            gyro_columns=kw.pop("gyro_columns", [4, 5, 6]),
                            max_windows=2, **kw)
        results["adversarial"][name] = {
            "tier": r.get("tier"), "error": r.get("error"),
            "unit_metadata": r.get("unit_metadata"),
        }

    run_case("explicit_si", accel_unit="m/s2", gyro_unit="rad/s",
             engine_version="v1.4.1")
    # g/deg-s explicit units need neutral headers (headers declare
    # mps2/rad_s and would trigger the conflict detector instead)
    run_case("explicit_g_units", neutral=True,
             accel_unit="g", gyro_unit="deg/s",
             engine_version="v1.4.1")
    run_case("unknown_unit", neutral=True,
             accel_unit="furlongs", gyro_unit="rad/s",
             engine_version="v1.4.1")
    run_case("missing_units_no_header_units", neutral=True,
             engine_version="v1.4.1")
    run_case("conflicting_decl", accel_unit="g", gyro_unit="rad/s",
             engine_version="v1.4.1")   # headers mps2/rad_s: accel conflicts
    run_case("engine_v13", accel_unit="m/s2", gyro_unit="rad/s",
             engine_version="v1.3")
    run_case("engine_v14", accel_unit="m/s2", gyro_unit="rad/s",
             engine_version="v1.4")
    run_case("bad_engine", accel_unit="m/s2", gyro_unit="rad/s",
             engine_version="v9.9")

    # malformed header file: non-numeric garbage in sensor columns
    p = tmp / "malformed.csv"
    with open(p, "w") as f:
        f.write("ts,ax,ay,az,gx,gy,gz\n")
        for i in range(600):
            f.write(f"{i*50000000},abc,def,ghi,jkl,mno,pqr\n")
    r = ad.certify_file(str(p), segment="hand",
                        accel_columns=[1, 2, 3], gyro_columns=[4, 5, 6],
                        accel_unit="m/s2", gyro_unit="rad/s",
                        engine_version="v1.4.1", max_windows=2)
    results["adversarial"]["malformed_values"] = {
        "tier": r.get("tier"), "error": r.get("error")}

    json.dump(results, open(OUT / "adapter_unit_eval_6b3.json", "w"),
              indent=1)
    print(json.dumps(results, indent=1)[:4000])


if __name__ == "__main__":
    main()
