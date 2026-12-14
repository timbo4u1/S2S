"""7A.3 RealWorld HAR — evidence assessment runner.

For every (subject, activity-session, position) merged stream,
non-overlapping 128-sample windows (~2.56 s at ~50 Hz) are
certified by the CURRENT PhysicsEngine (read-only, one instance
per stream so continuity never crosses session boundaries). Each
window yields one Evidence Passport.

window_index is a per-subject running counter across activity
sessions so (participant, window_index) uniquely identifies a
temporal window for the frozen selection grouping.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_realworld import (
    dimensions_rw as dimensions, passport_rw as passport,
    realworld, spec_rw as spec, verdicts_rw as verdicts)
from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"


def _has_nan(a) -> bool:
    return bool(np.isnan(np.asarray(a, dtype=np.float64)).any())


def assess_subject(subject: int, passports_path) -> Counter:
    counts = Counter()
    stats = {"windows": 0, "engine_runs": 0, "nan_skipped": 0,
             "partial_tail_skipped": 0}
    base = 0  # running window_index base across sessions
    dev_order = list(spec.DEVICES)

    # pre-load all streams for the subject to size session blocks
    sessions = {}
    for act in spec.ACTIVITIES:
        streams = {}
        ok = True
        for dev in dev_order:
            try:
                streams[dev] = realworld.load_merged_stream(
                    subject, act, dev)
            except (FileNotFoundError, KeyError, ValueError) as e:
                print(f"  s{subject} {act} {dev}: {e}", flush=True)
                ok = False
                break
        if ok:
            sessions[act] = streams

    for act in spec.ACTIVITIES:
        if act not in sessions:
            continue
        streams = sessions[act]
        # session block size = max windows across devices
        nwin = {d: sum(1 for _ in realworld.iter_windows(
            streams[d].n_rows_valid)) for d in dev_order}
        block = max(nwin.values()) if nwin else 0
        aid = realworld.session_activity_id(act)
        for dev in dev_order:
            sd = streams[dev]
            acc, gyr = sd.accel, sd.gyro
            engine = PhysicsEngine()  # per (subject,session,device)
            for i, (s, e) in enumerate(realworld.iter_windows(
                    sd.n_rows_valid)):
                widx = base + i
                p = passport.base_passport(sd, s, e, widx)
                stats["windows"] += 1

                nan_win = (_has_nan(acc[s:e]) or _has_nan(gyr[s:e]))
                engine_result = None
                if not nan_win:
                    ts_ns = ((sd.timestamps_s[s:e]
                              - sd.timestamps_s[s]) * 1e9
                             ).astype(np.int64)
                    imu_raw = {
                        "timestamps_ns": ts_ns.tolist(),
                        "accel": acc[s:e].astype(float).tolist(),
                        "gyro": gyr[s:e].astype(float).tolist()}
                    engine_result = engine.certify(
                        imu_raw,
                        segment=spec.DEVICE_SEGMENT[dev])
                    stats["engine_runs"] += 1
                else:
                    stats["nan_skipped"] += 1

                p["dimensions"]["provenance"] = \
                    dimensions.dim_provenance(sd, dev, s, e)
                p["dimensions"]["temporal_integrity"] = \
                    dimensions.dim_temporal(sd, dev, s, e)
                p["dimensions"]["physical_validity"] = \
                    dimensions.dim_physical(engine_result, nan_win)
                p["dimensions"]["semantic_observability"] = \
                    dimensions.dim_semantic(sd)
                p["dimensions"]["compositional_evidence"] = \
                    dimensions.dim_compositional(sd)
                nan_counts = {"accel": int(np.isnan(
                    acc[s:e]).sum()),
                    "gyro": int(np.isnan(gyr[s:e]).sum())}
                p["dimensions"]["uncertainty_missingness"] = \
                    dimensions.dim_uncertainty(sd, dev, nan_counts,
                                                engine_result)
                dims = p["dimensions"]
                emb = p["embodiment"]["type"]
                p["use_case_verdicts"] = verdicts.evaluate_all(
                    dims, emb)
                codes = []
                for uc, res in p["use_case_verdicts"].items():
                    codes.extend(res["reason_codes"])
                p["reason_codes"] = sorted(set(codes))
                p["limitations"] = [
                    "per-position device clocks; windows aligned by "
                    "session ordinal, not shared timestamps",
                    "gyro units undocumented; used as recorded",
                    "physical laws cover IMU channels only",
                    "no robot embodiment, contact, or object-state "
                    "evidence",
                    "activity-dedicated sessions; not a validation "
                    "of downstream learning benefit",
                ]
                passports_path.write(
                    passport.to_jsonl(p) + "\n")
                for uc, res in p["use_case_verdicts"].items():
                    counts[f"{uc}:{res['verdict']}"] += 1
        base += block
        stats["partial_tail_skipped"] += sum(
            streams[d].n_rows_valid % spec.WINDOW_SAMPLES
            for d in dev_order)
    return counts, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default=None,
                    help="comma list, e.g. 1,2,3 (default all)")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "passports.jsonl"
    tmp = out.with_suffix(".jsonl.tmp")
    t0 = time.time()
    subs = ([int(x) for x in args.subjects.split(",")]
            if args.subjects else realworld.subjects())
    manifest_subjects = []
    total = Counter()
    all_stats = {}
    with open(tmp, "w") as f:
        for s in subs:
            c, st = assess_subject(s, f)
            total.update(c)
            all_stats[f"s{s}"] = st
            # stream inventory for this subject
            inv = []
            for act in spec.ACTIVITIES:
                for dev in spec.DEVICES:
                    try:
                        sd = realworld.load_merged_stream(s, act, dev)
                        inv.append({
                            "session": act, "device": dev,
                            "artifact": sd.artifact,
                            "sha256": sd.sha256,
                            "n_rows_valid": sd.n_rows_valid,
                            "n_rows_dropped":
                                sd.n_rows_dropped_malformed,
                            "n_source_rows": sd.n_source_rows,
                            "container": {
                                "acc_zip":
                                    f"s{s}_acc_{act}.zip",
                                "gyr_zip":
                                    f"s{s}_gyr_{act}.zip"}})
                    except Exception as e:
                        inv.append({"session": act, "device": dev,
                                    "error": str(e)})
            manifest_subjects.append({
                "subject_id": f"s{s}", "streams": inv})
            print(f"s{s} done ({time.time()-t0:.0f}s) "
                  f"windows={st['windows']} "
                  f"engine={st['engine_runs']}", flush=True)
    tmp.rename(out)
    with open(out, "rb") as fi, \
            gzip.open(str(out) + ".gz", "wb") as fo:
        shutil.copyfileobj(fi, fo, 1 << 20)
    out.unlink()
    gz = out.with_suffix(".jsonl.gz")
    manifest = {
        "milestone": "7A.3-realworld",
        "spec_version": spec.SPEC_VERSION,
        "dataset_id": spec.DATASET_ID,
        "window_samples": spec.WINDOW_SAMPLES,
        "nominal_hz": spec.NOMINAL_HZ,
        "devices": list(spec.DEVICES),
        "activities": spec.ACTIVITIES,
        "subjects": manifest_subjects,
        "stats": all_stats,
        "passports_sha256": hashlib.sha256(
            gz.read_bytes()).hexdigest(),
        "verdict_counts": dict(total),
        "note": ("v1 passports pre-hardening; window_index is a "
                 "per-subject running counter across activity "
                 "sessions; merged acc+gyro CSVs are the canonical "
                 "hashed artifacts"),
    }
    (OUT_DIR / "reproducibility_manifest.json").write_text(
        json.dumps(manifest, indent=1))
    print(f"wrote {gz} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
