"""Milestone 3G.1 — PAMAP2 current-engine evidence assessment runner.

For every usable participant and each of the three IMU devices (hand,
chest, ankle — kept strictly distinct), non-overlapping 256-sample
windows are certified by the CURRENT PhysicsEngine (read-only). Each
window yields one Evidence Passport (six dimensions + use-case verdicts
+ reason codes). Outputs are machine-readable and reproducible.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g import (dimensions, pamap2,
                                                     passport, spec,
                                                     verdicts, views)
from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine

OUT_DIR = Path(__file__).resolve().parent / "outputs"


def _has_nan(arr) -> bool:
    return bool(np.isnan(np.asarray(arr, dtype=np.float64)).any())


def assess_subject(sd: pamap2.SubjectData,
                   passports_path: Path) -> Counter:
    """Certify all windows for one subject across all devices."""
    counts = Counter()
    n_rows = sd.n_rows_valid
    stats = {"windows": 0, "engine_runs": 0, "nan_skipped": 0,
             "partial_tail_skipped": 0}

    for dev in spec.DEVICES:
        dv = sd.devices[dev]
        acc = dv[spec.ENGINE_ACCEL_COLS]
        gyr = dv[spec.ENGINE_GYRO_COLS]
        engine = PhysicsEngine()  # one per (subject, device): continuity
        for widx, (s, e) in enumerate(pamap2.iter_windows(n_rows)):
            sid = (f"{spec.DATASET_ID}:{sd.subject_id}:{dev}:"
                   f"w{widx:05d}")
            p = passport.base_passport(sid, sd, dev, s, e, widx)
            stats["windows"] += 1

            act = pamap2.window_activity(sd.activity_ids, s, e)
            nan_win = (_has_nan(acc[s:e]) or _has_nan(gyr[s:e]))

            engine_result = None
            if not nan_win:
                ts_ns = ((sd.timestamps_s[s:e] - sd.timestamps_s[0])
                         * 1e9).astype(np.int64)
                imu_raw = {"timestamps_ns": ts_ns.tolist(),
                           "accel": acc[s:e].astype(float).tolist(),
                           "gyro": gyr[s:e].astype(float).tolist()}
                engine_result = engine.certify(
                    imu_raw, segment=spec.DEVICE_SEGMENT[dev])
                stats["engine_runs"] += 1
            else:
                stats["nan_skipped"] += 1

            p["dimensions"]["provenance"] = dimensions.dim_provenance(
                sd, dev, s, e)
            p["dimensions"]["temporal_integrity"] = \
                dimensions.dim_temporal(sd, dev, s, e)
            p["dimensions"]["physical_validity"] = \
                dimensions.dim_physical(engine_result, nan_win)
            p["dimensions"]["semantic_observability"] = \
                dimensions.dim_semantic(act)
            p["dimensions"]["compositional_evidence"] = \
                dimensions.dim_compositional(sd)
            p["dimensions"]["uncertainty_missingness"] = \
                dimensions.dim_uncertainty(
                    sd, dev, dv["nan_counts"], engine_result)

            dims = p["dimensions"]
            emb = p["embodiment"]["type"]
            p["use_case_verdicts"] = verdicts.evaluate_all(dims, emb)
            codes = []
            for uc, res in p["use_case_verdicts"].items():
                codes.extend(res["reason_codes"])
            p["reason_codes"] = sorted(set(codes))
            p["limitations"] = [
                "merged 100 Hz timeline; per-IMU real rates differ <0.4%",
                "physical laws cover IMU channels only; EMG/PPG/thermal "
                "laws NOT_ASSESSED",
                "no robot embodiment, contact, or object-state evidence",
                "single-session protocol recording; not a validation of "
                "downstream learning benefit",
            ]
            passports_path.open("a").write(passport.to_jsonl(p) + "\n")
            counts[dev] += 1
    counts["windows_total"] = stats["windows"]
    counts["engine_runs"] = stats["engine_runs"]
    counts["nan_skipped"] = stats["nan_skipped"]
    counts["tail_rows_unwindowed"] = int(
        n_rows % spec.WINDOW_SAMPLES)
    return counts


def run(data_dir: str = None) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pp = OUT_DIR / "passports.jsonl"
    pp.unlink(missing_ok=True)

    files = pamap2.subject_files(data_dir)
    manifest_subjects = []
    totals = Counter()
    for path in files:
        sd = pamap2.load_subject(path)
        manifest_subjects.append({
            "subject_id": sd.subject_id,
            "source_id": sd.source_id,
            "artifact": path.name,
            "sha256": sd.sha256,
            "n_source_rows": sd.n_source_rows,
            "n_rows_valid": sd.n_rows_valid,
            "n_rows_dropped_malformed": sd.n_rows_dropped_malformed,
            "drop_reasons": {
                r: sum(1 for d in sd.dropped_rows if d.reason == r)
                for r in ("blank_line", "wrong_field_count",
                          "non_numeric")},
            "timestamp_audit": sd.timestamp_audit,
        })
        print(f"[3g.1] {sd.subject_id}: {sd.n_rows_valid} rows "
              f"({sd.n_rows_dropped_malformed} malformed dropped)",
              flush=True)
        c = assess_subject(sd, pp)
        totals.update(c)
        print(f"[3g.1]   -> {dict(c)}", flush=True)
        del sd

    # Re-read passports for views + summary (single pass, bounded memory
    # via line iteration into a list of dicts — passports are compact).
    passports = []
    with open(pp) as f:
        for line in f:
            passports.append(json.loads(line))

    view_doc = views.build_views(passports)
    (OUT_DIR / "use_case_views.json").write_text(
        json.dumps(view_doc, indent=1))
    summary = views.summarize(passports)
    summary["subjects"] = manifest_subjects
    (OUT_DIR / "assessment_summary.json").write_text(
        json.dumps(summary, indent=1))

    # Compress the large passport log (canonical artifact is .jsonl.gz).
    import gzip, shutil
    with open(pp, "rb") as fi, gzip.open(str(pp) + ".gz", "wb") as fo:
        shutil.copyfileobj(fi, fo, 1 << 20)
    pp.unlink()

    manifest = {
        "milestone": "3G.1",
        "spec_version": spec.SPEC_VERSION,
        "engine": {"module": spec.ENGINE_MODULE, "file": spec.ENGINE_FILE,
                   "scoring_version": spec.SCORING_VERSION,
                   "modification": "none (read-only)"},
        "data_dir": str(pamap2.resolve_data_dir(data_dir)),
        "subjects": [{k: s[k] for k in
                      ("subject_id", "sha256", "n_rows_valid")}
                     for s in manifest_subjects],
        "window_geometry": {"window_samples": spec.WINDOW_SAMPLES,
                            "stride": spec.WINDOW_SAMPLES,
                            "overlap": 0},
        "totals": dict(totals),
        "outputs": {
            "passports": "passports.jsonl.gz",
            "views": "use_case_views.json",
            "summary": "assessment_summary.json",
        },
        "scope": ("evidence assessment only; no model training, no "
                  "downstream selection-effectiveness claims"),
    }
    (OUT_DIR / "reproducibility_manifest.json").write_text(
        json.dumps(manifest, indent=1))
    print(f"[3g.1] wrote {pp} ({len(passports)} passports)")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()
    run(data_dir=args.data_dir)
