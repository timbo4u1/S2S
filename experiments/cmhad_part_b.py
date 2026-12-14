#!/usr/bin/env python3
"""C-MHAD Part B: paired, pre-registered fault-injection experiment.

Reads original C-MHAD trials through cmhad_adapter.py. Original trial files are
never modified. Every injected fault is constructed in memory from a copy.

Protocol engine: 25453b3c47780ea502a12d23abaeaff9400e9c64
Protocol RNG seed: 20261101
Part B window stride: 128 samples (overlapping); a fresh PhysicsEngine is used
for each original and each faulted certification.

Important protocol clarification for the gap condition:
  Amendment 1 says to take 256+m samples and delete m samples so the faulted
  sequence remains 256 samples. The paired unmodified source is therefore
  256+m samples, while the faulted copy is 256 samples. This is an unavoidable
  length mismatch under that literal construction. The script reports both
  lengths explicitly and requires --confirm-gap-length-mismatch for a full
  run. Record this interpretation in a protocol amendment before running the
  full experiment. --smoke is permitted without that flag because it is only
  a code-path check, not a result to report.

Usage:
  python3 experiments/cmhad_part_b.py --self-test
  python3 experiments/cmhad_part_b.py --smoke
  python3 experiments/cmhad_part_b.py --confirm-gap-length-mismatch

Use --overwrite only for an intentional rerun after inspecting prior outputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cmhad_adapter import (  # noqa: E402
    PART_B_STRIDE,
    WIN,
    iter_windows,
    load_trial,
    trial_files,
    trial_ids,
)
from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine  # noqa: E402

ENGINE_COMMIT = "25453b3c47780ea502a12d23abaeaff9400e9c64"
RNG_SEED = 20261101
BOOTSTRAP_REPLICATES = 10_000
SEGMENT = "waist"
EXPECTED_TRIALS = 120
EXPECTED_SUBJECTS = 12

TIER_RANK = {"REJECTED": 0, "BRONZE": 1, "SILVER": 2, "GOLD": 3}
TIER_ELIGIBLE = {"GOLD", "SILVER", "BRONZE"}

PAIR_FIELDS = [
    "condition", "fault_type", "severity", "role",
    "subject", "trial", "window_index", "sample_start",
    "original_n_samples", "faulted_n_samples",
    "donor_subject", "donor_trial", "donor_window_index",
    "injection_metadata_json",
    "original_tier", "faulted_tier",
    "original_assessment_status", "faulted_assessment_status",
    "original_n_laws_assessed", "faulted_n_laws_assessed",
    "original_assessed_coverage", "faulted_assessed_coverage",
    "primary_eligible", "primary_detected", "primary_exclusion_reason",
    "targeted_eligible", "targeted_detected", "targeted_exclusion_reason",
    "tier_eligible", "tier_deteriorated", "tier_exclusion_reason",
    "exact_law_status_match", "tier_preserved", "new_failures_json",
    "original_laws_failed_json", "faulted_laws_failed_json",
    "original_laws_not_assessed_json", "faulted_laws_not_assessed_json",
    "original_law_statuses_json", "faulted_law_statuses_json",
    "original_error_laws_json", "faulted_error_laws_json",
]


def git_text(*args: str) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    return proc.stdout.strip()


def verify_engine_pin() -> str:
    """Fail closed unless the engine package equals the protocol's frozen tree."""
    checks = (
        ("diff", "--quiet", ENGINE_COMMIT, "HEAD", "--", "s2s_standard_v1_3"),
        ("diff", "--quiet", "HEAD", "--", "s2s_standard_v1_3"),
        ("diff", "--cached", "--quiet", "HEAD", "--", "s2s_standard_v1_3"),
    )
    for args in checks:
        proc = subprocess.run(["git", *args], cwd=REPO_ROOT)
        if proc.returncode != 0:
            raise RuntimeError(
                "S2S engine package differs from the frozen protocol engine or "
                "has local/staged changes. Do not run Part B until reconciled."
            )
    return git_text("rev-parse", "HEAD")


def build_conditions() -> List[Dict[str, Any]]:
    conditions: List[Dict[str, Any]] = []
    for k in (8, 16, 32):
        conditions.append({
            "name": f"freeze_k{k}", "fault_type": "freeze", "severity": f"k={k}",
            "value": k, "role": "fault", "target_laws": ["sensor_freeze"],
            "extra_samples": 0,
        })
    for magnitude in (5, 20, 50):
        conditions.append({
            "name": f"spike_{magnitude}ms2", "fault_type": "spike",
            "severity": f"{magnitude} m/s^2", "value": magnitude,
            "role": "fault", "target_laws": ["pointwise_jerk", "jerk_bounds"],
            "extra_samples": 0,
        })
    for m in (1, 3, 10):
        conditions.append({
            "name": f"gap_delete_{m}", "fault_type": "gap", "severity": f"delete {m}",
            "value": m, "role": "fault", "target_laws": [],
            "extra_samples": m,
        })
    for factor in (1.2, 2.0, 9.81):
        label = str(factor).replace(".", "p")
        conditions.append({
            "name": f"scale_x{label}", "fault_type": "scale", "severity": f"x{factor:g}",
            "value": factor, "role": "fault", "target_laws": [],
            "extra_samples": 0,
        })
    for percentile in (95, 90, 80):
        conditions.append({
            "name": f"clip_p{percentile}", "fault_type": "clip", "severity": f"p{percentile}",
            "value": percentile, "role": "fault", "target_laws": [],
            "extra_samples": 0,
        })
    for sigma in (1, 3, 6):
        conditions.append({
            "name": f"jitter_sigma{sigma}ms", "fault_type": "jitter",
            "severity": f"sigma={sigma} ms", "value": sigma,
            "role": "fault", "target_laws": [], "extra_samples": 0,
        })
    conditions.extend([
        {
            "name": "splice_other_subject", "fault_type": "splice", "severity": "other-subject second half",
            "value": None, "role": "fault", "target_laws": ["intra_window_splice"],
            "extra_samples": 0,
        },
        {
            "name": "axis_swap_joint_xz", "fault_type": "axis_swap_joint",
            "severity": "swap X/Z in accel and gyro", "value": None,
            "role": "invariance_control", "target_laws": [], "extra_samples": 0,
        },
        {
            "name": "axis_swap_accel_only_xz", "fault_type": "axis_swap_accel_only",
            "severity": "swap X/Z in accel only", "value": None,
            "role": "fault", "target_laws": [], "extra_samples": 0,
        },
        {
            "name": "accel_divide_9p81", "fault_type": "accel_unit_error",
            "severity": "accel m/s^2 divided by 9.81", "value": 9.81,
            "role": "fault", "target_laws": [], "extra_samples": 0,
        },
        {
            "name": "gyro_deg_s_as_rad_s", "fault_type": "gyro_unit_error",
            "severity": "gyro multiplied by 180/pi", "value": 180.0 / math.pi,
            "role": "fault", "target_laws": [], "extra_samples": 0,
        },
    ])
    return conditions


def _candidate_id(candidate: Dict[str, Any]) -> str:
    return f"S{candidate['subject']:02d}_T{candidate['trial']:02d}_W{candidate['window_index']:04d}"


def load_candidates(smoke: bool = False) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    paths = trial_files()
    if len(paths) != EXPECTED_TRIALS:
        raise RuntimeError(f"Expected {EXPECTED_TRIALS} C-MHAD trial files; found {len(paths)}")

    seen_trials = set()
    subjects = set()
    candidates: List[Dict[str, Any]] = []
    total_stride_windows = 0
    naturally_gap_windows = 0

    for path in paths:
        subject, trial = trial_ids(path)
        subjects.add(subject)
        if (subject, trial) in seen_trials:
            raise RuntimeError(f"Duplicate trial identifier: S{subject:02d} T{trial:02d}")
        seen_trials.add((subject, trial))
        tr = load_trial(path)
        ts = np.asarray(tr["ts_ns"], dtype=np.int64)
        accel = np.asarray(tr["accel"], dtype=np.float64)
        gyro = np.asarray(tr["gyro"], dtype=np.float64)
        if len(ts) != len(accel) or len(ts) != len(gyro):
            raise RuntimeError(f"Timestamp/sensor length mismatch: {path}")
        if len(ts) < WIN or not np.all(np.diff(ts) > 0):
            raise RuntimeError(f"Invalid timestamps or insufficient samples: {path}")
        if not (np.isfinite(accel).all() and np.isfinite(gyro).all()):
            raise RuntimeError(f"Non-finite sensor values found: {path}")

        for window_index, (start, end, contains_gap) in enumerate(
            iter_windows(tr, stride=PART_B_STRIDE)
        ):
            total_stride_windows += 1
            if contains_gap:
                naturally_gap_windows += 1
                continue
            candidates.append({
                "subject": subject,
                "trial": trial,
                "window_index": window_index,
                "start": start,
                "end": end,
                "path": str(path),
                "trial_data": tr,
            })

    if len(subjects) != EXPECTED_SUBJECTS:
        raise RuntimeError(f"Expected {EXPECTED_SUBJECTS} subjects; found {len(subjects)}")
    if len(seen_trials) != EXPECTED_TRIALS:
        raise RuntimeError("Trial accounting mismatch")

    if smoke:
        limited: List[Dict[str, Any]] = []
        per_subject = Counter()
        for item in candidates:
            if per_subject[item["subject"]] < 2:
                limited.append(item)
                per_subject[item["subject"]] += 1
        candidates = limited
        if len(per_subject) < 2:
            raise RuntimeError("Smoke mode needs non-gap windows from at least two subjects")

    info = {
        "trial_count": len(seen_trials),
        "subject_count": len(subjects),
        "stride_windows_total": total_stride_windows,
        "stride_windows_with_natural_gaps_excluded": naturally_gap_windows,
        "non_gap_candidates_before_smoke_limit": total_stride_windows - naturally_gap_windows,
        "selected_non_gap_windows": len(candidates),
        "smoke_mode": smoke,
    }
    return candidates, info


def get_source(candidate: Dict[str, Any], extra_samples: int = 0) -> Dict[str, np.ndarray]:
    tr = candidate["trial_data"]
    start = candidate["start"]
    end = candidate["end"] + extra_samples
    if end > len(tr["ts_ns"]):
        raise ValueError("Source segment runs beyond trial end")
    return {
        "timestamps_ns": np.asarray(tr["ts_ns"][start:end], dtype=np.int64).copy(),
        "accel": np.asarray(tr["accel"][start:end], dtype=np.float64).copy(),
        "gyro": np.asarray(tr["gyro"][start:end], dtype=np.float64).copy(),
    }


def segment_has_gap(candidate: Dict[str, Any], length: int) -> bool:
    tr = candidate["trial_data"]
    start = candidate["start"]
    end = start + length
    if end > len(tr["ts_ns"]):
        return True
    gap_at = np.asarray(tr["gap_at"], dtype=np.int64)
    return bool(((gap_at >= start) & (gap_at < end)).any())


def gap_candidates(candidates: Sequence[Dict[str, Any]], m: int) -> List[Dict[str, Any]]:
    """Only use a 256+m source span that contains no pre-existing timestamp gap."""
    return [
        item for item in candidates
        if item["end"] + m <= len(item["trial_data"]["ts_ns"])
        and not segment_has_gap(item, WIN + m)
    ]


def apply_fault(
    condition: Dict[str, Any],
    source: Dict[str, np.ndarray],
    rng: random.Random,
    candidate: Dict[str, Any],
    donor_candidates: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], Optional[Dict[str, Any]]]:
    """Return a faulted in-memory copy, injection metadata and optional donor."""
    ts = source["timestamps_ns"].copy()
    accel = source["accel"].copy()
    gyro = source["gyro"].copy()
    kind = condition["fault_type"]
    value = condition["value"]
    metadata: Dict[str, Any] = {}
    donor: Optional[Dict[str, Any]] = None

    if kind == "freeze":
        k = int(value)
        n = len(ts)
        # Prefer boundaries that make the injected vector run exactly k samples.
        exact_candidates = []
        fallback_candidates = []
        for start in range(1, n - k):
            anchor = accel[start].tolist() + gyro[start].tolist()
            prev = accel[start - 1].tolist() + gyro[start - 1].tolist()
            after = accel[start + k].tolist() + gyro[start + k].tolist()
            if anchor != prev and anchor != after:
                fallback_candidates.append(start)
                prev_a = accel[start - 1]
                next_a = accel[start + k]
                if np.all(np.abs(accel[start] - prev_a) >= 1e-6) and np.all(
                    np.abs(accel[start] - next_a) >= 1e-6
                ):
                    exact_candidates.append(start)
        pool = exact_candidates or fallback_candidates
        if not pool:
            raise RuntimeError(f"Could not place a {k}-sample freeze with distinct boundaries")
        start = rng.choice(pool)
        accel[start + 1:start + k] = accel[start]
        gyro[start + 1:start + k] = gyro[start]
        metadata.update({
            "freeze_start_index": start,
            "freeze_length_samples": k,
            "all_accel_axis_boundaries_distinct": bool(exact_candidates),
        })

    elif kind == "spike":
        index = rng.randint(1, len(ts) - 2)
        axis = rng.randrange(3)
        sign = rng.choice((-1, 1))
        offset = sign * float(value)
        accel[index, axis] += offset
        metadata.update({
            "sample_index": index,
            "accel_axis": "xyz"[axis],
            "signed_offset_ms2": offset,
        })

    elif kind == "gap":
        m = int(value)
        if len(ts) != WIN + m:
            raise RuntimeError(f"Gap source must have {WIN + m} samples; got {len(ts)}")
        delete_start = rng.randint(1, len(ts) - m - 1)
        removed_ts = ts[delete_start:delete_start + m]
        keep = np.ones(len(ts), dtype=bool)
        keep[delete_start:delete_start + m] = False
        ts = ts[keep]
        accel = accel[keep]
        gyro = gyro[keep]
        if len(ts) != WIN:
            raise RuntimeError("Gap injection did not produce exactly 256 samples")
        metadata.update({
            "deleted_start_index": delete_start,
            "deleted_samples": m,
            "deleted_first_timestamp_ns": int(removed_ts[0]),
            "deleted_last_timestamp_ns": int(removed_ts[-1]),
            "faulted_n_samples": int(len(ts)),
        })

    elif kind == "scale":
        accel *= float(value)
        metadata["acceleration_scale_factor"] = float(value)

    elif kind == "clip":
        percentile = float(value)
        limits = np.percentile(np.abs(accel), percentile, axis=0)
        accel = np.clip(accel, -limits, limits)
        metadata.update({
            "absolute_axis_clip_percentile": percentile,
            "axis_clip_limits_ms2": [float(x) for x in limits],
        })

    elif kind == "jitter":
        sigma_ms = float(value)
        sigma_ns = sigma_ms * 1e6
        original_ts = ts.copy()
        attempts = 0
        while True:
            attempts += 1
            noise = np.asarray([rng.gauss(0.0, sigma_ns) for _ in range(len(ts))], dtype=np.float64)
            jittered = np.rint(original_ts.astype(np.float64) + noise - noise[0]).astype(np.int64)
            if np.all(np.diff(jittered) > 0):
                ts = jittered
                break
            if attempts >= 1000:
                raise RuntimeError("Could not draw monotonic timestamp jitter after 1000 attempts")
        actual_ms = (ts - original_ts).astype(np.float64) / 1e6
        metadata.update({
            "timestamp_jitter_sigma_ms": sigma_ms,
            "jitter_redraw_attempts": attempts,
            "actual_max_abs_jitter_ms": float(np.max(np.abs(actual_ms))),
            "minimum_faulted_interval_ms": float(np.min(np.diff(ts)) / 1e6),
        })

    elif kind == "splice":
        eligible_donors = [d for d in donor_candidates if d["subject"] != candidate["subject"]]
        if not eligible_donors:
            raise RuntimeError("No non-gap donor window from another subject is available")
        donor = rng.choice(eligible_donors)
        donor_raw = get_source(donor)
        if len(donor_raw["accel"]) != WIN:
            raise RuntimeError("Splice donor must be a 256-sample window")
        half = WIN // 2
        accel[half:] = donor_raw["accel"][half:]
        gyro[half:] = donor_raw["gyro"][half:]
        metadata.update({
            "splice_start_index": half,
            "splice_end_exclusive": WIN,
            "donor_subject": f"S{donor['subject']:02d}",
            "donor_trial": f"T{donor['trial']:02d}",
            "donor_window_index": int(donor["window_index"]),
        })

    elif kind == "axis_swap_joint":
        accel[:, [0, 2]] = accel[:, [2, 0]]
        gyro[:, [0, 2]] = gyro[:, [2, 0]]
        metadata["permutation"] = "x<->z in accel and gyro"

    elif kind == "axis_swap_accel_only":
        accel[:, [0, 2]] = accel[:, [2, 0]]
        metadata["permutation"] = "x<->z in accel only"

    elif kind == "accel_unit_error":
        accel /= 9.81
        metadata["incorrect_conversion"] = "m/s^2 values divided by 9.81 then passed as m/s^2"

    elif kind == "gyro_unit_error":
        gyro *= 180.0 / math.pi
        metadata["incorrect_conversion"] = "rad/s values multiplied by 180/pi then passed as rad/s"

    else:
        raise ValueError(f"Unknown fault type: {kind}")

    if len(ts) != len(accel) or len(ts) != len(gyro):
        raise RuntimeError(f"Fault {condition['name']} produced inconsistent array lengths")
    if not np.all(np.diff(ts) > 0):
        raise RuntimeError(f"Fault {condition['name']} produced non-monotonic timestamps")
    if not (np.isfinite(accel).all() and np.isfinite(gyro).all()):
        raise RuntimeError(f"Fault {condition['name']} produced non-finite sensor values")

    return {"timestamps_ns": ts, "accel": accel, "gyro": gyro}, metadata, donor


def certify_raw(raw: Dict[str, np.ndarray], candidate: Dict[str, Any]) -> Dict[str, Any]:
    """Fresh engine for every single-window certification; no state is shared."""
    engine = PhysicsEngine()
    imu_raw = {
        "timestamps_ns": [int(x) for x in raw["timestamps_ns"]],
        "accel": raw["accel"].tolist(),
        "gyro": raw["gyro"].tolist(),
    }
    result = engine.certify(
        imu_raw=imu_raw,
        segment=SEGMENT,
        device_id="C-MHAD-Shimmer3-waist",
        session_id=f"S{candidate['subject']:02d}_T{candidate['trial']:02d}",
    )
    if not result.get("law_statuses"):
        raise RuntimeError(
            f"No law_statuses for {_candidate_id(candidate)}; cannot score paired result"
        )
    return result


def extract_error_laws(result: Dict[str, Any]) -> List[str]:
    out = []
    details = result.get("law_details", {})
    if isinstance(details, dict):
        for law, detail in details.items():
            if isinstance(detail, dict) and str(detail.get("skip", "")).startswith("ERROR:"):
                out.append(law)
    return sorted(set(out))


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def result_view(result: Dict[str, Any]) -> Dict[str, Any]:
    statuses = result.get("law_statuses", {})
    return {
        "tier": str(result.get("tier", "UNKNOWN")),
        "assessment_status": str(result.get("assessment_status", "UNKNOWN")),
        "n_laws_assessed": int(result.get("n_laws_assessed", 0)),
        "n_laws_checked": int(result.get("n_laws_checked", len(statuses))),
        "assessed_coverage": (
            int(result.get("n_laws_assessed", 0)) / int(result.get("n_laws_checked", len(statuses)))
            if int(result.get("n_laws_checked", len(statuses))) else 0.0
        ),
        "statuses": dict(statuses),
        "failed": sorted(result.get("laws_failed", [])),
        "not_assessed": sorted(result.get("laws_not_assessed", [])),
        "error_laws": extract_error_laws(result),
    }


def metric_accumulator(subject_ids: Sequence[int]) -> Dict[str, Dict[int, Dict[str, int]]]:
    return {
        metric: {
            subject: {"pairs": 0, "eligible": 0, "detected": 0}
            for subject in subject_ids
        }
        for metric in ("primary_new_failure", "targeted_detection", "tier_deterioration", "law_status_invariance", "tier_invariance")
    }


def record_metric(
    counts: Dict[str, Dict[int, Dict[str, int]]],
    metric: str,
    subject: int,
    eligible: bool,
    detected: bool,
) -> None:
    row = counts[metric][subject]
    row["pairs"] += 1
    if eligible:
        row["eligible"] += 1
        row["detected"] += int(detected)


def bootstrap_metric(
    counts: Dict[int, Dict[str, int]],
    metric: str,
    seed: int = RNG_SEED,
) -> Dict[str, Any]:
    eligible_subjects = []
    per_subject = []
    total_pairs = total_eligible = total_detected = 0
    for subject in sorted(counts):
        item = counts[subject]
        pairs = int(item["pairs"])
        eligible = int(item["eligible"])
        detected = int(item["detected"])
        total_pairs += pairs
        total_eligible += eligible
        total_detected += detected
        rate = detected / eligible if eligible else None
        if eligible:
            eligible_subjects.append(rate)
        per_subject.append({
            "subject": f"S{subject:02d}",
            "pairs": pairs,
            "eligible_pairs": eligible,
            "excluded_pairs": pairs - eligible,
            "detected_pairs": detected,
            "rate": rate,
        })

    if not eligible_subjects:
        return {
            "metric": metric,
            "pairs": total_pairs,
            "eligible_pairs": 0,
            "excluded_pairs": total_pairs,
            "detected_pairs": 0,
            "pooled_pair_rate": None,
            "eligible_subjects": 0,
            "equal_weight_subject_mean_rate": None,
            "subject_bootstrap_95pct_ci": None,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": seed,
            "per_subject": per_subject,
        }

    point = statistics.mean(eligible_subjects)
    rng = random.Random(seed)
    draws = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sample = [rng.choice(eligible_subjects) for _ in eligible_subjects]
        draws.append(statistics.mean(sample))
    lower, upper = np.percentile(np.asarray(draws, dtype=float), [2.5, 97.5])
    return {
        "metric": metric,
        "pairs": total_pairs,
        "eligible_pairs": total_eligible,
        "excluded_pairs": total_pairs - total_eligible,
        "detected_pairs": total_detected,
        "pooled_pair_rate": total_detected / total_eligible if total_eligible else None,
        "eligible_subjects": len(eligible_subjects),
        "equal_weight_subject_mean_rate": point,
        "subject_bootstrap_95pct_ci": [float(lower), float(upper)],
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": seed,
        "per_subject": per_subject,
    }


def evaluate_pair(
    original: Dict[str, Any],
    faulted: Dict[str, Any],
    target_laws: Sequence[str],
) -> Dict[str, Any]:
    o = original if "statuses" in original else result_view(original)
    f = faulted if "statuses" in faulted else result_view(faulted)
    os = o["statuses"]
    fs = f["statuses"]
    common = sorted(set(os) & set(fs))
    new_failures = [law for law in common if os[law] == "PASS" and fs[law] == "FAIL"]
    primary_testable = [law for law in common if os[law] == "PASS" and fs[law] in ("PASS", "FAIL")]
    primary_eligible = bool(primary_testable)
    primary_detected = bool(new_failures) if primary_eligible else False

    target_testable = [
        law for law in target_laws
        if os.get(law) == "PASS" and fs.get(law) in ("PASS", "FAIL")
    ]
    targeted_eligible = bool(target_testable) if target_laws else False
    targeted_detected = any(os[law] == "PASS" and fs[law] == "FAIL" for law in target_testable)

    tier_eligible = o["tier"] in TIER_ELIGIBLE
    tier_deteriorated = False
    if tier_eligible and f["tier"] in TIER_RANK:
        tier_deteriorated = TIER_RANK[f["tier"]] < TIER_RANK[o["tier"]]

    return {
        "original_view": o,
        "faulted_view": f,
        "new_failures": new_failures,
        "primary_testable_laws": primary_testable,
        "primary_eligible": primary_eligible,
        "primary_detected": primary_detected,
        "target_testable_laws": target_testable,
        "targeted_eligible": targeted_eligible,
        "targeted_detected": targeted_detected,
        "tier_eligible": tier_eligible,
        "tier_deteriorated": tier_deteriorated,
        "exact_law_status_match": os == fs,
        "tier_preserved": o["tier"] == f["tier"],
    }


def _exclusion_reason_primary(pair: Dict[str, Any]) -> str:
    return "" if pair["primary_eligible"] else "NO_ORIGINAL_PASS_LAW_REMAINED_ASSESSABLE"


def _exclusion_reason_targeted(pair: Dict[str, Any], target_laws: Sequence[str]) -> str:
    if not target_laws:
        return "NOT_APPLICABLE_NO_PREDECLARED_TARGET_LAW"
    return "" if pair["targeted_eligible"] else "NO_TARGET_LAW_PASS_IN_ORIGINAL_AND_ASSESSABLE_IN_FAULTED"


def _exclusion_reason_tier(pair: Dict[str, Any]) -> str:
    if pair["original_view"]["tier"] == "UNVERIFIED":
        return "ORIGINAL_UNVERIFIED_REPORTED_SEPARATELY"
    if pair["original_view"]["tier"] == "REJECTED":
        return "ORIGINAL_ALREADY_REJECTED"
    return "" if pair["tier_eligible"] else "ORIGINAL_TIER_NOT_ELIGIBLE"


def process_condition(
    condition: Dict[str, Any],
    candidates: Sequence[Dict[str, Any]],
    donor_candidates: Sequence[Dict[str, Any]],
    rng: random.Random,
    pair_writer: csv.DictWriter,
    original_cache: Dict[Tuple[str, int], Dict[str, Any]],
) -> Dict[str, Any]:
    kind = condition["fault_type"]
    extra = int(condition["extra_samples"])
    if kind == "gap":
        selected = gap_candidates(candidates, extra)
        source_excluded = len(candidates) - len(selected)
    else:
        selected = list(candidates)
        source_excluded = 0

    metric_counts = metric_accumulator(sorted({x["subject"] for x in candidates}))
    error_counts = {"original": Counter(), "faulted": Counter()}
    pair_length_counts = Counter()
    tier_original_counts = Counter()
    tier_faulted_counts = Counter()

    for pair_index, candidate in enumerate(selected, 1):
        source = get_source(candidate, extra_samples=extra)
        source_len = len(source["timestamps_ns"])
        cache_key = (_candidate_id(candidate), source_len)
        if cache_key not in original_cache:
            original_cache[cache_key] = result_view(certify_raw(source, candidate))
        original_result_view = original_cache[cache_key]

        fault_raw, injection_metadata, donor = apply_fault(
            condition, source, rng, candidate, donor_candidates
        )
        fault_result_view = result_view(certify_raw(fault_raw, candidate))
        pair = evaluate_pair(original_result_view, fault_result_view, condition["target_laws"])
        ov = pair["original_view"]
        fv = pair["faulted_view"]

        record_metric(metric_counts, "primary_new_failure", candidate["subject"],
                      pair["primary_eligible"], pair["primary_detected"])
        if condition["target_laws"]:
            record_metric(metric_counts, "targeted_detection", candidate["subject"],
                          pair["targeted_eligible"], pair["targeted_detected"])
        record_metric(metric_counts, "tier_deterioration", candidate["subject"],
                      pair["tier_eligible"], pair["tier_deteriorated"])
        if condition["role"] == "invariance_control":
            record_metric(metric_counts, "law_status_invariance", candidate["subject"],
                          True, pair["exact_law_status_match"])
            record_metric(metric_counts, "tier_invariance", candidate["subject"],
                          True, pair["tier_preserved"])

        error_counts["original"].update(ov["error_laws"])
        error_counts["faulted"].update(fv["error_laws"])
        tier_original_counts[ov["tier"]] += 1
        tier_faulted_counts[fv["tier"]] += 1
        pair_length_counts[f"{source_len}->{len(fault_raw['timestamps_ns'])}"] += 1

        donor_subject = f"S{donor['subject']:02d}" if donor else ""
        donor_trial = f"T{donor['trial']:02d}" if donor else ""
        donor_index = int(donor["window_index"]) if donor else ""
        row = {
            "condition": condition["name"],
            "fault_type": kind,
            "severity": condition["severity"],
            "role": condition["role"],
            "subject": f"S{candidate['subject']:02d}",
            "trial": f"T{candidate['trial']:02d}",
            "window_index": candidate["window_index"],
            "sample_start": candidate["start"],
            "original_n_samples": source_len,
            "faulted_n_samples": len(fault_raw["timestamps_ns"]),
            "donor_subject": donor_subject,
            "donor_trial": donor_trial,
            "donor_window_index": donor_index,
            "injection_metadata_json": _json(injection_metadata),
            "original_tier": ov["tier"],
            "faulted_tier": fv["tier"],
            "original_assessment_status": ov["assessment_status"],
            "faulted_assessment_status": fv["assessment_status"],
            "original_n_laws_assessed": ov["n_laws_assessed"],
            "faulted_n_laws_assessed": fv["n_laws_assessed"],
            "original_assessed_coverage": f"{ov['assessed_coverage']:.8f}",
            "faulted_assessed_coverage": f"{fv['assessed_coverage']:.8f}",
            "primary_eligible": int(pair["primary_eligible"]),
            "primary_detected": int(pair["primary_detected"]) if pair["primary_eligible"] else "",
            "primary_exclusion_reason": _exclusion_reason_primary(pair),
            "targeted_eligible": (
                int(pair["targeted_eligible"]) if condition["target_laws"] else ""
            ),
            "targeted_detected": (
                int(pair["targeted_detected"]) if condition["target_laws"] and pair["targeted_eligible"] else ""
            ),
            "targeted_exclusion_reason": _exclusion_reason_targeted(pair, condition["target_laws"]),
            "tier_eligible": int(pair["tier_eligible"]),
            "tier_deteriorated": int(pair["tier_deteriorated"]) if pair["tier_eligible"] else "",
            "tier_exclusion_reason": _exclusion_reason_tier(pair),
            "exact_law_status_match": int(pair["exact_law_status_match"]),
            "tier_preserved": int(pair["tier_preserved"]),
            "new_failures_json": _json(pair["new_failures"]),
            "original_laws_failed_json": _json(ov["failed"]),
            "faulted_laws_failed_json": _json(fv["failed"]),
            "original_laws_not_assessed_json": _json(ov["not_assessed"]),
            "faulted_laws_not_assessed_json": _json(fv["not_assessed"]),
            "original_law_statuses_json": _json(ov["statuses"]),
            "faulted_law_statuses_json": _json(fv["statuses"]),
            "original_error_laws_json": _json(ov["error_laws"]),
            "faulted_error_laws_json": _json(fv["error_laws"]),
        }
        pair_writer.writerow(row)

        if pair_index % 500 == 0:
            print(f"  {condition['name']}: processed {pair_index}/{len(selected)} pairs", flush=True)

    metrics = {
        "primary_new_failure": bootstrap_metric(metric_counts["primary_new_failure"], "primary_new_failure"),
        "tier_deterioration": bootstrap_metric(metric_counts["tier_deterioration"], "tier_deterioration"),
    }
    if condition["target_laws"]:
        metrics["targeted_detection"] = bootstrap_metric(
            metric_counts["targeted_detection"], "targeted_detection"
        )
    if condition["role"] == "invariance_control":
        metrics["law_status_invariance"] = bootstrap_metric(
            metric_counts["law_status_invariance"], "law_status_invariance"
        )
        metrics["tier_invariance"] = bootstrap_metric(
            metric_counts["tier_invariance"], "tier_invariance"
        )

    subject_rows = []
    for metric_name, by_subject in metric_counts.items():
        if metric_name == "targeted_detection" and not condition["target_laws"]:
            continue
        if metric_name in ("law_status_invariance", "tier_invariance") and condition["role"] != "invariance_control":
            continue
        for subject in sorted(by_subject):
            item = by_subject[subject]
            subject_rows.append({
                "condition": condition["name"],
                "metric": metric_name,
                "subject": f"S{subject:02d}",
                "pairs": item["pairs"],
                "eligible_pairs": item["eligible"],
                "excluded_pairs": item["pairs"] - item["eligible"],
                "detected_pairs": item["detected"],
                "rate": item["detected"] / item["eligible"] if item["eligible"] else "",
            })

    total_pairs = len(selected)
    primary = metrics["primary_new_failure"]
    targeted = metrics.get("targeted_detection")
    tier = metrics["tier_deterioration"]
    report = {
        "condition": condition["name"],
        "fault_type": kind,
        "severity": condition["severity"],
        "role": condition["role"],
        "target_laws": list(condition["target_laws"]),
        "candidate_non_gap_windows": len(candidates),
        "source_windows_excluded_for_gap_condition": source_excluded,
        "paired_windows_processed": total_pairs,
        "original_to_faulted_sample_count_pairs": dict(sorted(pair_length_counts.items())),
        "original_tier_distribution": dict(sorted(tier_original_counts.items())),
        "faulted_tier_distribution": dict(sorted(tier_faulted_counts.items())),
        "original_unverified_pairs": int(tier_original_counts.get("UNVERIFIED", 0)),
        "original_rejected_pairs": int(tier_original_counts.get("REJECTED", 0)),
        "faulted_unverified_pairs": int(tier_faulted_counts.get("UNVERIFIED", 0)),
        "primary_new_failure_detection": primary,
        "targeted_detection": targeted,
        "tier_deterioration": tier,
        "original_engine_error_skip_counts": dict(sorted(error_counts["original"].items())),
        "faulted_engine_error_skip_counts": dict(sorted(error_counts["faulted"].items())),
        "metrics": metrics,
        "subject_rows": subject_rows,
    }
    if condition["role"] == "invariance_control":
        report["invariance_control"] = {
            "law_status_exact_match": metrics["law_status_invariance"],
            "tier_preservation": metrics["tier_invariance"],
            "tier_preservation_count": metrics["tier_invariance"]["detected_pairs"],
            "tier_preservation_rate": metrics["tier_invariance"]["pooled_pair_rate"],
            "interpretation": (
                "This joint X/Z permutation is a control, not a corruption-detection target. "
                "Use exact law-status preservation and tier preservation as invariance diagnostics."
            ),
        }
    return report


def create_temp_path(target: Path) -> Path:
    fd, name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    return Path(name)


def run_experiment(smoke: bool = False, overwrite: bool = False) -> Dict[str, Any]:
    run_head = verify_engine_pin()
    protocol_commit = git_text("log", "-1", "--format=%H", "--", "docs/cmhad_protocol.md")
    candidates, input_info = load_candidates(smoke=smoke)
    if not candidates:
        raise RuntimeError("No eligible non-gap Part B windows were found")

    conditions = build_conditions()
    output_suffix = "_smoke" if smoke else ""
    exp_dir = REPO_ROOT / "experiments"
    output_paths = {
        "pairs_csv": exp_dir / f"results_cmhad_part_b{output_suffix}_pairs.csv",
        "subjects_csv": exp_dir / f"results_cmhad_part_b{output_suffix}_subjects.csv",
        "summary_json": exp_dir / f"results_cmhad_part_b{output_suffix}_summary.json",
    }
    existing = [str(path.relative_to(REPO_ROOT)) for path in output_paths.values() if path.exists()]
    if existing and not overwrite:
        raise SystemExit(
            "Refusing to overwrite existing Part B outputs: " + ", ".join(existing)
            + ". Inspect them first; use --overwrite only for an intentional rerun."
        )

    exp_dir.mkdir(parents=True, exist_ok=True)
    temp_paths = {key: create_temp_path(path) for key, path in output_paths.items()}
    original_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}
    rng = random.Random(RNG_SEED)
    condition_reports = []
    started = datetime.now(timezone.utc)

    try:
        with temp_paths["pairs_csv"].open("w", newline="", encoding="utf-8") as pair_file:
            pair_writer = csv.DictWriter(pair_file, fieldnames=PAIR_FIELDS)
            pair_writer.writeheader()

            for index, condition in enumerate(conditions, 1):
                print(f"[{index}/{len(conditions)}] {condition['name']}", flush=True)
                report = process_condition(
                    condition=condition,
                    candidates=candidates,
                    donor_candidates=candidates,
                    rng=rng,
                    pair_writer=pair_writer,
                    original_cache=original_cache,
                )
                condition_reports.append(report)
                print(
                    f"  pairs={report['paired_windows_processed']} "
                    f"primary={report['primary_new_failure_detection']['detected_pairs']}/"
                    f"{report['primary_new_failure_detection']['eligible_pairs']} eligible",
                    flush=True,
                )
            pair_file.flush()
            os.fsync(pair_file.fileno())

        subject_fields = [
            "condition", "metric", "subject", "pairs", "eligible_pairs",
            "excluded_pairs", "detected_pairs", "rate",
        ]
        with temp_paths["subjects_csv"].open("w", newline="", encoding="utf-8") as subject_file:
            writer = csv.DictWriter(subject_file, fieldnames=subject_fields)
            writer.writeheader()
            for report in condition_reports:
                for row in report.pop("subject_rows"):
                    writer.writerow(row)
            subject_file.flush()
            os.fsync(subject_file.fileno())

        ended = datetime.now(timezone.utc)
        summary = {
            "experiment": "C-MHAD Part B paired fault-injection validation",
            "run_timestamp_utc": started.isoformat(),
            "completed_timestamp_utc": ended.isoformat(),
            "repository_head": run_head,
            "protocol_commit": protocol_commit,
            "frozen_engine_commit": ENGINE_COMMIT,
            "segment": SEGMENT,
            "window_samples": WIN,
            "part_b_stride_samples": PART_B_STRIDE,
            "windowing": "overlapping stride-128; fresh PhysicsEngine for each original/faulted window",
            "rng_seed": RNG_SEED,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_unit": "subject; per-subject proportions first, equal-weight subject mean",
            "smoke_mode": smoke,
            "input": input_info,
            "condition_count": len(condition_reports),
            "total_pair_rows": sum(x["paired_windows_processed"] for x in condition_reports),
            "gap_pair_length_interpretation": (
                "For gap-delete-m, original paired input is 256+m samples and the faulted "
                "copy is 256 samples after deleting m samples. This follows Amendment 1's "
                "literal take-256+m-then-delete-m recipe; document this explicit paired-length "
                "interpretation in a protocol amendment before the full run."
            ),
            "detection_definitions": {
                "primary_new_failure": "At least one law transitions PASS in original to FAIL in faulted; eligible when at least one original PASS law remains assessable in faulted. Original REJECTED tier alone does not exclude.",
                "targeted": "At least one predeclared target law transitions PASS in original to FAIL in faulted; eligible when at least one target law is PASS in original and assessable in faulted.",
                "tier_deterioration": "Eligible only when original tier is GOLD, SILVER or BRONZE; lower tier means deterioration. Original REJECTED and UNVERIFIED are separately excluded/reported.",
                "invariance_control": "Joint accel+gyro X/Z swap is reported as a control using exact law-status and tier preservation; it is not a corruption-detection target.",
            },
            "conditions": condition_reports,
            "notes": [
                "Only non-gap source windows are used; natural gap windows are excluded before injection.",
                "For the gap fault, source spans containing a pre-existing timestamp gap are additionally excluded.",
                "All faults are applied to in-memory copies; original dataset files are read-only.",
                "No model accuracy, action-label alignment, or downstream task performance is evaluated.",
                "No thresholds are tuned and negative/missed detections are retained.",
                "The waist jerk bound remains provisional because the frozen engine uses the arm limit.",
                "A NOT_ASSESSED law is never counted as a pass or a detected failure.",
                "The joint X/Z axis permutation is an invariance control; accel-only X/Z swap is a separate fault.",
            ],
            "outputs": {key: str(path.relative_to(REPO_ROOT)) for key, path in output_paths.items()},
        }
        with temp_paths["summary_json"].open("w", encoding="utf-8") as summary_file:
            json.dump(summary, summary_file, indent=2, allow_nan=False)
            summary_file.write("\n")
            summary_file.flush()
            os.fsync(summary_file.fileno())

        for key, target in output_paths.items():
            os.replace(temp_paths[key], target)

    except Exception:
        print("Part B did not complete. Temporary output files, if any, were left with .tmp suffix.", file=sys.stderr)
        raise

    print("C-MHAD Part B completed.")
    print(f"engine_commit={ENGINE_COMMIT}")
    print(f"repository_head={run_head}")
    print(f"protocol_commit={protocol_commit}")
    print(f"conditions={len(condition_reports)} total_pair_rows={summary['total_pair_rows']}")
    print("outputs:")
    for path in output_paths.values():
        print(f"  {path.relative_to(REPO_ROOT)}")
    return summary


def run_self_tests() -> None:
    """Small deterministic transformation checks; does not read C-MHAD or certify."""
    rng = random.Random(RNG_SEED)
    n = WIN + 10
    ts = (np.arange(n, dtype=np.int64) * 20_000_000)
    t = np.arange(n, dtype=np.float64)
    accel = np.column_stack((np.sin(t / 7), np.cos(t / 9), 10.0 + np.sin(t / 11)))
    gyro = np.column_stack((np.sin(t / 5), np.cos(t / 6), np.sin(t / 8)))
    synthetic = {"timestamps_ns": ts, "accel": accel, "gyro": gyro}
    dummy = {"subject": 1, "trial": 1, "window_index": 0, "start": 0,
             "end": WIN, "trial_data": {"ts_ns": ts, "accel": accel, "gyro": gyro}}
    donor = {"subject": 2, "trial": 1, "window_index": 0, "start": 0,
             "end": WIN, "trial_data": {"ts_ns": ts, "accel": accel * 1.1, "gyro": gyro * 1.1}}

    checks = []
    for condition in build_conditions():
        extra = int(condition["extra_samples"])
        source = {k: v[:WIN + extra].copy() for k, v in synthetic.items()}
        faulted, meta, used_donor = apply_fault(condition, source, rng, dummy, [dummy, donor])
        assert len(faulted["timestamps_ns"]) == (WIN if condition["fault_type"] == "gap" else WIN + extra)
        assert np.all(np.diff(faulted["timestamps_ns"]) > 0)
        assert np.isfinite(faulted["accel"]).all() and np.isfinite(faulted["gyro"]).all()
        if condition["fault_type"] == "freeze":
            k = int(condition["value"])
            start = int(meta["freeze_start_index"])
            assert np.all(faulted["accel"][start:start + k] == faulted["accel"][start])
            assert np.all(faulted["gyro"][start:start + k] == faulted["gyro"][start])
        elif condition["fault_type"] == "gap":
            assert len(faulted["timestamps_ns"]) == WIN
            assert np.max(np.diff(faulted["timestamps_ns"])) >= (condition["value"] + 1) * 20_000_000
        elif condition["fault_type"] == "splice":
            assert used_donor is not None and used_donor["subject"] != dummy["subject"]
        elif condition["fault_type"] == "axis_swap_joint":
            assert np.array_equal(faulted["accel"][:, 0], source["accel"][:, 2])
            assert np.array_equal(faulted["gyro"][:, 2], source["gyro"][:, 0])
        checks.append(condition["name"])

    # Denominator semantics: original REJECTED is allowed for primary if a PASS law remains.
    original = {
        "tier": "REJECTED", "assessment_status": "PARTIAL", "n_laws_assessed": 2,
        "n_laws_checked": 3, "law_statuses": {"a": "PASS", "b": "FAIL", "c": "NOT_ASSESSED"},
        "laws_failed": ["b"], "laws_not_assessed": ["c"], "law_details": {},
    }
    faulted = {
        "tier": "REJECTED", "assessment_status": "PARTIAL", "n_laws_assessed": 2,
        "n_laws_checked": 3, "law_statuses": {"a": "FAIL", "b": "FAIL", "c": "NOT_ASSESSED"},
        "laws_failed": ["a", "b"], "laws_not_assessed": ["c"], "law_details": {},
    }
    scored = evaluate_pair(original, faulted, [])
    assert scored["primary_eligible"] and scored["primary_detected"]
    assert not scored["tier_eligible"]
    print(f"Part B self-tests passed: {len(checks)} fault/control transformations + denominator semantics")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="test transformations without dataset access or certification")
    parser.add_argument("--smoke", action="store_true", help="run all conditions on up to 2 non-gap windows per subject; writes *_smoke outputs")
    parser.add_argument("--overwrite", action="store_true", help="replace existing output files after an intentional rerun")
    parser.add_argument(
        "--confirm-gap-length-mismatch", action="store_true",
        help="acknowledge the documented 256+m original versus 256-sample gap-fault pair before a full run",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_tests()
        return 0
    if args.smoke and args.confirm_gap_length_mismatch:
        parser.error("--confirm-gap-length-mismatch is only required for a full run; omit it with --smoke")
    if not args.smoke and not args.confirm_gap_length_mismatch:
        parser.error(
            "Full Part B is blocked until the gap pair length interpretation is recorded in a protocol amendment. "
            "After that amendment, rerun with --confirm-gap-length-mismatch. Use --smoke for code-path testing now."
        )

    run_experiment(smoke=args.smoke, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
