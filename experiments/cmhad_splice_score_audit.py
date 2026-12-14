#!/usr/bin/env python3
"""Replay the recorded C-MHAD Part B cross-subject splice pairs.

This audit does NOT redraw donors or inject new faults. It reconstructs each
original and spliced window from the exact source/donor identifiers and splice
metadata already recorded in results_cmhad_part_b_pairs.csv, then runs the
frozen PhysicsEngine with a fresh instance for each member of each pair.

Outputs include physical_law_score, per-law PASS/FAIL/NOT_ASSESSED status,
the confidence returned by each law implementation, score/tier transitions,
resolved/new failures, and exact replay checks against the recorded Part B
results. Original C-MHAD files and Part B outputs are read-only.

Run from the repository root:
  python3 experiments/cmhad_splice_score_audit.py --self-test
  python3 experiments/cmhad_splice_score_audit.py --smoke
  python3 experiments/cmhad_splice_score_audit.py

Use --overwrite only after inspecting existing audit outputs. If replay differs
from the archived Part B law statuses or tiers, the default is to stop without
publishing final outputs. --allow-replay-mismatch preserves a diagnostic run
but marks the replay as non-exact in the summary.
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import random
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.cmhad_adapter import (  # noqa: E402
    PART_B_STRIDE,
    WIN,
    load_trial,
    trial_files,
    trial_ids,
)
import s2s_standard_v1_3.s2s_physics_v1_3 as physics_module  # noqa: E402
from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine  # noqa: E402

ENGINE_COMMIT = "25453b3c47780ea502a12d23abaeaff9400e9c64"
BOOTSTRAP_SEED = 20261101
BOOTSTRAP_REPLICATES = 10_000
SEGMENT = "waist"
EXPECTED_SPLICE_PAIRS = 5_299

PART_B_PAIRS = REPO_ROOT / "experiments/results_cmhad_part_b_pairs.csv"
OUTPUT_CSV = REPO_ROOT / "experiments/results_cmhad_splice_score_audit.csv"
OUTPUT_JSON = REPO_ROOT / "experiments/results_cmhad_splice_score_audit_summary.json"

# These are the exact module-level functions called by PhysicsEngine.certify
# for the 14 IMU/optional-sensor law slots. BCG and Joule are NOT_ASSESSED in
# this IMU-only dataset and therefore have no callable confidence value.
FUNCTION_TO_LAW = {
    "check_continuity": "inter_window_continuity",
    "check_newton": "newton_second_law",
    "check_resonance": "resonance_frequency",
    "check_rigid_body": "rigid_body_kinematics",
    "check_jerk": "jerk_bounds",
    "check_imu_consistency": "imu_internal_consistency",
    "check_cross_axis_cohesion": "cross_axis_cohesion",
    "check_pointwise_jerk": "pointwise_jerk",
    "check_spectral_flatness": "spectral_flatness",
    "check_autocorrelation": "temporal_autocorrelation",
    "check_sensor_freeze": "sensor_freeze",
    "check_powerline_interference": "powerline_interference",
    "check_intra_window_splice": "intra_window_splice",
    "check_innovation_kurtosis": "innovation_kurtosis",
}

REQUIRED_PAIR_COLUMNS = {
    "condition", "role", "subject", "trial", "window_index", "sample_start",
    "original_n_samples", "faulted_n_samples", "donor_subject", "donor_trial",
    "donor_window_index", "injection_metadata_json", "original_tier", "faulted_tier",
    "original_law_statuses_json", "faulted_law_statuses_json",
}
TIER_RANK = {"UNVERIFIED": -1, "REJECTED": 0, "BRONZE": 1, "SILVER": 2, "GOLD": 3}


def git_text(*args: str) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    return proc.stdout.strip()


def verify_engine_pin() -> str:
    """Require the engine tree to match the frozen protocol commit exactly."""
    checks = (
        ("diff", "--quiet", ENGINE_COMMIT, "HEAD", "--", "s2s_standard_v1_3"),
        ("diff", "--quiet", "HEAD", "--", "s2s_standard_v1_3"),
        ("diff", "--cached", "--quiet", "HEAD", "--", "s2s_standard_v1_3"),
    )
    for args in checks:
        proc = subprocess.run(["git", *args], cwd=REPO_ROOT)
        if proc.returncode != 0:
            raise RuntimeError(
                "S2S engine package differs from the frozen Part B engine or has "
                "local/staged changes. Refusing splice replay."
            )
    return git_text("rev-parse", "HEAD")


def _json_safe(value: Any) -> Any:
    """Convert NumPy/scientific values to strict JSON-compatible primitives."""
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _json(value: Any) -> str:
    return json.dumps(
        _json_safe(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def parse_subject(value: str) -> int:
    value = value.strip()
    if not value.startswith("S"):
        raise ValueError(f"Expected subject like S01; got {value!r}")
    return int(value[1:])


def parse_trial(value: str) -> int:
    value = value.strip()
    if not value.startswith("T"):
        raise ValueError(f"Expected trial like T01; got {value!r}")
    return int(value[1:])


def load_trials() -> Dict[Tuple[int, int], Dict[str, np.ndarray]]:
    paths = trial_files()
    if len(paths) != 120:
        raise RuntimeError(f"Expected 120 original C-MHAD trials; found {len(paths)}")
    trials: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
    for path in paths:
        key = trial_ids(path)
        if key in trials:
            raise RuntimeError(f"Duplicate trial identifier: {key}")
        tr = load_trial(path)
        ts = np.asarray(tr["ts_ns"], dtype=np.int64)
        accel = np.asarray(tr["accel"], dtype=np.float64)
        gyro = np.asarray(tr["gyro"], dtype=np.float64)
        if len(ts) != len(accel) or len(ts) != len(gyro):
            raise RuntimeError(f"Timestamp/sensor length mismatch in {path}")
        if not np.all(np.diff(ts) > 0):
            raise RuntimeError(f"Non-monotonic timestamps in {path}")
        if not (np.isfinite(accel).all() and np.isfinite(gyro).all()):
            raise RuntimeError(f"Non-finite sensor values in {path}")
        tr["ts_ns"] = ts
        tr["accel"] = accel
        tr["gyro"] = gyro
        tr["gap_at"] = np.asarray(tr["gap_at"], dtype=np.int64)
        trials[key] = tr
    if len({s for s, _ in trials}) != 12:
        raise RuntimeError("Expected 12 distinct C-MHAD subjects")
    return trials


def no_gap_in_span(tr: Dict[str, np.ndarray], start: int, length: int) -> bool:
    end = start + length
    if start < 0 or end > len(tr["ts_ns"]):
        return False
    gap_at = tr["gap_at"]
    return not bool(((gap_at >= start) & (gap_at < end)).any())


def load_splice_rows(path: Path, smoke: bool) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Part B pair CSV not found: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED_PAIR_COLUMNS - fields
        if missing:
            raise RuntimeError(f"Part B CSV is missing required columns: {sorted(missing)}")
        rows = [
            row for row in reader
            if row["condition"] == "splice_other_subject" and row["role"] == "fault"
        ]
    if not rows:
        raise RuntimeError("No splice_other_subject fault rows found in Part B CSV")

    seen = set()
    for row in rows:
        key = (row["subject"], row["trial"], row["window_index"])
        if key in seen:
            raise RuntimeError(f"Duplicate splice source pair in Part B CSV: {key}")
        seen.add(key)

    if not smoke and len(rows) != EXPECTED_SPLICE_PAIRS:
        raise RuntimeError(
            f"Expected {EXPECTED_SPLICE_PAIRS} archived splice pairs, found {len(rows)}. "
            "Check that this is the original full Part B pairs CSV."
        )
    if smoke:
        selected = []
        per_subject = Counter()
        for row in rows:
            subject = row["subject"]
            if per_subject[subject] < 2:
                selected.append(row)
                per_subject[subject] += 1
        rows = selected
        if len(rows) < 2:
            raise RuntimeError("Smoke mode could not select at least two splice pairs")
    return rows


def build_pair_inputs(
    row: Dict[str, str],
    trials: Dict[Tuple[int, int], Dict[str, np.ndarray]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any]]:
    source_subject = parse_subject(row["subject"])
    source_trial = parse_trial(row["trial"])
    donor_subject = parse_subject(row["donor_subject"])
    donor_trial = parse_trial(row["donor_trial"])
    window_index = int(row["window_index"])
    sample_start = int(row["sample_start"])
    donor_window_index = int(row["donor_window_index"])
    original_n = int(row["original_n_samples"])
    faulted_n = int(row["faulted_n_samples"])

    if donor_subject == source_subject:
        raise RuntimeError(f"Recorded splice donor is not another subject: {row}")
    if original_n != WIN or faulted_n != WIN:
        raise RuntimeError(
            f"Splice pair must be 256->256 samples, got {original_n}->{faulted_n}"
        )
    expected_start = window_index * PART_B_STRIDE
    expected_donor_start = donor_window_index * PART_B_STRIDE
    if sample_start != expected_start:
        raise RuntimeError(
            f"Source start mismatch: CSV={sample_start}, expected={expected_start}"
        )

    source_key = (source_subject, source_trial)
    donor_key = (donor_subject, donor_trial)
    if source_key not in trials or donor_key not in trials:
        raise RuntimeError(f"Unknown source/donor trial: {source_key} / {donor_key}")
    source_trial_data = trials[source_key]
    donor_trial_data = trials[donor_key]

    if not no_gap_in_span(source_trial_data, sample_start, WIN):
        raise RuntimeError(f"Recorded splice source contains a natural gap: {row}")
    if not no_gap_in_span(donor_trial_data, expected_donor_start, WIN):
        raise RuntimeError(f"Recorded splice donor contains a natural gap: {row}")

    metadata = json.loads(row["injection_metadata_json"])
    if metadata.get("splice_start_index") != WIN // 2:
        raise RuntimeError(f"Unexpected splice start metadata: {metadata}")
    if metadata.get("splice_end_exclusive") != WIN:
        raise RuntimeError(f"Unexpected splice end metadata: {metadata}")
    if metadata.get("donor_subject") != row["donor_subject"]:
        raise RuntimeError("Donor subject in metadata does not match CSV columns")
    if metadata.get("donor_trial") != row["donor_trial"]:
        raise RuntimeError("Donor trial in metadata does not match CSV columns")
    if int(metadata.get("donor_window_index", -1)) != donor_window_index:
        raise RuntimeError("Donor window index in metadata does not match CSV columns")

    source = {
        "timestamps_ns": source_trial_data["ts_ns"][sample_start:sample_start + WIN].copy(),
        "accel": source_trial_data["accel"][sample_start:sample_start + WIN].copy(),
        "gyro": source_trial_data["gyro"][sample_start:sample_start + WIN].copy(),
    }
    donor_start = expected_donor_start
    donor_accel = donor_trial_data["accel"][donor_start:donor_start + WIN]
    donor_gyro = donor_trial_data["gyro"][donor_start:donor_start + WIN]
    if len(donor_accel) != WIN or len(donor_gyro) != WIN:
        raise RuntimeError(f"Incomplete donor window: {row}")

    # Match Part B apply_fault() exactly: retain source timestamps and first
    # half; replace accelerometer AND gyroscope samples 128:256 from the
    # recorded donor's corresponding second half.
    spliced = {
        "timestamps_ns": source["timestamps_ns"].copy(),
        "accel": source["accel"].copy(),
        "gyro": source["gyro"].copy(),
    }
    spliced["accel"][WIN // 2:] = donor_accel[WIN // 2:]
    spliced["gyro"][WIN // 2:] = donor_gyro[WIN // 2:]

    # Validate exact construction, source/donor IDs and unchanged timebase.
    if not np.array_equal(spliced["timestamps_ns"], source["timestamps_ns"]):
        raise RuntimeError("Splice replay unexpectedly changed source timestamps")
    if not np.array_equal(spliced["accel"][:WIN // 2], source["accel"][:WIN // 2]):
        raise RuntimeError("Splice replay changed the original first-half acceleration")
    if not np.array_equal(spliced["gyro"][:WIN // 2], source["gyro"][:WIN // 2]):
        raise RuntimeError("Splice replay changed the original first-half gyroscope")
    if not np.array_equal(spliced["accel"][WIN // 2:], donor_accel[WIN // 2:]):
        raise RuntimeError("Splice replay did not reproduce donor acceleration samples")
    if not np.array_equal(spliced["gyro"][WIN // 2:], donor_gyro[WIN // 2:]):
        raise RuntimeError("Splice replay did not reproduce donor gyroscope samples")

    pair_info = {
        "source_subject": source_subject,
        "source_trial": source_trial,
        "source_window_index": window_index,
        "source_sample_start": sample_start,
        "donor_subject": donor_subject,
        "donor_trial": donor_trial,
        "donor_window_index": donor_window_index,
        "donor_sample_start": expected_donor_start,
        "source_donor_same_trial": source_key == donor_key,
        "splice_start_index": WIN // 2,
        "splice_end_exclusive": WIN,
    }
    return source, spliced, pair_info


def certify_with_confidences(raw: Dict[str, np.ndarray], session_id: str) -> Dict[str, Any]:
    """Run a fresh engine while capturing each check's actual returned confidence.

    PhysicsEngine.certify() returns law statuses and details but does not
    consistently expose its second tuple element (confidence) in law_details.
    We therefore wrap the module-level check functions temporarily in memory.
    No engine source file is edited. Wrappers are restored even on exceptions.
    """
    captured: Dict[str, Dict[str, Any]] = {}
    originals: Dict[str, Any] = {}

    for function_name, law_name in FUNCTION_TO_LAW.items():
        fn = getattr(physics_module, function_name, None)
        if fn is None or not callable(fn):
            raise RuntimeError(f"Frozen engine function missing: {function_name}")
        originals[function_name] = fn

        def make_wrapper(original_fn, current_law):
            @functools.wraps(original_fn)
            def wrapper(*args, **kwargs):
                returned = original_fn(*args, **kwargs)
                if isinstance(returned, tuple) and len(returned) >= 3:
                    passed, confidence, detail = returned[0], returned[1], returned[2]
                    captured[current_law] = {
                        "passed": passed,
                        "confidence": confidence,
                        "detail": detail if isinstance(detail, dict) else {},
                    }
                return returned
            return wrapper

        setattr(physics_module, function_name, make_wrapper(fn, law_name))

    try:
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
            session_id=session_id,
        )
    finally:
        for function_name, original_fn in originals.items():
            setattr(physics_module, function_name, original_fn)

    statuses = dict(result.get("law_statuses", {}))
    if not statuses:
        raise RuntimeError("Frozen engine returned no law_statuses")

    confidence_map: Dict[str, Optional[float]] = {}
    missing_confidence = []
    for law, status in statuses.items():
        if status in ("PASS", "FAIL"):
            if law not in captured:
                missing_confidence.append(law)
            else:
                confidence_map[law] = float(captured[law]["confidence"])
        else:
            confidence_map[law] = None

    if missing_confidence:
        raise RuntimeError(
            "Could not intercept confidence for assessed laws: " + ", ".join(missing_confidence)
        )

    assessed_confidences = [v for v in confidence_map.values() if v is not None]
    recomputed_score = int(sum(assessed_confidences) / len(assessed_confidences)) if assessed_confidences else 0
    returned_score = int(result.get("physical_law_score", 0))
    if recomputed_score != returned_score:
        raise RuntimeError(
            f"Captured confidence values do not reconstruct engine score: "
            f"captured={recomputed_score}, returned={returned_score}"
        )

    # Keep the engine's own law_details as well as the actual second tuple value.
    details = result.get("law_details", {})
    detail_confidence = {}
    for law, detail in details.items():
        if isinstance(detail, dict):
            detail_confidence[law] = detail.get("confidence", detail.get("conf"))

    return {
        "tier": str(result.get("tier", "UNKNOWN")),
        "assessment_status": str(result.get("assessment_status", "UNKNOWN")),
        "score": returned_score,
        "n_laws_checked": int(result.get("n_laws_checked", len(statuses))),
        "n_laws_assessed": int(result.get("n_laws_assessed", 0)),
        "assessed_coverage": (
            int(result.get("n_laws_assessed", 0)) / int(result.get("n_laws_checked", len(statuses)))
            if int(result.get("n_laws_checked", len(statuses))) else 0.0
        ),
        "statuses": statuses,
        "failed": sorted(result.get("laws_failed", [])),
        "not_assessed": sorted(result.get("laws_not_assessed", [])),
        "confidence": confidence_map,
        "captured_detail": {
            law: captured[law]["detail"] for law in captured
        },
        "engine_law_details": details,
        "detail_embedded_confidence": detail_confidence,
        "errors": sorted(
            law for law, detail in details.items()
            if isinstance(detail, dict) and str(detail.get("skip", "")).startswith("ERROR:")
        ),
    }


def replay_matches_recorded(
    replay: Dict[str, Any],
    recorded_tier: str,
    recorded_statuses: Dict[str, str],
) -> Dict[str, Any]:
    return {
        "tier_match": replay["tier"] == recorded_tier,
        "law_statuses_match": replay["statuses"] == recorded_statuses,
        "recorded_tier": recorded_tier,
        "replayed_tier": replay["tier"],
        "recorded_law_statuses": recorded_statuses,
        "replayed_law_statuses": replay["statuses"],
    }


def summarize_numeric(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p05": None, "p95": None}
    arr = np.asarray(values, dtype=float)
    q = np.percentile(arr, [5, 50, 95])
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "median": float(q[1]),
        "p05": float(q[0]),
        "p95": float(q[2]),
    }


def subject_bootstrap(values_by_subject: Dict[str, List[float]], label: str) -> Dict[str, Any]:
    per_subject = {
        subject: float(np.mean(values))
        for subject, values in sorted(values_by_subject.items()) if values
    }
    rates = list(per_subject.values())
    if not rates:
        return {"metric": label, "eligible_subjects": 0, "equal_weight_subject_mean": None, "ci95": None}
    point = float(np.mean(rates))
    rng = random.Random(BOOTSTRAP_SEED)
    draws = [float(np.mean([rng.choice(rates) for _ in rates])) for _ in range(BOOTSTRAP_REPLICATES)]
    low, high = np.percentile(np.asarray(draws), [2.5, 97.5])
    return {
        "metric": label,
        "eligible_subjects": len(rates),
        "equal_weight_subject_mean": point,
        "subject_bootstrap_95pct_ci": [float(low), float(high)],
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "per_subject": per_subject,
    }


def run_audit(
    smoke: bool = False,
    overwrite: bool = False,
    allow_replay_mismatch: bool = False,
) -> Dict[str, Any]:
    run_head = verify_engine_pin()
    protocol_commit = git_text("log", "-1", "--format=%H", "--", "docs/cmhad_protocol.md")
    source_rows = load_splice_rows(PART_B_PAIRS, smoke=smoke)
    trials = load_trials()

    output_csv = OUTPUT_CSV.with_name(
        OUTPUT_CSV.stem + ("_smoke" if smoke else "") + OUTPUT_CSV.suffix
    )
    output_json = OUTPUT_JSON.with_name(
        OUTPUT_JSON.stem + ("_smoke" if smoke else "") + OUTPUT_JSON.suffix
    )
    existing = [str(p.relative_to(REPO_ROOT)) for p in (output_csv, output_json) if p.exists()]
    if existing and not overwrite:
        raise SystemExit(
            "Refusing to overwrite existing splice audit outputs: " + ", ".join(existing)
            + ". Inspect them first; use --overwrite only for an intentional rerun."
        )

    rows_out: List[Dict[str, Any]] = []
    subject_score_delta: Dict[str, List[float]] = defaultdict(list)
    subject_upgrade: Dict[str, List[float]] = defaultdict(list)
    transition_counts = Counter()
    law_transition_counts = defaultdict(Counter)
    confidence_deltas: Dict[str, List[float]] = defaultdict(list)
    confidence_increase_counts = Counter()
    confidence_decrease_counts = Counter()
    confidence_equal_counts = Counter()
    errors = Counter()
    replay_counts = Counter()
    scores_original: List[float] = []
    scores_spliced: List[float] = []
    score_deltas: List[float] = []
    tier_deltas: List[float] = []
    all_laws = set()
    resolved_pair_count = 0
    new_failure_pair_count = 0
    total_resolved_transitions = 0
    total_new_transitions = 0
    started = datetime.now(timezone.utc)

    for index, source_row in enumerate(source_rows, 1):
        source, spliced, pair_info = build_pair_inputs(source_row, trials)
        subject_label = source_row["subject"]
        session_id = f"{subject_label}_{source_row['trial']}"
        original = certify_with_confidences(source, session_id)
        faulted = certify_with_confidences(spliced, session_id)

        recorded_original_statuses = json.loads(source_row["original_law_statuses_json"])
        recorded_faulted_statuses = json.loads(source_row["faulted_law_statuses_json"])
        orig_match = replay_matches_recorded(
            original, source_row["original_tier"], recorded_original_statuses
        )
        fault_match = replay_matches_recorded(
            faulted, source_row["faulted_tier"], recorded_faulted_statuses
        )
        replay_counts["original_tier_match"] += int(orig_match["tier_match"])
        replay_counts["original_law_status_match"] += int(orig_match["law_statuses_match"])
        replay_counts["spliced_tier_match"] += int(fault_match["tier_match"])
        replay_counts["spliced_law_status_match"] += int(fault_match["law_statuses_match"])

        old_status = original["statuses"]
        new_status = faulted["statuses"]
        if set(old_status) != set(new_status):
            raise RuntimeError(f"Law-status key mismatch on replay for pair {index}")
        laws = sorted(old_status)
        all_laws.update(laws)

        resolved = [law for law in laws if old_status[law] == "FAIL" and new_status[law] == "PASS"]
        newly_failed = [law for law in laws if old_status[law] == "PASS" and new_status[law] == "FAIL"]
        if resolved:
            resolved_pair_count += 1
        if newly_failed:
            new_failure_pair_count += 1
        total_resolved_transitions += len(resolved)
        total_new_transitions += len(newly_failed)

        law_delta = {}
        for law in laws:
            old = old_status[law]
            new = new_status[law]
            law_transition_counts[law][f"{old}_to_{new}"] += 1
            old_conf = original["confidence"].get(law)
            new_conf = faulted["confidence"].get(law)
            if old_conf is not None and new_conf is not None:
                delta = float(new_conf - old_conf)
                law_delta[law] = delta
                confidence_deltas[law].append(delta)
                if delta > 0:
                    confidence_increase_counts[law] += 1
                elif delta < 0:
                    confidence_decrease_counts[law] += 1
                else:
                    confidence_equal_counts[law] += 1
            else:
                law_delta[law] = None

        score_delta = float(faulted["score"] - original["score"])
        old_tier_rank = TIER_RANK.get(original["tier"], -99)
        new_tier_rank = TIER_RANK.get(faulted["tier"], -99)
        tier_delta = new_tier_rank - old_tier_rank
        transition = f"{original['tier']}_to_{faulted['tier']}"
        transition_counts[transition] += 1
        scores_original.append(float(original["score"]))
        scores_spliced.append(float(faulted["score"]))
        score_deltas.append(score_delta)
        tier_deltas.append(float(tier_delta))
        subject_score_delta[subject_label].append(score_delta)
        subject_upgrade[subject_label].append(float(tier_delta > 0))

        errors.update({f"original:{x}" for x in original["errors"]})
        errors.update({f"spliced:{x}" for x in faulted["errors"]})

        rows_out.append({
            "condition": "splice_other_subject",
            "subject": source_row["subject"],
            "trial": source_row["trial"],
            "window_index": int(source_row["window_index"]),
            "sample_start": int(source_row["sample_start"]),
            "donor_subject": source_row["donor_subject"],
            "donor_trial": source_row["donor_trial"],
            "donor_window_index": int(source_row["donor_window_index"]),
            "splice_start_index": pair_info["splice_start_index"],
            "splice_end_exclusive": pair_info["splice_end_exclusive"],
            "original_tier_recorded": source_row["original_tier"],
            "original_tier_replayed": original["tier"],
            "spliced_tier_recorded": source_row["faulted_tier"],
            "spliced_tier_replayed": faulted["tier"],
            "original_score": original["score"],
            "spliced_score": faulted["score"],
            "score_delta_spliced_minus_original": score_delta,
            "original_n_laws_assessed": original["n_laws_assessed"],
            "spliced_n_laws_assessed": faulted["n_laws_assessed"],
            "original_assessed_coverage": original["assessed_coverage"],
            "spliced_assessed_coverage": faulted["assessed_coverage"],
            "tier_rank_delta": tier_delta,
            "resolved_failures_json": _json(resolved),
            "new_failures_json": _json(newly_failed),
            "law_status_transitions_json": _json({
                law: f"{old_status[law]}_to_{new_status[law]}" for law in laws
            }),
            "law_confidence_original_json": _json(original["confidence"]),
            "law_confidence_spliced_json": _json(faulted["confidence"]),
            "law_confidence_delta_json": _json(law_delta),
            "original_law_statuses_json": _json(original["statuses"]),
            "spliced_law_statuses_json": _json(faulted["statuses"]),
            "original_law_details_json": _json(original["engine_law_details"]),
            "spliced_law_details_json": _json(faulted["engine_law_details"]),
            "original_replay_tier_match": int(orig_match["tier_match"]),
            "original_replay_law_status_match": int(orig_match["law_statuses_match"]),
            "spliced_replay_tier_match": int(fault_match["tier_match"]),
            "spliced_replay_law_status_match": int(fault_match["law_statuses_match"]),
            "original_engine_errors_json": _json(original["errors"]),
            "spliced_engine_errors_json": _json(faulted["errors"]),
        })

        if index % 250 == 0:
            print(f"  replayed {index}/{len(source_rows)} splice pairs", flush=True)

    total = len(rows_out)
    replay_exact = all(
        replay_counts[k] == total
        for k in (
            "original_tier_match", "original_law_status_match",
            "spliced_tier_match", "spliced_law_status_match",
        )
    )
    if not replay_exact and not allow_replay_mismatch:
        raise RuntimeError(
            "Replay did not exactly reproduce the recorded Part B tiers/law statuses. "
            f"Counts={dict(replay_counts)} of {total}. No final files were written. "
            "Inspect engine/environment/input provenance; use --allow-replay-mismatch "
            "only to produce a clearly marked diagnostic report."
        )

    ended = datetime.now(timezone.utc)
    summary = {
        "experiment": "C-MHAD recorded splice-pair score/confidence replay audit",
        "run_timestamp_utc": started.isoformat(),
        "completed_timestamp_utc": ended.isoformat(),
        "repository_head": run_head,
        "protocol_commit": protocol_commit,
        "frozen_engine_commit": ENGINE_COMMIT,
        "part_b_pairs_csv": str(PART_B_PAIRS.relative_to(REPO_ROOT)),
        "part_b_splice_pairs_replayed": total,
        "smoke_mode": smoke,
        "segment": SEGMENT,
        "window_samples": WIN,
        "part_b_stride_samples": PART_B_STRIDE,
        "reconstruction": (
            "Exact recorded Part B source/donor identifiers and splice metadata; "
            "source timestamps retained; source first half retained; donor second "
            "half replaces both accelerometer and gyroscope samples 128:256."
        ),
        "confidence_capture": (
            "Captured the second element of each frozen engine law-check return tuple "
            "by temporary in-memory wrappers around module-level check functions. "
            "No engine source was modified. NOT_ASSESSED laws have null confidence."
        ),
        "replay_exactly_matches_part_b": replay_exact,
        "replay_match_counts": dict(replay_counts),
        "score_reconciliation": (
            "For each certification, int(mean(captured confidence over assessed laws)) "
            "was verified equal to physical_law_score."
        ),
        "score_original": summarize_numeric(scores_original),
        "score_spliced": summarize_numeric(scores_spliced),
        "score_delta_spliced_minus_original": summarize_numeric(score_deltas),
        "score_delta_equal_weight_subject_bootstrap": subject_bootstrap(
            subject_score_delta, "mean per-subject score delta"
        ),
        "tier_rank_delta_equal_weight_subject_bootstrap": subject_bootstrap(
            subject_upgrade, "per-subject tier-upgrade proportion"
        ),
        "tier_transition_counts": dict(sorted(transition_counts.items())),
        "tier_transition_summary": {
            "upgrades": sum(v for k, v in transition_counts.items() if TIER_RANK.get(k.split("_to_")[-1], -99) > TIER_RANK.get(k.split("_to_")[0], -99)),
            "unchanged": sum(v for k, v in transition_counts.items() if k.split("_to_")[0] == k.split("_to_")[-1]),
            "downgrades": sum(v for k, v in transition_counts.items() if TIER_RANK.get(k.split("_to_")[-1], -99) < TIER_RANK.get(k.split("_to_")[0], -99)),
        },
        "pairs_with_at_least_one_resolved_failure": resolved_pair_count,
        "total_resolved_fail_transitions": total_resolved_transitions,
        "pairs_with_at_least_one_new_failure": new_failure_pair_count,
        "total_new_fail_transitions": total_new_transitions,
        "law_status_transition_counts": {
            law: dict(sorted(counts.items())) for law, counts in sorted(law_transition_counts.items())
        },
        "law_confidence_delta_summary": {
            law: {
                **summarize_numeric(values),
                "increased_pairs": int(confidence_increase_counts[law]),
                "decreased_pairs": int(confidence_decrease_counts[law]),
                "unchanged_pairs": int(confidence_equal_counts[law]),
            }
            for law, values in sorted(confidence_deltas.items())
        },
        "engine_error_counts": dict(sorted(errors.items())),
        "notes": [
            "This is a deterministic replay/audit of the already-recorded splice pairs, not a new donor draw or a new fault experiment.",
            "Original and spliced sensor arrays are reconstructed in memory; raw C-MHAD trial files and Part B outputs are read-only.",
            "A fresh PhysicsEngine instance is used for each original and spliced certification.",
            "Confidence values are captured from the actual second return value of each law function; embedded detail confidence is not assumed complete.",
            "The score reconciliation check confirms the captured confidence values reconstruct the engine's integer physical_law_score.",
            "Overlapping Part B windows are correlated; subject-level bootstrap summaries are provided for aggregate score/tier changes.",
            "The splice protocol's donor/second-half construction and existing Part B protocol-commit qualification remain unchanged.",
        ],
        "outputs": {
            "pairs_csv": str(output_csv.relative_to(REPO_ROOT)),
            "summary_json": str(output_json.relative_to(REPO_ROOT)),
        },
    }

    # Write to temporary siblings then atomically publish both outputs.
    temp_csv = output_csv.with_name(output_csv.name + ".tmp")
    temp_json = output_json.with_name(output_json.name + ".tmp")
    if temp_csv.exists() or temp_json.exists():
        raise RuntimeError("Temporary audit output already exists; inspect it before rerunning")
    try:
        with temp_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            writer.writeheader()
            writer.writerows(rows_out)
            f.flush()
        with temp_json.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
        temp_csv.replace(output_csv)
        temp_json.replace(output_json)
    except Exception:
        print(
            "Audit output publication failed. Temporary .tmp files, if present, "
            "were retained for inspection.", file=sys.stderr,
        )
        raise

    print("C-MHAD splice score audit completed.")
    print(f"pairs_replayed={total}")
    print(f"replay_exact={replay_exact}")
    print(f"replay_match_counts={json.dumps(dict(replay_counts), sort_keys=True)}")
    print(f"score_delta={json.dumps(summary['score_delta_spliced_minus_original'], sort_keys=True)}")
    print(f"tier_transitions={json.dumps(summary['tier_transition_summary'], sort_keys=True)}")
    print(f"resolved_pairs={resolved_pair_count} new_failure_pairs={new_failure_pair_count}")
    print("outputs:")
    print(f"  {output_csv.relative_to(REPO_ROOT)}")
    print(f"  {output_json.relative_to(REPO_ROOT)}")
    return summary


def run_self_test() -> None:
    """Check capture wrappers and confidence-to-score reconciliation on a toy signal."""
    n = WIN
    t = np.arange(n, dtype=float)
    ts = (np.arange(n, dtype=np.int64) * 20_000_000)
    accel = np.column_stack((
        0.7 * np.sin(t * 0.11),
        0.6 * np.cos(t * 0.083),
        10.8 + 0.4 * np.sin(t * 0.047),
    ))
    gyro = np.column_stack((
        0.35 * np.sin(t * 0.09),
        0.25 * np.cos(t * 0.061),
        0.2 * np.sin(t * 0.037),
    ))
    raw = {"timestamps_ns": ts, "accel": accel, "gyro": gyro}
    result = certify_with_confidences(raw, "SYNTHETIC_SELF_TEST")
    assert result["n_laws_assessed"] == len([x for x in result["confidence"].values() if x is not None])
    assert int(sum(x for x in result["confidence"].values() if x is not None) / result["n_laws_assessed"]) == result["score"]
    assert result["tier"] in {"GOLD", "SILVER", "BRONZE", "REJECTED", "UNVERIFIED"}

    # Verify replay splice construction uses source time and both donor sensor halves.
    source = {"timestamps_ns": ts.copy(), "accel": accel.copy(), "gyro": gyro.copy()}
    donor_accel = accel * 1.7
    donor_gyro = gyro * 1.9
    spliced = {
        "timestamps_ns": source["timestamps_ns"].copy(),
        "accel": source["accel"].copy(),
        "gyro": source["gyro"].copy(),
    }
    spliced["accel"][WIN // 2:] = donor_accel[WIN // 2:]
    spliced["gyro"][WIN // 2:] = donor_gyro[WIN // 2:]
    assert np.array_equal(spliced["timestamps_ns"], source["timestamps_ns"])
    assert np.array_equal(spliced["accel"][:WIN // 2], source["accel"][:WIN // 2])
    assert np.array_equal(spliced["gyro"][:WIN // 2], source["gyro"][:WIN // 2])
    assert np.array_equal(spliced["accel"][WIN // 2:], donor_accel[WIN // 2:])
    assert np.array_equal(spliced["gyro"][WIN // 2:], donor_gyro[WIN // 2:])
    print("Splice score audit self-test passed: confidence capture, score reconstruction, splice replay invariants.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run synthetic code-path checks only")
    parser.add_argument("--smoke", action="store_true", help="replay at most two recorded splice pairs per subject; writes _smoke outputs")
    parser.add_argument("--overwrite", action="store_true", help="replace existing audit outputs after inspection")
    parser.add_argument("--allow-replay-mismatch", action="store_true", help="write a marked diagnostic report if replay does not match Part B")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    run_audit(
        smoke=args.smoke,
        overwrite=args.overwrite,
        allow_replay_mismatch=args.allow_replay_mismatch,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
