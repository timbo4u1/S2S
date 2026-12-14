"""
column_detect_v1_4_4.py — versioned adapter for detector revision 6B.7.

Drop-in successor to adapters/column_detect.py (6B.1, frozen). The
unit contract is unchanged: authoritative metadata is normalized at
the adapter boundary, conversion happens exactly once, unsupported
or missing units fail closed, and no magnitude-based inference is
performed.

Changes vs 6B.1 adapter:

  * engine_version "v1.4.4" selects PhysicsEngineV144 (6b.5);
  * "v1.4.3" remains selectable for the frozen 6B.5 candidate; "v1.4.2"/"v1.4.1" remain selectable for frozen-baseline comparison.
    "v1.3" and "v1.4" remain available for explicit comparison.
  * Conflicting unit declarations are now detected: when an explicit
    caller unit AND all three axis headers resolve to a consistent
    but DIFFERENT canonical unit, certification fails closed with
    status "conflicting_unit_declarations" instead of silently
    trusting the argument. Previously the explicit argument won
    without any conflict check (C5 adversarial gap).

Everything else — delimiter sniffing, header detection, column
detection, timestamp handling, windowing, gyro availability — is
identical to the 6B.1 adapter.
"""
from __future__ import annotations

import numpy as np
from typing import Dict, List

try:
    from . import column_detect as _cd
except ImportError:
    import column_detect as _cd

# Re-export the detection helpers so callers can use one module.
detect_columns = _cd.detect_columns
detect_from_file = _cd.detect_from_file
_unit_from_header = _cd._unit_from_header
_resolve_unit = _cd._resolve_unit
_canonical_unit = _cd._canonical_unit
_resolve_delimiter = _cd._resolve_delimiter
_numpy_delimiter = _cd._numpy_delimiter
_has_header_row = _cd._has_header_row
_UNIT_SCALES = _cd._UNIT_SCALES


def _header_canonical_unit(header_names, columns, sensor):
    """Canonical unit implied by all-three axis headers, or None."""
    if (not header_names
            or not all(0 <= c < len(header_names) for c in columns)):
        return None
    units = [_unit_from_header(header_names[c], sensor) for c in columns]
    if all(u is not None for u in units) and len(set(units)) == 1:
        return units[0]
    return None


def certify_file(filepath: str, segment: str = "forearm",
                 delimiter: str = None, max_windows: int = 100,
                 accel_unit: str = None, gyro_unit: str = None,
                 accel_columns: List[int] = None,
                 gyro_columns: List[int] = None,
                 engine_version: str = "v1.4.4") -> dict:
    """
    Certify any sensor file with zero configuration.

    Identical contract to column_detect.certify_file with detector
    revision 6B.2 engine selection and unit-conflict detection.
    """
    import sys
    sys.path.insert(0, ".")
    if engine_version == "v1.4.4":
        from s2s_standard_v1_3.s2s_physics_v1_4_4 import PhysicsEngineV144
        _engine_cls = PhysicsEngineV144
    elif engine_version == "v1.4.3":
        from s2s_standard_v1_3.s2s_physics_v1_4_3 import PhysicsEngineV143
        _engine_cls = PhysicsEngineV143
    elif engine_version == "v1.4.2":
        from s2s_standard_v1_3.s2s_physics_v1_4_2 import PhysicsEngineV142
        _engine_cls = PhysicsEngineV142
    elif engine_version == "v1.4.1":
        from s2s_standard_v1_3.s2s_physics_v1_4_1 import PhysicsEngineV141
        _engine_cls = PhysicsEngineV141
    elif engine_version == "v1.4":
        from s2s_standard_v1_3.s2s_physics_v1_4 import PhysicsEngineV14
        _engine_cls = PhysicsEngineV14
    elif engine_version == "v1.3":
        from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine
        _engine_cls = PhysicsEngine
    else:
        return {
            "error": "Unsupported engine_version: {}".format(
                engine_version),
            "tier": "N/A",
        }

    # Resolve delimiter ONCE for consistent use across detection,
    # header parsing, data loading, and certification.
    _delim, _delim_err = _resolve_delimiter(filepath, delimiter)
    if _delim_err:
        return {
            "error": _delim_err,
            "tier": "N/A",
        }

    np_delim = _numpy_delimiter(_delim)

    # Pass resolved delimiter to detection so both use the same value.
    detection = detect_from_file(filepath, _delim)

    # Detect if first row is a header using numeric-aware detection
    # This ensures both detect_from_file and certify_file make identical decisions
    _has_header = _has_header_row(filepath, _delim)
    skip = 1 if _has_header else 0

    # Read column labels only when the file actually has a header.
    header_names = []
    if _has_header:
        # Re-read first line for header names
        with open(filepath) as _f:
            _first = _f.readline().strip()
        if _delim == " ":
            header_names = _first.split()
        elif isinstance(_delim, str) and len(_delim) == 1:
            import csv
            header_names = next(csv.reader([_first], delimiter=_delim))
        else:
            header_names = _first.split(str(_delim))

        header_names = [
            str(name).strip().strip('"').strip("'")
            for name in header_names
        ]

    # Streaming chunk reader — works on files of any size, low RAM usage
    # Reads chunk_size rows at a time instead of loading entire file
    chunk_size = max_windows * 256  # 256 samples per window
    data = np.genfromtxt(filepath,
                         delimiter=np_delim,
                         skip_header=skip,
                         max_rows=chunk_size,
                         ndmin=2)

    def _validate_columns(columns, label, allow_empty=False,
                          require_three=True):
        if not isinstance(columns, (list, tuple)):
            raise ValueError(
                "{}_columns must be a list or tuple".format(label)
            )

        if not columns and allow_empty:
            return []

        if require_three and len(columns) != 3:
            raise ValueError(
                "{} requires exactly three distinct axis columns".format(
                    label.capitalize()
                )
            )

        normalized = []

        for column in columns:
            if (
                isinstance(column, (bool, np.bool_))
                or not isinstance(column, (int, np.integer))
            ):
                raise ValueError(
                    "{} column indices must be integers".format(label)
                )

            column = int(column)

            if column < 0 or column >= data.shape[1]:
                raise ValueError(
                    "{} column index {} is outside the data width {}".format(
                        label, column, data.shape[1]
                    )
                )

            if column in normalized:
                raise ValueError(
                    "{} column indices must be distinct".format(label)
                )

            normalized.append(column)

        return normalized

    try:
        if accel_columns is None:
            detected_accel = list(detection.get("accel", []))

            if not detected_accel:
                return {
                    "error": "No accelerometer columns detected",
                    "detected": detection,
                    "tier": "N/A",
                }

            if len(detected_accel) != 3:
                return {
                    "error": (
                        "Auto-detection found {} accelerometer column(s). "
                        "Provide accel_columns=[x_column, y_column, "
                        "z_column] explicitly."
                    ).format(len(detected_accel)),
                    "detected": detection,
                    "tier": "N/A",
                }

            acc_cols = _validate_columns(
                detected_accel, "accel"
            )
        else:
            acc_cols = _validate_columns(
                accel_columns, "accel"
            )

        if gyro_columns is None:
            # Use automatic gyro detection only as a candidate.
            # An incomplete or ambiguous set remains unit_unknown.
            detected_gyro = list(detection.get("gyro", []))
            gyro_cols = _validate_columns(
                detected_gyro,
                "gyro",
                allow_empty=True,
                require_three=False,
            )
        else:
            gyro_cols = _validate_columns(
                gyro_columns,
                "gyro",
                allow_empty=True,
            )

    except ValueError as exc:
        return {
            "error": str(exc),
            "detected": detection,
            "tier": "N/A",
        }

    # Reject cross-sensor column overlap: a source column cannot be
    # assigned to both accelerometer and gyroscope axes.
    overlap = sorted(set(acc_cols) & set(gyro_cols))
    if overlap:
        return {
            "error": (
                "Accelerometer and gyroscope columns overlap: "
                f"{overlap}"
            ),
            "detected": detection,
            "tier": "N/A",
        }

    # Keep the original row sequence. Never remove acceleration rows
    # because a separate gyro channel is missing.
    acc_raw = np.asarray(data[:, acc_cols], dtype=float)
    accel_valid_rows = np.isfinite(acc_raw).all(axis=1)

    if not np.any(accel_valid_rows):
        return {
            "error": "No complete accelerometer rows found",
            "detected": detection,
            "tier": "N/A",
        }

    unit_metadata = {
        "accel": _resolve_unit(
            accel_unit, header_names, acc_cols, "accel"
        ),
        "gyro": _resolve_unit(
            gyro_unit, header_names, gyro_cols, "gyro"
        ),
    }

    # 6B.2 (C5): detect conflicting authoritative declarations. When
    # an explicit caller unit AND all three axis headers resolve to
    # a consistent but DIFFERENT canonical unit, the declarations
    # contradict each other — fail closed rather than silently
    # trusting either source.
    conflicts = {}
    for sensor, cols, explicit in (
        ("accel", acc_cols, accel_unit),
        ("gyro", gyro_cols, gyro_unit),
    ):
        if explicit is None or not cols:
            continue
        meta = unit_metadata[sensor]
        if meta["status"] != "explicit":
            continue
        header_unit = _header_canonical_unit(header_names, cols, sensor)
        if header_unit is not None and header_unit != meta["unit"]:
            conflicts[sensor] = {
                "explicit_unit": meta["original_unit"],
                "header_unit": header_unit,
            }
    if conflicts:
        for sensor, info in conflicts.items():
            unit_metadata[sensor]["status"] = "conflicting_unit_declarations"
            unit_metadata[sensor]["conflict"] = info
        return {
            "error": (
                "Conflicting unit declarations for: "
                + ", ".join(sorted(conflicts))
            ),
            "detected": detection,
            "tier": "N/A",
            "unit_metadata": unit_metadata,
        }

    invalid_explicit = [
        name for name, metadata in unit_metadata.items()
        if metadata["status"] == "invalid_explicit"
    ]
    if invalid_explicit:
        return {
            "error": (
                "Unsupported explicit unit for: "
                + ", ".join(invalid_explicit)
            ),
            "detected": detection,
            "tier": "N/A",
            "unit_metadata": unit_metadata,
        }

    accel_metadata = unit_metadata["accel"]
    if accel_metadata["status"] not in (
        "explicit", "inferred_from_header"
    ):
        return {
            "error": (
                "Accelerometer unit unknown. Pass accel_unit='m/s2', "
                "'g', or 'milli-g', or provide the same recognized unit "
                "in all three selected acceleration column headers."
            ),
            "detected": detection,
            "tier": "N/A",
            "unit_metadata": unit_metadata,
        }

    # Convert acceleration only after its unit has been established.
    # Exactly one conversion is applied to the source data.
    acc = acc_raw * accel_metadata["scale_to_si"]

    # Unknown gyro units are not converted or passed to the physics engine.
    # Acceleration-only assessment remains possible.
    gyro = None
    gyro_metadata = unit_metadata["gyro"]

    if (
        len(gyro_cols) == 3
        and gyro_metadata["status"] in (
            "explicit", "inferred_from_header"
        )
    ):
        gyro_raw = np.asarray(data[:, gyro_cols], dtype=float)
        gyro = gyro_raw * gyro_metadata["scale_to_si"]

    engine = _engine_cls()
    window = 256
    step   = 256

    # Detect timestamp units from adjacent source rows.
    # Preserve the source clock; do not reset it to zero.
    ts_candidates = [
        v[0] for v in detection.get("_votes", [])
        if "timestamp" in v[1]
    ]
    ts_col = min(ts_candidates) if ts_candidates else None

    timestamp_scale = None
    timestamp_source = "synthesized_row_index"
    timestamp_unit = "synthesized"
    hz = 30.0

    if ts_col is not None:
        ts_sample = np.asarray(data[:500, ts_col], dtype=float)

        if len(ts_sample) >= 3:
            adjacent_valid = (
                np.isfinite(ts_sample[:-1]) &
                np.isfinite(ts_sample[1:])
            )
            diffs = np.diff(ts_sample)[adjacent_valid]
            positive_diffs = diffs[diffs > 0]

            if len(positive_diffs):
                med_diff = float(np.median(positive_diffs))

                if med_diff > 1e6:
                    timestamp_scale = 1.0
                    timestamp_unit = "nanoseconds"
                    hz = 1e9 / med_diff
                elif med_diff > 1000:
                    timestamp_scale = 1e3
                    timestamp_unit = "microseconds"
                    hz = 1e6 / med_diff
                elif med_diff > 1:
                    timestamp_scale = 1e6
                    timestamp_unit = "milliseconds"
                    hz = 1e3 / med_diff
                else:
                    timestamp_scale = 1e9
                    timestamp_unit = "seconds"
                    hz = 1.0 / med_diff

                timestamp_source = "source_column"

    hz = max(1.0, min(round(hz, 1), 10000.0))

    tiers = []
    scores = []
    skipped_invalid_accel = 0
    skipped_invalid_timestamps = 0
    gyro_window_counts = {
        "complete": 0,
        "partial": 0,
        "absent": 0,
        "invalid": 0,
        "unit_unknown": 0,
    }

    # +1 includes a final window when the input contains exactly
    # window samples remaining.
    n_starts = min(len(data) - window + 1, max_windows * step)

    for start in range(0, max(0, n_starts), step):
        end = start + window

        chunk_a_raw = acc[start:end]
        if len(chunk_a_raw) != window or not np.isfinite(chunk_a_raw).all():
            # Do not compress the stream by deleting invalid accel rows.
            skipped_invalid_accel += 1
            continue

        chunk_a = chunk_a_raw.tolist()

        if timestamp_source == "source_column":
            source_ts = np.asarray(data[start:end, ts_col], dtype=float)

            if not np.isfinite(source_ts).all():
                skipped_invalid_timestamps += 1
                continue

            timestamps_ns = np.rint(
                source_ts * timestamp_scale
            ).astype(np.int64).tolist()
        else:
            timestamps_ns = np.rint(
                np.arange(start, end, dtype=float) * (1e9 / hz)
            ).astype(np.int64).tolist()

        imu_raw = {
            "timestamps_ns": timestamps_ns,
            "accel": chunk_a,
        }

        gyro_samples_present = 0
        gyro_availability = "absent"

        if gyro_metadata["status"] == "unit_unknown":
            # Sensor columns exist, but their physical unit is unverified.
            gyro_availability = "unit_unknown"

        elif gyro is not None:
            chunk_g_raw = gyro[start:end]
            gyro_valid = np.isfinite(chunk_g_raw).all(axis=1)
            gyro_samples_present = int(gyro_valid.sum())

            if gyro_samples_present == window:
                imu_raw["gyro"] = chunk_g_raw.tolist()
                gyro_availability = "complete"
            elif gyro_samples_present > 0:
                # Omit the entire gyro stream for this window. Do not
                # fabricate values or pass a shortened, misaligned stream.
                gyro_availability = "partial"
            else:
                # Gyro columns exist with known units, but no valid samples.
                # This is distinct from 'absent' (no gyro columns at all).
                gyro_availability = "invalid"

        cert = engine.certify(imu_raw, segment=segment)

        cert["_gyro_availability"] = gyro_availability
        cert["_gyro_samples_present"] = gyro_samples_present
        cert["_gyro_samples_expected"] = window

        gyro_window_counts[gyro_availability] += 1
        tiers.append(cert["tier"])
        scores.append(cert["physical_law_score"])

    if not tiers:
        return {
            "error": "No windows processed",
            "tier": "N/A",
            "unit_metadata": unit_metadata,
        }

    from collections import Counter
    counts = Counter(tiers)
    certified = counts["GOLD"] + counts["SILVER"] + counts["BRONZE"]
    pass_rate = certified / len(tiers)

    # Overall tier by majority
    if counts["GOLD"] > len(tiers) * 0.5:
        summary = "GOLD"
    elif counts["REJECTED"] > len(tiers) * 0.3:
        summary = "REJECTED"
    elif pass_rate > 0.7:
        summary = "SILVER"
    else:
        summary = "BRONZE"

    return {
        "tier":             summary,
        "pass_rate":        round(pass_rate, 3),
        "mean_score":       round(sum(scores)/len(scores), 1),
        "total_windows":    len(tiers),
        "certified":        certified,
        "rejected":         counts["REJECTED"],
        "tier_counts":      dict(counts),
        "detected_columns": {
            "accel":      acc_cols,
            "gyro":       gyro_cols,
            "confidence": detection["confidence"]
        },
        "unit_metadata": unit_metadata,
        "detected_hz":      hz,
        "segment":          segment,
        "gyro_window_availability": gyro_window_counts,
        "windows_skipped_invalid_accel": skipped_invalid_accel,
        "gyro_columns_usable": gyro is not None,
        "timestamp_source": timestamp_source,
        "timestamp_unit": timestamp_unit,
        "timestamp_column": ts_col,
        "windows_skipped_invalid_timestamps": skipped_invalid_timestamps,
        "engine_version":    engine_version,
    }
