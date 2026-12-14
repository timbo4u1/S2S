"""Evidence Passport schema for 3G.1 (version 3g.1.0).

A passport is the single auditable object for one evidence segment. It
links provenance, six evidence dimensions (with measurement scope and
inheritance metadata), use-case verdicts, and reason codes. No universal
score is produced.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from experiments.cross_embodiment.milestone_3g import spec


def _source_row_fields(sd, s: int, e: int) -> Dict[str, Any]:
    """Original source-row span for parsed window [s, e).

    source_row_index = 0-based ordinal of the record line in the
    original file (every line counted, including dropped ones).
    """
    sri = getattr(sd, "source_row_indices", None)
    if sri is None:
        return {"source_row_index_basis": "unavailable"}
    first = int(sri[s])
    last = int(sri[e - 1])
    return {
        "source_row_index_basis": "source_row_index",
        "source_row_start": first,
        "source_row_end_inclusive": last,
        "source_row_span": last - first + 1,
        "dropped_rows_inside_span": int((last - first + 1) - (e - s)),
        "consecutive_source_rows": bool((last - first + 1) == (e - s)),
    }


def base_passport(segment_id: str, sd, dev: str, s: int, e: int,
                  widx: int) -> Dict[str, Any]:
    cols = spec.DEVICES[dev]
    return {
        "passport_version": spec.SPEC_VERSION,
        "segment_id": segment_id,
        "scope": {
            "dataset": spec.DATASET_ID,
            "participant": sd.subject_id,
            "session": "protocol",
            "device": dev,
            "placement": spec.DEVICE_PLACEMENT[dev],
            "stream": f"{spec.ENGINE_ACCEL_COLS}+{spec.ENGINE_GYRO_COLS}",
            "segment_kind": "window",
        },
        "segment": {
            # row_start/row_end_exclusive are PARSED-array positions
            # (post-filter). They are NOT original source-row
            # references — see source_row_* fields.
            "row_index_basis": "parsed_row_index",
            "row_start": int(s), "row_end_exclusive": int(e),
            "window_index": int(widx), "n_samples": int(e - s),
            "t_start_s": float(sd.timestamps_s[s]),
            "t_end_s": float(sd.timestamps_s[e - 1]),
            **_source_row_fields(sd, s, e),
        },
        "source": {
            "artifact": Path(sd.path).name,
            "artifact_path": sd.path,
            "sha256": sd.sha256,
            "source_id": getattr(sd, "source_id", ""),
            "n_source_rows": getattr(sd, "n_source_rows", None),
            "n_rows_valid": sd.n_rows_valid,
            "n_rows_dropped_malformed": sd.n_rows_dropped_malformed,
        },
        "embodiment": {
            "type": "human_wearable",
            "placement": spec.DEVICE_PLACEMENT[dev],
            "modality": "inertial",
        },
        "modalities": {
            "accel": {"units": "m/s^2", "columns": cols["acc16g"],
                      "provenance": "uci_spec", "used": True},
            "gyro": {"units": "rad/s", "columns": cols["gyro"],
                     "provenance": "uci_spec", "used": True},
            "acc6g": {"units": "m/s^2", "columns": cols["acc6g"],
                      "provenance": "uci_spec", "used": False,
                      "note": "saturates on high-impact activities "
                              "(official spec); retained unassessed"},
            "mag": {"units": "uT", "columns": cols["mag"],
                    "provenance": "uci_spec", "used": False,
                    "note": "no applicable current physics law"},
            "temp": {"units": "degC", "column": cols["temp"],
                     "provenance": "uci_spec", "used": False},
            "orientation": {"columns": cols["orient"],
                            "provenance": "uci_spec", "used": False,
                            "note": "official spec marks orientation "
                                    "invalid for this collection"},
            "hr_session": {"units": "bpm", "rate_hz_approx": 9,
                           "used": False,
                           "note": "session-level stream; not part of "
                                   "per-window IMU assessment"},
        },
        "engine": {
            "module": spec.ENGINE_MODULE,
            "file": spec.ENGINE_FILE,
            "scoring_version": spec.SCORING_VERSION,
            "segment_param": spec.DEVICE_SEGMENT[dev],
        },
        "dimensions": {},
        "use_case_verdicts": {},
        "reason_codes": [],
        "limitations": [],
    }


def dimension(status: str, scope: str, details: Dict[str, Any],
              inherited_from: str = None,
              evidence_refs: List[str] = None) -> Dict[str, Any]:
    return {
        "status": status,
        "measured_at_scope": scope,
        "inherited_from": inherited_from,
        "inheritance_permitted": inherited_from is not None,
        "evidence_refs": evidence_refs or [],
        "details": details,
    }


def to_jsonl(passport: Dict[str, Any]) -> str:
    return json.dumps(passport, sort_keys=True, separators=(",", ":"))
