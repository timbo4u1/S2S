"""Evidence Passport builder for RealWorld HAR streams (7A.3).

Same schema as milestone_3g/passport.py (3g.1.0 lineage) with
dataset-specific scope/modalities. One passport = one
(subject, activity-session, position, window) stream segment.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from experiments.cross_embodiment.milestone_realworld import (
    realworld, spec_rw as spec)


def _source_row_fields(sd: realworld.StreamData, s: int,
                       e: int) -> Dict[str, Any]:
    info = realworld.window_source_rows(sd, s, e)
    if info.get("basis") != "source_row_index":
        return {"source_row_index_basis": "unavailable"}
    return {
        "source_row_index_basis": "source_row_index",
        "source_row_start": info["source_row_start"],
        "source_row_end_inclusive": info["source_row_end_inclusive"],
        "source_row_span": info["source_row_span"],
        "dropped_rows_inside_span":
            info["dropped_rows_inside_span"],
        "consecutive_source_rows":
            info["consecutive_source_rows"],
    }


def base_passport(sd: realworld.StreamData, s: int, e: int,
                  widx: int) -> Dict[str, Any]:
    dev = sd.device
    sid = (f"{spec.DATASET_ID}:{sd.subject_id}:{dev}:"
           f"w{widx:05d}")
    return {
        "passport_version": spec.SPEC_VERSION,
        "segment_id": sid,
        "scope": {
            "dataset": spec.DATASET_ID,
            "participant": sd.subject_id,
            "session": sd.session,
            "device": dev,
            "placement": spec.DEVICE_PLACEMENT[dev],
            "stream": f"{spec.ENGINE_ACCEL_COLS}+"
                      f"{spec.ENGINE_GYRO_COLS}",
            "segment_kind": "window",
            "source_zip": sd.zip_artifact,
            "source_zip_member": sd.zip_member,
        },
        "segment": {
            "row_index_basis": "parsed_row_index",
            "row_start": int(s), "row_end_exclusive": int(e),
            "window_index": int(widx), "n_samples": int(e - s),
            "t_start_s": float(sd.timestamps_s[s]),
            "t_end_s": float(sd.timestamps_s[e - 1]),
            **_source_row_fields(sd, s, e),
        },
        "source": {
            "artifact": sd.artifact,
            "artifact_path": sd.path,
            "sha256": sd.sha256,
            "source_id": sd.source_id,
            "n_source_rows": sd.n_source_rows,
            "n_rows_valid": sd.n_rows_valid,
            "n_rows_dropped_malformed":
                sd.n_rows_dropped_malformed,
            "container": {"zip_artifact": sd.zip_artifact,
                          "zip_member": sd.zip_member},
        },
        "embodiment": {
            "type": "human_wearable",
            "placement": spec.DEVICE_PLACEMENT[dev],
            "modality": "inertial",
        },
        "modalities": {
            "accel": {"units": "m/s^2",
                      "columns": ["attr_x", "attr_y", "attr_z"],
                      "provenance": "dataset_csv_as_recorded",
                      "used": True},
            "gyro": {"units": "as_recorded_unverified",
                     "columns": ["attr_x", "attr_y", "attr_z"],
                     "provenance": "dataset_csv_as_recorded",
                     "used": True,
                     "note": "gyro units not documented by dataset "
                             "authors; values used as recorded"},
            "not_acquired_for_this_stream": [
                "mag", "light", "gps", "sound", "video"],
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
              evidence_refs=None) -> Dict[str, Any]:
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
