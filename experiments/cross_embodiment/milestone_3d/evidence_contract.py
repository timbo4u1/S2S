"""Milestone 3D.1 generic normalized robot evidence contract.

Dataset-agnostic contract. Adapters translate source data into this structure;
the diagnostic engine consumes only this contract.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

CONTRACT_VERSION = "1.3.0"
ASSESSMENT_VERSION = "3d.1.3"

REQUIRED_EVIDENCE_KEYS = {
    "contract_version", "episode_id", "available", "acquisition_state", "n_steps",
    "source", "observations", "commands", "controller_info", "action_eligibility",
    "timestamp_domains", "camera_clock_domains", "clock_domains", "field_semantics",
    "field_descriptors", "relationships", "modality_availability",
}
ACQUISITION_STATES = {"AVAILABLE", "PARTIAL", "RAW_UNAVAILABLE"}
SECTION_KEYS = ("observations", "commands", "controller_info", "action_eligibility")
DESCRIPTOR_REQUIRED = {"role", "required", "units", "semantics", "source"}
DESCRIPTOR_OPTIONAL = {"expected_tail", "expected_shape", "sample_aligned", "coordinate_frame", "specification_source", "source_path", "kind"}
RELATIONSHIP_SEQUENCE_REQUIRED = {"source_modality", "target_modality", "allowed_deltas", "policy_source", "justification", "verified", "limitations"}


def _fail(msg: str) -> None:
    raise ValueError(f"invalid normalized robot evidence: {msg}")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_descriptor(name: str, desc: Any) -> None:
    if not isinstance(desc, dict):
        _fail(f"field_descriptors.{name} must be an object")
    missing = DESCRIPTOR_REQUIRED - set(desc)
    if missing:
        _fail(f"field_descriptors.{name} missing {sorted(missing)}")
    role = desc.get("role")
    if not isinstance(role, str) or role not in {"observation", "command", "controller_info", "action_eligibility", "metadata"}:
        _fail(f"field_descriptors.{name}.role invalid")
    if not isinstance(desc.get("required"), bool):
        _fail(f"field_descriptors.{name}.required must be boolean")
    if not _nonempty_str(desc.get("units")):
        _fail(f"field_descriptors.{name}.units must be a non-empty string")
    if not _nonempty_str(desc.get("semantics")):
        _fail(f"field_descriptors.{name}.semantics must be a non-empty string")
    if not _nonempty_str(desc.get("source")):
        _fail(f"field_descriptors.{name}.source must be a non-empty string")
    if "sample_aligned" in desc and not isinstance(desc.get("sample_aligned"), bool):
        _fail(f"field_descriptors.{name}.sample_aligned must be boolean when present")
    if "expected_tail" in desc and desc["expected_tail"] is not None and (not _is_int(desc["expected_tail"]) or desc["expected_tail"] < 0):
        _fail(f"field_descriptors.{name}.expected_tail must be a non-negative integer or null")
    if "expected_shape" in desc and desc["expected_shape"] is not None:
        shape = desc["expected_shape"]
        if not isinstance(shape, (list, tuple)) or not shape:
            _fail(f"field_descriptors.{name}.expected_shape must be a non-empty list of non-negative integers with optional symbolic 'n_steps' first dimension, or null")
        first_ok = shape[0] == "n_steps" or (_is_int(shape[0]) and shape[0] >= 0)
        if not first_ok or not all(_is_int(x) and x >= 0 for x in shape[1:]):
            _fail(f"field_descriptors.{name}.expected_shape must be a non-empty list of non-negative integers with optional symbolic 'n_steps' first dimension, or null")


def _payload_nonempty(ev: Dict[str, Any]) -> bool:
    for sec in SECTION_KEYS:
        if ev.get(sec):
            return True
    return bool(ev.get("timestamp_domains"))


def validate_normalized_evidence(ev: Dict[str, Any]) -> None:
    if not isinstance(ev, dict):
        _fail("evidence must be an object")
    missing = REQUIRED_EVIDENCE_KEYS - set(ev)
    if missing:
        _fail(f"missing keys {sorted(missing)}")
    if ev.get("contract_version") != CONTRACT_VERSION:
        _fail(f"unsupported contract_version {ev.get('contract_version')!r}")
    if not _is_int(ev.get("episode_id")) or ev["episode_id"] < 0:
        _fail("episode_id must be a non-negative integer")
    if not isinstance(ev.get("available"), bool):
        _fail("available must be boolean")
    acq = ev.get("acquisition_state")
    if not isinstance(acq, str) or acq not in ACQUISITION_STATES:
        _fail(f"acquisition_state must be one of {sorted(ACQUISITION_STATES)}")
    n = ev.get("n_steps")
    if not _is_int(n) or n < 0:
        _fail("n_steps must be a non-negative integer")
    if "expected_steps" in ev and ev.get("expected_steps") is not None:
        es = ev.get("expected_steps")
        if not _is_int(es) or es < 0:
            _fail("expected_steps must be a non-negative integer or null")
    src = ev.get("source")
    if not isinstance(src, dict):
        _fail("source must be an object")
    for key in ("adapter", "adapter_version", "dataset_id"):
        if not _nonempty_str(src.get(key)):
            _fail(f"source.{key} must be a non-empty string")
    if not any(_nonempty_str(src.get(k)) for k in ("path", "uri", "source_id")):
        _fail("source requires a stable path, uri, or source_id")
    if "sha256" in src and src.get("sha256") not in (None, ""):
        sha = src.get("sha256")
        if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdefABCDEF" for c in sha):
            _fail("source.sha256 must be a 64-character hex digest when present")
    for sec in SECTION_KEYS + ("timestamp_domains", "camera_clock_domains", "clock_domains", "field_semantics", "field_descriptors", "relationships", "modality_availability"):
        if not isinstance(ev.get(sec), dict if sec in {"timestamp_domains", "field_semantics", "field_descriptors", "relationships", "modality_availability"} else list if sec in {"camera_clock_domains", "clock_domains"} else object):
            _fail(f"{sec} has invalid container type")
    for sec in SECTION_KEYS:
        if not isinstance(ev.get(sec), dict):
            _fail(f"{sec} must be an object")
    if not isinstance(ev.get("timestamp_domains"), dict):
        _fail("timestamp_domains must be an object")
    for dname in ev["timestamp_domains"]:
        if not _nonempty_str(dname):
            _fail("timestamp_domains keys must be non-empty strings")
    if not isinstance(ev.get("camera_clock_domains"), list) or not all(_nonempty_str(x) for x in ev["camera_clock_domains"]):
        _fail("camera_clock_domains must be a list of non-empty strings")
    if not isinstance(ev.get("clock_domains"), list) or not all(_nonempty_str(x) for x in ev["clock_domains"]):
        _fail("clock_domains must be a list of non-empty strings")
    ts_keys = set(ev["timestamp_domains"])
    clock_keys = set(ev["clock_domains"])
    cam_keys = set(ev["camera_clock_domains"])
    if cam_keys and not cam_keys <= ts_keys:
        _fail("camera_clock_domains must reference timestamp_domains")
    if ts_keys and clock_keys and not ts_keys <= clock_keys:
        _fail("clock_domains must declare all timestamp_domains")
    if ts_keys and not clock_keys:
        _fail("clock_domains must be non-empty when timestamp_domains are present")
    clock_roles = ev.get("clock_roles")
    if clock_roles is not None:
        if not isinstance(clock_roles, dict):
            _fail("clock_roles must be an object")
        declared_clocks = ts_keys | clock_keys
        for dname, role in clock_roles.items():
            if not _nonempty_str(dname):
                _fail("clock_roles keys must be non-empty strings")
            if not _nonempty_str(role):
                _fail(f"clock_roles.{dname} must be a non-empty string role")
            if dname not in declared_clocks:
                _fail(f"clock_roles.{dname} must reference a declared clock domain")
    fs_clock_domains = (ev.get("field_semantics") or {}).get("clock_domains")
    if fs_clock_domains is not None:
        if not isinstance(fs_clock_domains, dict):
            _fail("field_semantics.clock_domains must be an object")
        for dname, meta in fs_clock_domains.items():
            if not _nonempty_str(dname):
                _fail("field_semantics.clock_domains keys must be non-empty strings")
            if not isinstance(meta, dict):
                _fail(f"field_semantics.clock_domains.{dname} must be an object")
            if "role" in meta and not _nonempty_str(meta.get("role")):
                _fail(f"field_semantics.clock_domains.{dname}.role must be a non-empty string")
    for name, desc in (ev.get("field_descriptors") or {}).items():
        if not _nonempty_str(name):
            _fail("field_descriptors keys must be non-empty strings")
        _validate_descriptor(name, desc)
    rel = ev.get("relationships") or {}
    if not isinstance(rel, dict):
        _fail("relationships must be an object")
    seq = rel.get("sequence_compatibility")
    if seq is not None:
        if not isinstance(seq, dict):
            _fail("relationships.sequence_compatibility must be an object")
        missing_rel = RELATIONSHIP_SEQUENCE_REQUIRED - set(seq)
        if missing_rel:
            _fail(f"relationships.sequence_compatibility missing {sorted(missing_rel)}")
        for key in ("source_modality", "target_modality", "policy_source", "justification"):
            if not _nonempty_str(seq.get(key)):
                _fail(f"relationships.sequence_compatibility.{key} must be a non-empty string")
        if not isinstance(seq.get("verified"), bool):
            _fail("relationships.sequence_compatibility.verified must be boolean")
        deltas = seq.get("allowed_deltas")
        if not isinstance(deltas, list) or not all(_is_int(x) for x in deltas):
            _fail("relationships.sequence_compatibility.allowed_deltas must be a list of integers")
        if seq.get("verified") and not deltas:
            _fail("verified sequence_compatibility policy must have at least one allowed delta")
        if not isinstance(seq.get("limitations"), list) or not all(isinstance(x, str) for x in seq["limitations"]):
            _fail("relationships.sequence_compatibility.limitations must be a list of strings")
    for name, state in (ev.get("modality_availability") or {}).items():
        if not _nonempty_str(name):
            _fail("modality_availability keys must be non-empty strings")
        if not isinstance(state, str) or state not in ACQUISITION_STATES:
            _fail("modality_availability values must be acquisition states")
    # Acquisition consistency.
    if ev["available"] is False:
        if acq != "RAW_UNAVAILABLE":
            _fail("available=False requires acquisition_state=RAW_UNAVAILABLE")
        if n != 0 or _payload_nonempty(ev):
            _fail("RAW_UNAVAILABLE evidence must not contain an available data payload")
    else:
        if acq == "RAW_UNAVAILABLE":
            _fail("available=True cannot be RAW_UNAVAILABLE")
        if n == 0 and acq != "PARTIAL":
            _fail("zero-sample available evidence must be PARTIAL")
        if n > 0 and acq == "PARTIAL" and not _payload_nonempty(ev):
            _fail("PARTIAL evidence must contain some payload")
    # Array time-dimension consistency for sample-aligned payload sections.
    import numpy as np
    descriptors = ev.get("field_descriptors") or {}

    def _sample_aligned(sec, name):
        desc = descriptors.get(name)
        if isinstance(desc, dict):
            if "sample_aligned" in desc:
                return bool(desc.get("sample_aligned"))
            if desc.get("expected_tail") is not None:
                return True
            shape = desc.get("expected_shape")
            if shape is not None:
                return bool(shape) and shape[0] == "n_steps"
            role = desc.get("role")
            if role == "metadata":
                return False
            return role in {"observation", "command", "controller_info", "action_eligibility"}
        return sec in {"observations", "commands"}

    for sec in SECTION_KEYS:
        for name, arr in (ev.get(sec) or {}).items():
            a = np.asarray(arr)
            if a.ndim == 0 or not _sample_aligned(sec, name):
                continue
            if n > 0 and a.shape[0] != n:
                _fail(f"{sec}.{name} first dimension {a.shape[0]} does not match n_steps {n}")
            if n == 0 and a.shape[0] != 0:
                _fail(f"{sec}.{name} is sample-aligned but has {a.shape[0]} rows for n_steps=0")


def base_evidence(*, episode_id: int, available: bool, acquisition_state: str, n_steps: int,
                  source: Dict[str, Any]) -> Dict[str, Any]:
    if not _is_int(episode_id) or episode_id < 0:
        raise ValueError("base_evidence episode_id must be a non-negative integer")
    if not isinstance(available, bool):
        raise ValueError("base_evidence available must be boolean")
    if not isinstance(acquisition_state, str) or acquisition_state not in ACQUISITION_STATES:
        raise ValueError("base_evidence acquisition_state is invalid")
    if not _is_int(n_steps) or n_steps < 0:
        raise ValueError("base_evidence n_steps must be a non-negative integer")
    if not isinstance(source, dict):
        raise ValueError("base_evidence source must be an object")
    return {
        "contract_version": CONTRACT_VERSION,
        "episode_id": int(episode_id),
        "available": bool(available),
        "acquisition_state": acquisition_state,
        "n_steps": int(n_steps),
        "source": source,
        "expected_steps": None,
        "observations": {},
        "commands": {},
        "controller_info": {},
        "action_eligibility": {},
        "timestamp_domains": {},
        "camera_clock_domains": [],
        "clock_domains": [],
        "field_semantics": {},
        "field_descriptors": {},
        "relationships": {},
        "modality_availability": {},
        "locators": {"episode_id": str(episode_id), "source_refs": []},
    }
