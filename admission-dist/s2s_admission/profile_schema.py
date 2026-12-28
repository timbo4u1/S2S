#!/usr/bin/env python3
"""
s2s-admission profile/evidence schema validation (typed contract).

`s2s.profile.v1` is a validated input contract: malformed or
type-confused profiles are rejected with structured diagnostics
instead of producing tracebacks, silently-corrupted decisions, or
bypassing the evidence-consistency gate.

Unknown fields are NOT rejected — dataset adapters may carry
extension metadata. Unknown keys are collected as structured warnings
(`profile["_profile_warnings"]`) and are never interpreted as
evidence. A misspelled *required* engine field can never substitute
for the correctly named one because required keys are checked by
name before types are examined.

This module validates shape and types only; it does not invent new
admission semantics.
"""
import re
from pathlib import PurePath

from . import (EVIDENCE_SCHEMA, PROFILE_VERSION, VERDICTS)
from .requirements import json_type_name

SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

# Root-level keys understood by the engine / documented fixtures.
ROOT_KEYS = frozenset({
    "profile_version", "dataset_id", "adapter_version", "identity",
    "episodes", "action_contract", "observation_contract",
    "modalities", "temporal", "metadata", "known_limitations",
})
_ROOT_DICT_KEYS = ("identity", "action_contract",
                   "observation_contract", "modalities", "temporal",
                   "metadata")

EPISODE_KEYS = frozenset({
    "episode_index", "record_id", "source_ref", "n_steps",
    "content_path", "content_sha256", "evidence", "eligibility",
    "selection_preference",
})
REQUIRED_EPISODE_KEYS = ("episode_index", "record_id", "source_ref",
                         "evidence", "eligibility",
                         "selection_preference")

ELIGIBILITY_KEYS = frozenset({"verdict", "reasons", "restrictions"})

EVIDENCE_KEYS = frozenset({
    "evidence_schema", "provenance", "action_integrity",
    "observation_integrity", "temporal", "metadata",
})
REQUIRED_EVIDENCE_SECTIONS = ("provenance", "action_integrity",
                              "observation_integrity", "temporal",
                              "metadata")

PROVENANCE_KEYS = frozenset({
    "verified_pair", "n_steps", "n_steps_rlds", "n_steps_h5",
    "dataset_record_id", "source_package",
})
ACTION_INTEGRITY_KEYS = frozenset({
    "all_finite", "dim", "units", "reference_frame",
})
OBSERVATION_INTEGRITY_KEYS = frozenset({"all_finite"})
TEMPORAL_KEYS = frozenset({
    "camera_sync", "images_in_bc_pipeline", "rlds_timestamps",
})
EVIDENCE_METADATA_KEYS = frozenset({"embodiment"})
SELECTION_PREFERENCE_KEYS = frozenset({"key"})


class ProfileValidationError(ValueError):
    """Profile failed typed schema validation.

    `.errors` is a list of machine-readable diagnostics:
    {"path", "expected", "actual", "code", "message"}.
    """

    def __init__(self, errors):
        self.errors = list(errors)
        summary = "; ".join(
            f"{e['path']}: {e['message']}" for e in self.errors[:5])
        if len(self.errors) > 5:
            summary += f"; (+{len(self.errors) - 5} more)"
        super().__init__(f"invalid profile: {summary}")

    def to_dict(self):
        return {"error": "profile_invalid",
                "schema": PROFILE_VERSION,
                "errors": self.errors}


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_int_or_null(v):
    return v is None or _is_int(v)


def _diag(errors, path, expected, actual, code, message=None):
    errors.append({
        "path": path,
        "expected": expected,
        "actual": (actual if isinstance(actual, str)
                   else json_type_name(actual)),
        "code": code,
        "message": message or f"expected {expected}",
    })


def _warn(warnings, path, key):
    warnings.append({
        "path": path,
        "key": key,
        "message": f"unknown field '{key}' ignored "
                   "(not interpreted as evidence)",
    })


def _check_str(errors, warnings, obj, key, path, known,
               required=False, nonempty=False, type_name="string"):
    """Type-check one field; unknown keys produce warnings."""
    if key not in obj:
        if required:
            _diag(errors, f"{path}.{key}", type_name, "absent",
                  "missing_field", f"required field '{key}' missing")
        return
    v = obj[key]
    if key not in known:
        _warn(warnings, path, key)
        return
    if v is None:
        _diag(errors, f"{path}.{key}", type_name, "null",
              "invalid_value", f"'{key}' must be {type_name}")
    elif not isinstance(v, str) or (nonempty and not v):
        _diag(errors, f"{path}.{key}",
              ("non-empty " if nonempty else "") + type_name, v,
              "type_mismatch")


def _check_int_or_null(errors, obj, key, path):
    if key in obj and not _is_int_or_null(obj[key]):
        _diag(errors, f"{path}.{key}", "integer or null", obj[key],
              "type_mismatch",
              f"'{key}' must be an integer or null")


def _check_bool(errors, obj, key, path, required=True):
    if key not in obj:
        if required:
            _diag(errors, f"{path}.{key}", "boolean", "absent",
                  "missing_field", f"required field '{key}' missing")
        return
    if type(obj[key]) is not bool:
        _diag(errors, f"{path}.{key}", "boolean", obj[key],
              "type_mismatch",
              f"'{key}' must be true or false (not a string "
              "or other type)")


def _check_str_list(errors, obj, key, path):
    if key not in obj:
        return
    v = obj[key]
    if not isinstance(v, list) or not all(
            isinstance(s, str) for s in v):
        _diag(errors, f"{path}.{key}", "array of strings", v,
              "type_mismatch",
              f"'{key}' must be an array of strings")


def _validate_eligibility(elig, path, errors, warnings):
    if not isinstance(elig, dict):
        _diag(errors, path, "object", elig, "type_mismatch",
              "'eligibility' must be a JSON object")
        return
    for k in elig:
        if k not in ELIGIBILITY_KEYS:
            _warn(warnings, path, k)
    if "verdict" not in elig:
        _diag(errors, f"{path}.verdict", "verdict enumeration",
              "absent", "missing_field",
              "required field 'verdict' missing")
    elif elig["verdict"] not in VERDICTS:
        _diag(errors, f"{path}.verdict",
              f"one of {list(VERDICTS)}", elig["verdict"],
              "invalid_value", "unsupported eligibility verdict")
    _check_str_list(errors, elig, "reasons", path)
    _check_str_list(errors, elig, "restrictions", path)


def _validate_evidence_section(errors, warnings, sec, key, path,
                               known, spec):
    """spec: {field: ('bool'|'int_or_null'|'str', required)}"""
    obj = sec.get(key)
    if not isinstance(obj, dict):
        _diag(errors, f"{path}.{key}", "object",
              json_type_name(obj) if obj is not None else "absent",
              "missing_field" if obj is None else "type_mismatch",
              f"evidence section '{key}' must be a JSON object")
        return
    spath = f"{path}.{key}"
    for k in obj:
        if k not in known:
            _warn(warnings, spath, k)
    for k, (kind, required) in spec.items():
        present = k in obj
        if not present:
            if required:
                _diag(errors, f"{spath}.{k}", kind, "absent",
                      "missing_field",
                      f"required field '{k}' missing")
            continue
        v = obj[k]
        if kind == "bool":
            if type(v) is not bool:
                _diag(errors, f"{spath}.{k}", "boolean", v,
                      "type_mismatch",
                      f"'{k}' must be true or false")
        elif kind == "int_or_null":
            if not _is_int_or_null(v):
                _diag(errors, f"{spath}.{k}", "integer or null", v,
                      "type_mismatch",
                      f"'{k}' must be an integer or null")
        elif kind == "str":
            if not isinstance(v, str):
                _diag(errors, f"{spath}.{k}", "string", v,
                      "type_mismatch", f"'{k}' must be a string")


def _validate_evidence(ev, path, errors, warnings):
    if not isinstance(ev, dict):
        _diag(errors, path, "object",
              json_type_name(ev) if ev is not None else "absent",
              "missing_field" if ev is None else "type_mismatch",
              "'evidence' must be a JSON object")
        return
    epath = f"{path}.evidence"
    for k in ev:
        if k not in EVIDENCE_KEYS:
            _warn(warnings, epath, k)
    if ev.get("evidence_schema") != EVIDENCE_SCHEMA:
        _diag(errors, f"{epath}.evidence_schema",
              f'"{EVIDENCE_SCHEMA}"',
              ev.get("evidence_schema"), "invalid_value",
              "evidence_schema mismatch")
    for s in REQUIRED_EVIDENCE_SECTIONS:
        if s not in ev:
            _diag(errors, f"{epath}.{s}", "object", "absent",
                  "missing_field",
                  f"required evidence section '{s}' missing")
            continue
        if s == "provenance":
            _validate_evidence_section(
                errors, warnings, ev, "provenance", epath,
                PROVENANCE_KEYS, {
                    "verified_pair": ("bool", True),
                    "n_steps": ("int_or_null", False),
                    "n_steps_rlds": ("int_or_null", False),
                    "n_steps_h5": ("int_or_null", False),
                    "dataset_record_id": ("str", False),
                    "source_package": ("str", False),
                })
        elif s == "action_integrity":
            _validate_evidence_section(
                errors, warnings, ev, "action_integrity", epath,
                ACTION_INTEGRITY_KEYS, {
                    "all_finite": ("bool", True),
                    "dim": ("int_or_null", True),
                    "units": ("str", False),
                    "reference_frame": ("str", False),
                })
        elif s == "observation_integrity":
            _validate_evidence_section(
                errors, warnings, ev, "observation_integrity", epath,
                OBSERVATION_INTEGRITY_KEYS, {
                    "all_finite": ("bool", False),
                })
        elif s == "temporal":
            _validate_evidence_section(
                errors, warnings, ev, "temporal", epath,
                TEMPORAL_KEYS, {
                    "camera_sync": ("str", False),
                    "images_in_bc_pipeline": ("str", False),
                    "rlds_timestamps": ("str", False),
                })
        elif s == "metadata":
            _validate_evidence_section(
                errors, warnings, ev, "metadata", epath,
                EVIDENCE_METADATA_KEYS, {
                    "embodiment": ("str", False),
                })


def _validate_episode(e, path, errors, warnings, seen,
                      seen_record_ids):
    if not isinstance(e, dict):
        _diag(errors, path, "object",
              json_type_name(e) if e is not None else "absent",
              "missing_field" if e is None else "type_mismatch",
              "episode must be a JSON object")
        return
    for k in e:
        if k not in EPISODE_KEYS:
            _warn(warnings, path, k)
    for k in REQUIRED_EPISODE_KEYS:
        if k not in e:
            _diag(errors, f"{path}.{k}", "required field", "absent",
                  "missing_field", f"required field '{k}' missing")

    idx = e.get("episode_index")
    if "episode_index" in e:
        if not _is_int(idx):
            _diag(errors, f"{path}.episode_index", "integer", idx,
                  "type_mismatch",
                  "'episode_index' must be an integer")
        elif idx in seen:
            _diag(errors, f"{path}.episode_index",
                  "unique integer", idx, "duplicate",
                  f"duplicate episode_index {idx}")
        else:
            seen.add(idx)

    rid = e.get("record_id")
    _check_str(errors, warnings, e, "record_id", path,
               EPISODE_KEYS, nonempty=True)
    if isinstance(rid, str) and rid:
        if rid in seen_record_ids:
            _diag(errors, f"{path}.record_id", "unique string",
                  rid, "duplicate",
                  f"duplicate record_id '{rid}'")
        else:
            seen_record_ids.add(rid)
    _check_str(errors, warnings, e, "source_ref", path,
               EPISODE_KEYS)
    if "n_steps" in e and not _is_int_or_null(e["n_steps"]):
        _diag(errors, f"{path}.n_steps", "integer or null",
              e["n_steps"], "type_mismatch",
              "'n_steps' must be an integer or null")

    has_cp = "content_path" in e
    has_cs = "content_sha256" in e
    if has_cp != has_cs:
        _diag(errors, path, "content_path and content_sha256 "
              "supplied together", "only one present",
              "invalid_value",
              "content_path and content_sha256 must be supplied "
              "as a pair")
    if has_cp:
        cp = e["content_path"]
        if not isinstance(cp, str) or not cp:
            _diag(errors, f"{path}.content_path",
                  "non-empty relative path string",
                  json_type_name(cp) if cp is not None else "absent",
                  "type_mismatch",
                  "'content_path' must be a non-empty string")
        elif PurePath(cp).is_absolute():
            _diag(errors, f"{path}.content_path",
                  "relative path inside the profile directory",
                  cp, "invalid_value",
                  "'content_path' must not be an absolute path")
    if has_cs:
        cs = e["content_sha256"]
        if not isinstance(cs, str) or not SHA256_RE.match(cs):
            _diag(errors, f"{path}.content_sha256",
                  "64-character hex SHA-256", cs, "type_mismatch",
                  "'content_sha256' must be a 64-char hex string")

    if "evidence" in e:
        _validate_evidence(e["evidence"], path, errors, warnings)
    if "eligibility" in e:
        _validate_eligibility(e["eligibility"], f"{path}.eligibility",
                              errors, warnings)

    sp = e.get("selection_preference")
    if "selection_preference" in e:
        if not isinstance(sp, dict):
            _diag(errors, f"{path}.selection_preference", "object",
                  json_type_name(sp) if sp is not None else "absent",
                  "missing_field" if sp is None else "type_mismatch",
                  "'selection_preference' must be a JSON object")
        else:
            for k in sp:
                if k not in SELECTION_PREFERENCE_KEYS:
                    _warn(warnings, f"{path}.selection_preference", k)
            if "key" in sp and sp["key"] is not None \
                    and not isinstance(sp["key"], list):
                _diag(errors, f"{path}.selection_preference.key",
                      "array or null", sp["key"], "type_mismatch",
                      "'key' must be a JSON array or null")


def validate_profile(profile):
    """Validate a parsed `s2s.profile.v1` document.

    Returns the document unchanged on success (with
    ``_profile_warnings`` populated). Raises ProfileValidationError
    with machine-readable diagnostics on any deviation.
    """
    errors = []
    warnings = []
    if not isinstance(profile, dict):
        raise ProfileValidationError([{
            "path": "$", "expected": "object",
            "actual": json_type_name(profile), "code": "type_mismatch",
            "message": "profile must be a JSON object"}])

    for k in profile:
        if k.startswith("_"):
            continue  # internal engine metadata
        if k not in ROOT_KEYS:
            _warn(warnings, "$", k)

    if profile.get("profile_version") != PROFILE_VERSION:
        _diag(errors, "$.profile_version",
              f'"{PROFILE_VERSION}"',
              profile.get("profile_version"), "invalid_value",
              f"profile_version must be {PROFILE_VERSION}")

    dsid = profile.get("dataset_id")
    if not isinstance(dsid, str) or not dsid:
        _diag(errors, "$.dataset_id", "non-empty string",
              dsid, "type_mismatch",
              "'dataset_id' must be a non-empty string")

    for k in _ROOT_DICT_KEYS:
        if k in profile and not isinstance(profile[k], dict):
            _diag(errors, f"$.{k}", "object", profile[k],
                  "type_mismatch", f"'{k}' must be a JSON object")

    if "adapter_version" in profile \
            and not isinstance(profile["adapter_version"], str):
        _diag(errors, "$.adapter_version", "string",
              profile["adapter_version"], "type_mismatch")

    if "known_limitations" in profile:
        kl = profile["known_limitations"]
        if not isinstance(kl, list) or not all(
                isinstance(s, str) for s in kl):
            _diag(errors, "$.known_limitations",
                  "array of strings", kl, "type_mismatch",
                  "'known_limitations' must be an array of strings")

    eps = profile.get("episodes")
    if not isinstance(eps, list) or not eps:
        _diag(errors, "$.episodes", "non-empty array",
              json_type_name(eps), "type_mismatch",
              "'episodes' must be a non-empty array")
        eps = []
    seen = set()
    seen_record_ids = set()
    for i, e in enumerate(eps):
        _validate_episode(e, f"$.episodes[{i}]", errors, warnings,
                          seen, seen_record_ids)

    if errors:
        raise ProfileValidationError(errors)
    profile["_profile_warnings"] = warnings
    return profile


def validate_episode_schema(episode, path="episode"):
    """Validate a single episode object (direct-API guard used by
    ``core.validate_episode``)."""
    errors = []
    warnings = []
    seen = set()
    seen_record_ids = set()
    _validate_episode(episode, path, errors, warnings, seen,
                      seen_record_ids)
    if errors:
        raise ProfileValidationError(errors)
    return episode
