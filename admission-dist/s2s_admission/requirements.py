#!/usr/bin/env python3
"""
s2s-admission requirements validation (0.1.1 hardening).

Strict schema validation for `s2s.experiment_requirements.v1`
documents. Unknown or misspelled keys are never silently ignored:
every deviation is reported as a machine-readable diagnostic and
rejected with `RequirementsError`.

Supported semantics are exactly those implemented by
`s2s_admission.core.validate_episode` — this module validates shape
and types only; it does not invent new requirement meanings.
"""

import math

REQUIREMENTS_SCHEMA = "s2s.experiment_requirements.v1"

# Root-level keys understood by the engine / documented fixtures.
ROOT_KEYS = frozenset({
    "schema", "experiment_id", "experiment_version", "description",
    "requires", "acknowledge_conditional", "conditional_policy",
    "forbidden_restrictions", "notes",
})

# Keys permitted inside the "requires" object.
REQUIRES_KEYS = frozenset({
    "verified_pair", "action_dim", "min_steps",
    "units_required", "frame_required", "timestamps_required",
    "camera_sync_required", "embodiment_required", "modalities",
})

_BOOL_KEYS = frozenset({
    "verified_pair", "units_required", "frame_required",
    "timestamps_required", "camera_sync_required",
    "embodiment_required",
})
_NUMERIC_KEYS = frozenset({"action_dim", "min_steps"})

# Modalities the engine can actually evaluate. Anything else would be
# silently ignored, so it is rejected instead.
MODALITIES = frozenset({"state_action", "camera"})

CONDITIONAL_POLICIES = frozenset({
    "allow_with_acknowledgement", "reject"})

_STR_LIST_KEYS = frozenset({"forbidden_restrictions", "notes"})


class RequirementsError(ValueError):
    """Requirements document failed strict schema validation.

    `.errors` is a list of machine-readable diagnostics:
    {"path": "requires.camera_synch_required",
     "expected": "boolean", "actual": "...", "message": "..."}
    """

    def __init__(self, errors):
        self.errors = list(errors)
        summary = "; ".join(
            f"{e['path']}: {e['message']}" for e in self.errors[:5])
        if len(self.errors) > 5:
            summary += f"; (+{len(self.errors) - 5} more)"
        super().__init__(f"invalid requirements document: {summary}")

    def to_dict(self):
        return {"error": "requirements_invalid",
                "schema": REQUIREMENTS_SCHEMA,
                "errors": self.errors}


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v):
    return (isinstance(v, (int, float))
            and not isinstance(v, bool))


def _diag(errors, path, expected, actual, message=None):
    errors.append({
        "path": path,
        "expected": expected,
        "actual": (actual if isinstance(actual, str)
                   else json_type_name(actual)),
        "message": message or f"expected {expected}",
    })


def json_type_name(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return type(v).__name__


def validate_requirements(doc, *, require_schema=True):
    """Validate a parsed requirements document.

    Returns the document unchanged on success; raises
    RequirementsError with machine-readable diagnostics on any
    deviation. `require_schema=False` is used for already-parsed
    requirement dicts passed to `validate_episode` (schema URN still
    checked when present).
    """
    errors = []
    if not isinstance(doc, dict):
        raise RequirementsError([{
            "path": "$", "expected": "object",
            "actual": json_type_name(doc),
            "message": "requirements document must be a JSON object"}])

    for key in doc:
        if key not in ROOT_KEYS:
            _diag(errors, f"$.{key}", "known root key",
                  key, f"unknown requirements key '{key}'")

    schema = doc.get("schema")
    if schema is None:
        if require_schema:
            _diag(errors, "$.schema", f'"{REQUIREMENTS_SCHEMA}"',
                  "absent", "schema identifier is required")
    elif schema != REQUIREMENTS_SCHEMA:
        _diag(errors, "$.schema", f'"{REQUIREMENTS_SCHEMA}"',
              schema, "unsupported requirements schema")

    for key in ("experiment_id", "experiment_version", "description"):
        if key in doc and not isinstance(doc[key], str):
            _diag(errors, f"$.{key}", "string", doc[key])

    req = doc.get("requires", {})
    if not isinstance(req, dict):
        _diag(errors, "$.requires", "object", req,
              "'requires' must be a JSON object")
        req = {}
    for key in req:
        if key not in REQUIRES_KEYS:
            _diag(errors, f"$.requires.{key}", "known requires key",
                  key, f"unknown requirement '{key}'")

    for key in _BOOL_KEYS:
        if key in req and type(req[key]) is not bool:
            _diag(errors, f"$.requires.{key}", "boolean", req[key],
                  f"'{key}' must be true or false (not a string "
                  "or other type)")
    for key in _NUMERIC_KEYS:
        if key in req:
            v = req[key]
            if key == "action_dim":
                ok = _is_int(v)
                exp = "integer"
            else:
                ok = _is_number(v)
                exp = "number"
            if not ok:
                _diag(errors, f"$.requires.{key}", exp, v)
            elif isinstance(v, float) and not math.isfinite(v):
                _diag(errors, f"$.requires.{key}",
                      "finite number", v,
                      f"'{key}' must be finite "
                      "(NaN/Infinity are not valid JSON numbers)")
    if "modalities" in req:
        mods = req["modalities"]
        if not isinstance(mods, list) or not all(
                isinstance(m, str) for m in mods):
            _diag(errors, "$.requires.modalities",
                  f"array of strings from {sorted(MODALITIES)}",
                  mods)
        else:
            for m in mods:
                if m not in MODALITIES:
                    _diag(errors, "$.requires.modalities",
                          f"one of {sorted(MODALITIES)}", m,
                          f"unsupported modality '{m}'")
    if "acknowledge_conditional" in doc \
            and type(doc["acknowledge_conditional"]) is not bool:
        _diag(errors, "$.acknowledge_conditional", "boolean",
              doc["acknowledge_conditional"])
    if "conditional_policy" in doc:
        pol = doc["conditional_policy"]
        if not isinstance(pol, str) or pol not in CONDITIONAL_POLICIES:
            _diag(errors, "$.conditional_policy",
                  f"one of {sorted(CONDITIONAL_POLICIES)}", pol,
                  "unsupported conditional_policy")
    for key in _STR_LIST_KEYS:
        if key in doc:
            v = doc[key]
            if not isinstance(v, list) or not all(
                    isinstance(s, str) for s in v):
                _diag(errors, f"$.{key}", "array of strings", v)

    if errors:
        raise RequirementsError(errors)
    return doc


def load_requirements(path):
    """Load + strictly validate a requirements JSON file.
    Returns (doc, sha256_hex)."""
    import hashlib
    import json
    from pathlib import Path
    p = Path(path)
    raw = p.read_bytes()

    def _reject_constant(c):
        raise RequirementsError([{
            "path": "$", "expected": "finite JSON number",
            "actual": c, "code": "non_finite",
            "message": f"non-standard JSON constant '{c}' "
                       "is not a valid requirements value"}])

    doc = json.loads(raw.decode("utf-8"),
                     parse_constant=_reject_constant)
    validate_requirements(doc)
    return doc, hashlib.sha256(raw).hexdigest()
