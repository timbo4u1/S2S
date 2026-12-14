"""Milestone 3G.3 Phase 4 — evidence-backed transition validation.

Normative rule: **a status value is not evidence.** A transition may
be SUPPORTED only when every mandatory condition
(``spec3g3.TRANSITION_CONDITIONS``) is backed by concrete evidence
records that resolve, carry verified integrity where applicable,
match the transition's scope, apply to the specific source/target
actions, and satisfy the declared status policy.

Evidence record contract (``EVIDENCE_RECORD_SCHEMA``, v2 — audit
correction 1)::

    {
      "evidence_id":           stable unique identifier,
      "schema":                "3g.3.2/evidence_record_v2" (exact),
      "kind":                  evidence kind; a condition name
                               (preconditions|end_conditions|context|
                               outcome) or "multi_condition",
      "supported_conditions":  [condition names this record declares
                               support for] — REQUIRED, non-empty,
      "status":                PASS | WARNING | NOT_ASSESSED |
                               REJECTED,
      "source":                {"artifact": ..., "sha256": 64-hex},
      "scope":                 {"dataset", "session", "participant",
                               "device"?, "dataset_version"?,
                               "segment_ref"?, "transition_ref"?},
      "applies_to":            REQUIRED dict naming >=1 applicability
                               constraint (src/dst passport or
                               activity id, transition_ref or
                               segment_ref) — all declared constraints
                               must match the candidate,
      "content_sha256":        REQUIRED sha256 of the canonical record
                               body (record minus this field),
      "limitations":           [ ... ] (list, may be empty),
      "notes":                 free text (never the sole
                               machine-readable representation)
    }

Condition-specific applicability: a record supports condition ``c``
only when ``c`` is listed in ``supported_conditions`` AND every other
constraint (kind consistency, scope, applies_to, source integrity,
content hash, status) validates independently for that role. One
record MAY legitimately support several conditions, but only via an
explicit ``supported_conditions`` declaration — a generic PASS record
can never satisfy all four mandatory conditions.

Source verification is FAIL-CLOSED: ``source_verifier`` must be the
EXACT concrete ``SourceVerifier`` type (``type(v) is SourceVerifier``
— subclasses are rejected) for production assessment, or a
``TestingSourceVerifier`` only when ``allow_testing_verifier=True``
is passed explicitly (test-only path, never used by the runner).
Arbitrary callables are NOT accepted as production verification.
When no authoritative verifier is present, every evidence reference
is invalid — a 64-character string is never treated as verification.
Integrity failures are evidence-integrity failures (NOT_ASSESSED-
grade, BLOCKED), never demonstrated physical-law REJECTED.

An evidence store is a mapping ``evidence_id -> record``. Validation
NEVER fabricates evidence: unknown, malformed, mis-scoped,
mis-applied, wrong-kind, under-declared, unbound or hash-mismatched
records are invalid, and a claimed PASS without a valid record can
never produce SUPPORTED.

TRUST MODEL
-----------
- The evidence STORE is a trusted input supplied by the caller; this
  module validates record structure, scope, binding and self-integrity
  but cannot establish the provenance of the store itself.
- ``content_sha256`` is an integrity checksum, NOT an authenticity
  signature — it detects accidental corruption, not forgery by a
  store-authorized writer.
- Source verification is delegated to ``SourceVerifier`` ONLY: an
  explicit allowlist of source artifacts, safe path resolution under
  a permitted root, and actual SHA-256 computation over the source
  bytes. The verifier must return exactly ``True``; any other value,
  exception, missing artifact or hash mismatch fails closed.
- ``SourceVerifier`` instances are SEALED: ``__slots__`` prevents
  instance attribute/method shadowing, ``__setattr__``/``__delattr__``
  and a re-``__init__`` guard prevent registry reassignment and
  re-initialization. This is object sealing, NOT a security sandbox:
  same-process ``object.__setattr__`` slot-descriptor manipulation,
  class-level monkey-patching, arbitrary code execution and
  filesystem TOCTOU races remain outside the supported boundary. The
  allowlist itself is unsigned and caller-trusted.
- Multiple references on one condition are ANY_VALID alternatives
  (``REF_SEMANTICS``); there is no cumulative-evidence mode.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Optional

from experiments.cross_embodiment.milestone_3g.milestone_3g3 import \
    spec3g3

EVIDENCE_SPEC_VERSION = "3g.3.2/evidence_v2"
EVIDENCE_RECORD_SCHEMA = "3g.3.2/evidence_record_v2"

VALID_EVIDENCE_STATUSES = ("PASS", "WARNING", "NOT_ASSESSED",
                           "REJECTED")

# ``kind`` may name a single condition or the literal "multi_condition"
# for a record that legitimately spans several conditions. A kind that
# names a condition MUST appear in supported_conditions.
VALID_EVIDENCE_KINDS = set(spec3g3.TRANSITION_CONDITIONS) | \
    {"multi_condition"}

# Recognized applicability constraints in ``applies_to``. A record
# must declare at least one; every declared constraint must match.
_APPLIES_TO_KEYS = ("src_passport", "dst_passport",
                    "src_activity_id", "dst_activity_id",
                    "transition_ref", "segment_ref")

_SUPPORTING_STATUS = "PASS"

# Conservative status lattice for combining a DECLARED profile status
# with VALIDATED evidence status. Higher rank = more restrictive.
# REJECTED is reserved for demonstrated evidence failure ONLY — an
# invalid hash, missing reference or wrong-scope record is an
# evidence-integrity failure (NOT_ASSESSED-grade), never a physical
# rejection.
STATUS_RANK = {"PASS": 0, "WARNING": 1, "CONDITIONAL": 1,
               "NOT_ASSESSED": 2, "REJECTED": 3}


def combine_condition_status(declared: str, evidence: str) -> str:
    """Explicit conservative combination: the effective condition
    status is the MORE RESTRICTIVE of the declared profile status and
    the validated-evidence status. PASS requires both to be PASS."""
    return declared if STATUS_RANK.get(declared, 2) > \
        STATUS_RANK.get(evidence, 2) else evidence


class EvidenceError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class SourceVerifier:
    """Concrete trusted source verifier (audit corrections 1B/1C).

    Registry: ``{artifact_id: {"root": <dir>, "file": <name>,
    "sha256": <64-hex>}}`` — an explicit allowlist. ``root`` may be a
    string or Path; ``file`` must be a relative path inside ``root``.

    Trust-boundary properties (1C):

    - SNAPSHOT: the allowlist is deep-copied into immutable
      ``MappingProxyType`` views at construction. Later mutation of the
      caller's dict — top-level or nested — cannot change what this
      verifier authorizes. This is immutability, NOT authenticity:
      the registry is still unsigned and caller-trusted.
    - VALIDATION: malformed entries (bad artifact id, missing/invalid
      root or file, non-hex sha256, absolute or ``..`` file paths)
      raise ``EvidenceError`` at construction; duplicate artifact ids
      in ``from_pairs`` raise ``EVIDENCE_ID_DUPLICATE``-style errors.
    - SYMLINKS: every path component of ``root/file`` is checked with
      ``is_symlink`` BEFORE resolution — the evidence file itself,
      intermediate directories, symlinked parents, escaping links and
      multi-hop chains are all rejected. Containment is then verified
      on the resolved path.
    - VERIFICATION: recomputes the actual SHA-256 of the file bytes and
      requires BOTH the registry hash and the record's declared hash
      to match.

    - INSTANCE INTEGRITY (1D): ``__slots__`` removes ``__dict__`` so
      ``verifier.verify = ...`` raises ``AttributeError``; a sealed
      ``__setattr__`` blocks reassignment of ``_registry`` after
      construction. ``type(verifier) is SourceVerifier`` is the exact
      production identity — subclasses (even ones overriding
      ``verify``) are NOT authoritative.
    - RESIDUAL: this does NOT defend against monkey-patching the
      ``SourceVerifier`` class object itself in the same process
      (``SourceVerifier.verify = ...``) or arbitrary code execution —
      Python cannot seal a class against its own module. The boundary
      is instance-level tampering and subclass spoofing.

    ``verify(artifact, expected_sha256)`` returns a typed result;
    ``__call__`` returns exactly ``True`` on success and ``False``
    otherwise, so it can be passed directly as ``source_verifier``.
    Residual limitation: the component checks and the subsequent read
    are not atomic — a determined local attacker racing the filesystem
    could in principle swap a component between check and read
    (TOCTOU). stdlib-only mitigation is documented, not claimed
    complete.
    """

    __slots__ = ("_registry", "_sealed")

    SOURCE_OK = "SOURCE_OK"
    ARTIFACT_NOT_ALLOWLISTED = "ARTIFACT_NOT_ALLOWLISTED"
    SOURCE_UNAVAILABLE = "SOURCE_UNAVAILABLE"
    SOURCE_SYMLINK_REJECTED = "SOURCE_SYMLINK_REJECTED"
    SOURCE_HASH_MISMATCH = "SOURCE_HASH_MISMATCH"
    HASH_FORMAT_INVALID = "HASH_FORMAT_INVALID"
    REGISTRY_INVALID = "REGISTRY_INVALID"
    ARTIFACT_ID_DUPLICATE = "ARTIFACT_ID_DUPLICATE"

    _ENTRY_KEYS = ("root", "file", "sha256")

    def __init__(self, registry: Dict[str, Dict[str, Any]]):
        # Re-initialization guard (audit correction 1D-final): a sealed
        # instance must reject __init__() called again — otherwise
        # object.__setattr__ below would silently swap _registry.
        # Runs BEFORE any validation or attribute write.
        if getattr(self, "_sealed", False):
            raise AttributeError(
                "SourceVerifier cannot be re-initialized")
        if not isinstance(registry, dict):
            raise EvidenceError(
                self.REGISTRY_INVALID,
                "registry must be a dict of artifact_id -> entry")
        snap: Dict[str, Any] = {}
        for aid, entry in registry.items():
            if not isinstance(aid, str) or not aid:
                raise EvidenceError(
                    self.REGISTRY_INVALID,
                    f"invalid artifact_id {aid!r}")
            if aid in snap:
                raise EvidenceError(
                    self.ARTIFACT_ID_DUPLICATE,
                    f"duplicate artifact_id {aid!r}")
            if not isinstance(entry, dict):
                raise EvidenceError(
                    self.REGISTRY_INVALID,
                    f"entry for {aid!r} is not a dict")
            missing = [k for k in self._ENTRY_KEYS
                       if k not in entry]
            if missing:
                raise EvidenceError(
                    self.REGISTRY_INVALID,
                    f"entry for {aid!r} missing {missing}")
            root, file_, sha = (entry["root"], entry["file"],
                                entry["sha256"])
            if not isinstance(root, (str, Path)) or not str(root):
                raise EvidenceError(
                    self.REGISTRY_INVALID,
                    f"entry for {aid!r}: invalid root {root!r}")
            if not isinstance(file_, str) or not file_ or \
                    Path(file_).is_absolute() or \
                    ".." in Path(file_).parts:
                raise EvidenceError(
                    self.REGISTRY_INVALID,
                    f"entry for {aid!r}: file must be a relative "
                    f"path inside root, got {file_!r}")
            if not _is_hex64(sha):
                raise EvidenceError(
                    self.REGISTRY_INVALID,
                    f"entry for {aid!r}: sha256 must be 64-hex")
            snap[aid] = MappingProxyType({
                "root": str(root), "file": file_,
                "sha256": sha.lower()})
        object.__setattr__(self, "_registry",
                           MappingProxyType(snap))
        object.__setattr__(self, "_sealed", True)

    def __setattr__(self, name, value):
        # Sealed after __init__: _registry and _sealed cannot be
        # reassigned; __slots__ (no __dict__) already prevents adding
        # instance attributes such as a shadowing `verify`.
        if getattr(self, "_sealed", False):
            raise AttributeError(
                "SourceVerifier is immutable after construction")
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        raise AttributeError(
            "SourceVerifier is immutable after construction")

    @classmethod
    def from_pairs(cls, entries) -> "SourceVerifier":
        """Convenience: iterable of (artifact_id, root, file,
        sha256). Duplicate artifact ids are rejected, never silently
        overwritten."""
        reg: Dict[str, Dict[str, Any]] = {}
        for a, r, f, s in entries:
            if a in reg:
                raise EvidenceError(
                    cls.ARTIFACT_ID_DUPLICATE,
                    f"duplicate artifact_id {a!r}")
            reg[a] = {"root": r, "file": f, "sha256": s}
        return cls(reg)

    @property
    def registry(self):
        """Immutable view of the allowlist snapshot. Mutation attempts
        raise TypeError — the verifier's authority cannot be altered
        after construction."""
        return self._registry

    @staticmethod
    def _has_symlink_component(path: Path) -> bool:
        """True if ANY component of ``path`` (including itself) is a
        symlink, checked WITHOUT following links (lstat semantics via
        ``is_symlink``)."""
        if not path.is_absolute():
            path = Path.cwd() / path
        cur = Path(path.anchor)
        for part in path.parts[1:]:
            cur = cur / part
            if cur.is_symlink():
                return True
        return False

    def _resolve(self, artifact: str):
        entry = self._registry.get(artifact)
        if entry is None:
            return None, self.ARTIFACT_NOT_ALLOWLISTED
        root = Path(entry["root"])
        rel = Path(entry["file"])
        # pre-resolution symlink check on every component
        if self._has_symlink_component(root) or \
                self._has_symlink_component(root / rel):
            return None, self.SOURCE_SYMLINK_REJECTED
        try:
            root_resolved = root.resolve()
        except OSError:
            return None, self.SOURCE_UNAVAILABLE
        target = root / rel
        try:
            target_resolved = target.resolve()
            target_resolved.relative_to(root_resolved)
        except (ValueError, OSError):
            return None, self.SOURCE_UNAVAILABLE
        if not target_resolved.is_file():
            return None, self.SOURCE_UNAVAILABLE
        return target_resolved, None

    def verify(self, artifact: str,
               expected_sha256: str) -> Dict[str, Any]:
        if not _is_hex64(expected_sha256):
            return {"ok": False, "error": self.HASH_FORMAT_INVALID}
        entry = self._registry.get(artifact)
        if entry is None:
            return {"ok": False, "error": self.ARTIFACT_NOT_ALLOWLISTED}
        if entry["sha256"] != expected_sha256.lower():
            return {"ok": False, "error": self.SOURCE_HASH_MISMATCH}
        target, err = self._resolve(artifact)
        if err is not None:
            return {"ok": False, "error": err}
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != entry["sha256"]:
            return {"ok": False, "error": self.SOURCE_HASH_MISMATCH}
        return {"ok": True, "error": self.SOURCE_OK,
                "path": str(target), "sha256": actual}

    def __call__(self, artifact: str, expected_sha256: str) -> bool:
        try:
            return self.verify(artifact, expected_sha256)["ok"] \
                is True
        except Exception:
            return False


class TestingSourceVerifier:
    """TEST-ONLY verifier injection (audit correction 1C).

    Wraps an arbitrary ``(artifact, sha256) -> bool`` callable so unit
    tests can exercise verdict logic without filesystem artifacts.
    This is NOT a SourceVerifier and carries no trust authority:
    ``build_candidates_v2`` and ``build_g_act_v2`` reject it unless the
    caller passes ``allow_testing_verifier=True`` explicitly. The
    production runner never passes that flag, so a TestingSourceVerifier
    cannot accidentally be used on the production path.
    """

    def __init__(self, fn):
        self._fn = fn

    def __call__(self, artifact: str, expected_sha256: str) -> bool:
        # Exceptions propagate to validate_evidence_ref, which records
        # them as source_verifier_error (fail closed).
        return self._fn(artifact, expected_sha256) is True


def verifier_is_authoritative(verifier: Any,
                              allow_testing: bool = False) -> bool:
    """True only for the EXACT concrete SourceVerifier type
    (``type(v) is SourceVerifier`` — subclasses, including ones that
    override ``verify``, are rejected) — or, when ``allow_testing`` is
    explicitly set, a TestingSourceVerifier. Arbitrary callables,
    lambdas, mocks, strings, ints and None are never authoritative."""
    if type(verifier) is SourceVerifier:
        return True
    return bool(allow_testing) and \
        isinstance(verifier, TestingSourceVerifier)


def _canonical_sha256(record: Dict[str, Any]) -> str:
    """Hash of the record minus its self-reported hash fields — used to
    verify ``content_sha256`` when present."""
    body = {k: v for k, v in record.items()
            if k not in ("content_sha256",)}
    blob = json.dumps(body, sort_keys=True,
                      separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def make_evidence_store(records: List[Dict[str, Any]]
                        ) -> Dict[str, Dict[str, Any]]:
    """Build an evidence store from records; rejects duplicate ids and
    records missing a stable identifier."""
    store: Dict[str, Dict[str, Any]] = {}
    for r in records:
        eid = r.get("evidence_id")
        if not isinstance(eid, str) or not eid:
            raise EvidenceError(
                "EVIDENCE_ID_MISSING",
                "evidence record lacks a stable evidence_id")
        if eid in store:
            raise EvidenceError(
                "EVIDENCE_ID_DUPLICATE", f"duplicate {eid!r}")
        store[eid] = r
    return store


_SCOPE_KEY_ALIASES = {
    "dataset": ("dataset_id", "dataset"),
    "dataset_version": ("dataset_version",),
    "session": ("session_id", "session"),
    "participant": ("participant_id", "participant"),
    "device": ("device_id", "device"),
}


_UNAVAILABLE_SCOPE_VALUES = (None, "", "unknown")


def _norm_scope(scope: Dict[str, Any]
                ) -> "tuple[Dict[str, Any], List[str]]":
    """Normalize passport-style ({dataset, session, participant,
    device}) or v2-identity ({dataset_id, session_id, participant_id,
    device_id}) scope dicts to canonical keys.

    Returns (normalized, conflicts). ``None``, ``""`` and ``"unknown"``
    are treated as UNAVAILABLE (absent), never as a matching value.
    Contradictory aliases (e.g. ``dataset="a"`` together with
    ``dataset_id="b"``) are reported as conflicts — the first alias is
    never silently preferred."""
    out: Dict[str, Any] = {}
    conflicts: List[str] = []
    for canon, keys in _SCOPE_KEY_ALIASES.items():
        seen = []
        for k in keys:
            v = scope.get(k)
            if v in _UNAVAILABLE_SCOPE_VALUES:
                continue
            seen.append((k, v))
        if seen and not all(v == seen[0][1] for _k, v in seen[1:]):
            conflicts.append(
                f"scope.{canon}: contradictory aliases {seen!r}")
        elif seen:
            out[canon] = seen[0][1]
    return out, conflicts


def _scope_compatible(ev_scope: Dict[str, Any],
                      cand_scope: Dict[str, Any]) -> List[str]:
    """Return list of scope problems (empty = compatible).
    Dataset, session and participant are mandatory scope dimensions;
    dataset_version and device are checked when the evidence record
    declares them. Contradictory aliases are always a problem."""
    ev, ev_conflicts = _norm_scope(ev_scope)
    cv, cv_conflicts = _norm_scope(cand_scope)
    problems = ev_conflicts + cv_conflicts
    for key in ("dataset", "session", "participant"):
        ev_v, cv_v = ev.get(key), cv.get(key)
        if ev_v is None or cv_v is None or ev_v != cv_v:
            problems.append(f"scope.{key}: {ev_v!r} != {cv_v!r}")
    for key in ("dataset_version", "device"):
        ev_v = ev.get(key)
        if ev_v is not None and ev_v != cv.get(key):
            problems.append(f"scope.{key}: {ev_v!r} != "
                            f"{cv.get(key)!r}")
    return problems


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        c in "0123456789abcdefABCDEF" for c in value)


def _nonempty(value: Any) -> bool:
    return value is not None and value != "" and \
        not (isinstance(value, (list, dict)) and not value)


def _applies_to_transition(ev: Dict[str, Any],
                           candidate: Dict[str, Any],
                           condition: str) -> List[str]:
    """Evidence must apply to THIS transition AND declare support for
    THIS condition. ``applies_to`` is REQUIRED and must name at least
    one recognized applicability constraint; every declared
    constraint must match the candidate."""
    problems = []
    app = ev.get("applies_to")
    if not isinstance(app, dict) or not app:
        return ["applies_to_missing"]
    unknown_keys = [k for k in app if k not in _APPLIES_TO_KEYS]
    if unknown_keys:
        problems.append(f"applies_to_unknown_keys:{unknown_keys!r}")
    for k in _APPLIES_TO_KEYS:
        if k in app and not _nonempty(app[k]):
            problems.append(f"applies_to_null_or_empty:{k}")
    # condition-specific applicability: the record must explicitly
    # declare support for the condition being validated
    supported = ev.get("supported_conditions")
    if not isinstance(supported, list) or \
            condition not in supported:
        problems.append(
            f"condition_not_supported:{condition!r}")
    # --- exact transition binding (audit correction 1B) ---
    # A record binds to THIS transition instance only via an exact
    # transition_ref == candidate_id, or BOTH exact src_passport and
    # dst_passport endpoint identifiers. Activity IDs alone can never
    # bind a record to a transition.
    t_ref = app.get("transition_ref")
    src_ref = app.get("src_passport")
    dst_ref = app.get("dst_passport")
    scope_tref = (ev.get("scope") or {}).get("transition_ref")
    bound_by_ref = _nonempty(t_ref) and \
        t_ref == candidate.get("candidate_id")
    bound_by_endpoints = _nonempty(src_ref) and \
        _nonempty(dst_ref) and \
        src_ref == candidate.get("src_passport") and \
        dst_ref == candidate.get("dst_passport")
    bound_by_scope = _nonempty(scope_tref) and \
        scope_tref == candidate.get("candidate_id")
    if _nonempty(t_ref) and t_ref != candidate.get("candidate_id"):
        problems.append("transition_ref_mismatch")
    if _nonempty(src_ref) and src_ref != \
            candidate.get("src_passport"):
        problems.append("applies_to.src_passport mismatch")
    if _nonempty(dst_ref) and dst_ref != \
            candidate.get("dst_passport"):
        problems.append("applies_to.dst_passport mismatch")
    if src_ref is not None and dst_ref is None:
        problems.append("incomplete_endpoint_binding:dst_passport")
    if dst_ref is not None and src_ref is None:
        problems.append("incomplete_endpoint_binding:src_passport")
    if _nonempty(scope_tref) and scope_tref != \
            candidate.get("candidate_id"):
        problems.append("scope.transition_ref mismatch")
    if not (bound_by_ref or bound_by_endpoints or bound_by_scope):
        problems.append("transition_binding_missing")
    # additional applicability constraints must match when present
    le = candidate.get("label_evidence", {})
    a_src = app.get("src_activity_id")
    a_dst = app.get("dst_activity_id")
    if _nonempty(a_src) and a_src != le.get("src_activity_id"):
        problems.append("applies_to.src_activity_id mismatch")
    if _nonempty(a_dst) and a_dst != le.get("dst_activity_id"):
        problems.append("applies_to.dst_activity_id mismatch")
    seg_ref = app.get("segment_ref") or \
        (ev.get("scope") or {}).get("segment_ref")
    if _nonempty(seg_ref) and seg_ref not in (
            candidate.get("src_passport"),
            candidate.get("dst_passport")):
        problems.append("segment_ref not a transition endpoint")
    return problems


def validate_evidence_ref(ref: str, store: Dict[str, Dict[str, Any]],
                          candidate: Dict[str, Any], condition: str,
                          source_verifier=None
                          ) -> Dict[str, Any]:
    """Validate one evidence reference for ONE mandatory condition.

    Returns {"evidence_id", "valid", "status", "problems"}. A valid
    record must: exist; carry the exact record schema; declare a
    recognized ``kind`` consistent with ``supported_conditions``;
    explicitly support ``condition``; carry a recognized status;
    identify its source with a 64-hex SHA-256 that the trusted
    ``source_verifier`` confirms against the actual artifact bytes
    (verification is REQUIRED — a hash string alone is never
    sufficient, and an absent verifier fails closed); match scope and
    applies_to; declare ``limitations``; and satisfy the REQUIRED
    ``content_sha256`` self-integrity hash.
    """
    out = {"evidence_id": ref, "valid": False, "status": None,
           "condition": condition, "problems": []}
    rec = store.get(ref)
    if rec is None:
        out["problems"].append("unresolved_reference")
        return out
    if not isinstance(rec, dict):
        out["problems"].append("record_not_an_object")
        return out

    # --- record-level contract ---
    if rec.get("schema") != EVIDENCE_RECORD_SCHEMA:
        out["problems"].append(
            f"bad_schema:{rec.get('schema')!r}")
    kind = rec.get("kind")
    if not isinstance(kind, str) or not kind:
        out["problems"].append("kind_missing")
    elif kind not in VALID_EVIDENCE_KINDS:
        out["problems"].append(f"bad_kind:{kind!r}")
    else:
        supported = rec.get("supported_conditions")
        if kind in spec3g3.TRANSITION_CONDITIONS and \
                isinstance(supported, list) and \
                kind not in supported:
            out["problems"].append(
                f"kind_condition_mismatch:{kind!r}")
    supported = rec.get("supported_conditions")
    if not isinstance(supported, list) or not supported or \
            not all(s in spec3g3.TRANSITION_CONDITIONS
                    for s in supported):
        out["problems"].append("supported_conditions_invalid")
    # multi-condition records must carry a condition-specific evidence
    # payload/locator for EVERY declared condition — the declaration
    # alone is not semantic proof
    if isinstance(supported, list) and len(supported) > 1:
        payloads = rec.get("condition_evidence")
        if not isinstance(payloads, dict):
            out["problems"].append(
                "condition_evidence_missing")
        else:
            for s in supported:
                if not _nonempty(payloads.get(s)):
                    out["problems"].append(
                        f"condition_payload_missing:{s!r}")
    if not isinstance(rec.get("limitations"), list):
        out["problems"].append("limitations_missing")

    status = rec.get("status")
    if status not in VALID_EVIDENCE_STATUSES:
        out["problems"].append(f"bad_status:{status!r}")
        return out
    out["status"] = status

    # --- source identity + trusted verification (fail closed) ---
    src = rec.get("source")
    if not isinstance(src, dict) or not src.get("artifact"):
        out["problems"].append("source_unidentified")
    else:
        sha = src.get("sha256")
        if not _is_hex64(sha):
            out["problems"].append("source_sha256_invalid")
        elif source_verifier is None:
            out["problems"].append("source_verifier_absent")
        else:
            try:
                verdict = source_verifier(src["artifact"], sha)
            except Exception:
                verdict = None
                out["problems"].append("source_verifier_error")
            # EXACT Boolean True only — "false", 1, truthy objects and
            # exceptions all fail closed
            if verdict is not True and \
                    "source_verifier_error" not in out["problems"]:
                out["problems"].append("source_integrity_failed")
    ev_scope = rec.get("scope")
    if not isinstance(ev_scope, dict):
        out["problems"].append("scope_missing")
    else:
        out["problems"] += _scope_compatible(ev_scope,
                                             candidate.get("scope", {}))
    out["problems"] += _applies_to_transition(rec, candidate,
                                              condition)

    # --- record self-integrity: content_sha256 is REQUIRED ---
    declared = rec.get("content_sha256")
    if not _is_hex64(declared):
        out["problems"].append("content_sha256_missing_or_invalid")
    elif _canonical_sha256(rec) != declared.lower():
        out["problems"].append("content_sha256_mismatch")
    out["valid"] = not out["problems"]
    return out


# Reference semantics for multiple refs on one condition:
# ANY_VALID — refs are ALTERNATIVE supporting evidence; the condition
# is satisfied when at least one validates to the required status.
# (Cumulative ALL_REQUIRED semantics are NOT used.)
REF_SEMANTICS = "ANY_VALID"


def _refs_list(candidate: Dict[str, Any], condition: str
               ) -> "tuple[List[str], List[Any]]":
    """Return (string refs, malformed refs). Non-string elements are
    NEVER silently discarded — they are reported as malformed."""
    refs = (candidate.get("condition_evidence_refs") or {}).get(
        condition, [])
    if isinstance(refs, str):
        # legacy v1 encoding: "NOT_ASSESSED:reason" — not a reference
        return ([] if refs.startswith(("NOT_ASSESSED", "REJECTED"))
                else [refs]), []
    if not isinstance(refs, list):
        return [], [refs]
    strs = [r for r in refs if isinstance(r, str)]
    malformed = [r for r in refs if not isinstance(r, str)]
    return strs, malformed


def assess_condition(candidate: Dict[str, Any], condition: str,
                     declared_status: str,
                     store: Dict[str, Dict[str, Any]],
                     source_verifier=None
                     ) -> Dict[str, Any]:
    """Effective status for one mandatory condition.

    Declared REJECTED -> REJECTED. Declared NOT_ASSESSED ->
    NOT_ASSESSED. Otherwise the condition is only as strong as its
    validated evidence: empty refs -> NOT_ASSESSED; refs present but
    none valid -> INADMISSIBLE-grade failure (EVIDENCE_REF_INVALID);
    >=1 valid ref -> the best valid ref status (PASS > WARNING >
    NOT_ASSESSED > REJECTED is NOT how it works — worst valid status
    governs? No: a condition is satisfied by its BEST valid evidence,
    but any REJECTED valid ref vetoes).
    """
    res = {"condition": condition,
           "declared_status": declared_status,
           "effective_status": None,
           "evidence": [], "invalid_refs": [],
           "reason_codes": []}
    if declared_status == "REJECTED":
        res["effective_status"] = "REJECTED"
        res["reason_codes"].append(f"COND:{condition}:REJECTED")
        return res
    if declared_status == "NOT_ASSESSED":
        res["effective_status"] = "NOT_ASSESSED"
        res["reason_codes"].append(f"COND:{condition}:NOT_ASSESSED")
        return res

    refs, malformed = _refs_list(candidate, condition)
    if not refs and not malformed:
        res["effective_status"] = "NOT_ASSESSED"
        res["reason_codes"].append(
            f"COND:{condition}:NO_EVIDENCE_REFS")
        return res

    valid, invalid = [], []
    for m in malformed:
        invalid.append({"evidence_id": None, "valid": False,
                        "status": None, "condition": condition,
                        "problems": ["malformed_reference"]})
    for ref in refs:
        v = validate_evidence_ref(ref, store, candidate,
                                  condition, source_verifier)
        (valid if v["valid"] else invalid).append(v)
    res["evidence"] = valid
    res["invalid_refs"] = [
        {"evidence_id": v["evidence_id"], "problems": v["problems"]}
        for v in invalid]
    if invalid and not valid:
        # every claimed reference failed validation — this is an
        # EVIDENCE-INTEGRITY failure: the condition is NOT established.
        # It is NOT a demonstrated physical-law failure, so it maps to
        # NOT_ASSESSED (BLOCKED), never REJECTED (INADMISSIBLE).
        res["effective_status"] = "NOT_ASSESSED"
        res["evidence_integrity"] = "FAILED"
        res["reason_codes"].append(
            f"COND:{condition}:EVIDENCE_REF_INVALID")
        return res
    if invalid:
        res["evidence_integrity"] = "PARTIAL"
        res["reason_codes"].append(
            f"COND:{condition}:SOME_REFS_INVALID:{len(invalid)}")
    else:
        res["evidence_integrity"] = "OK"

    statuses = [v["status"] for v in valid]
    if "REJECTED" in statuses:
        ev_status = "REJECTED"
    elif "PASS" in statuses:
        ev_status = "PASS"
    elif "WARNING" in statuses:
        ev_status = "WARNING"
    else:
        ev_status = "NOT_ASSESSED"

    # Conservative combination: effective status is the MORE
    # RESTRICTIVE of declared profile status and validated evidence.
    res["evidence_status"] = ev_status
    res["effective_status"] = combine_condition_status(
        declared_status, ev_status)
    res["reason_codes"].append(
        f"COND:{condition}:{res['effective_status']}")
    return res


def assess_candidate(candidate: Dict[str, Any],
                     condition_evidence: Dict[str, str],
                     store: Dict[str, Dict[str, Any]],
                     source_verifier=None
                     ) -> Dict[str, Any]:
    """Full evidence-backed assessment of one candidate.

    Returns {"conditions": {cond: assessment}, "verdict",
    "reason_codes", "validation_failures"}. Verdict precedence:
    any REJECTED -> INADMISSIBLE; any NOT_ASSESSED or any unknown/
    unrecognized effective status -> BLOCKED_NOT_ESTABLISHED (fail
    closed); all PASS -> SUPPORTED; otherwise (WARNING/CONDITIONAL
    mix) -> CONDITIONAL. A CONDITIONAL condition can NEVER produce a
    SUPPORTED candidate, and SUPPORTED is reachable ONLY when every
    mandatory condition has >=1 validated PASS evidence record.
    """
    conds = {}
    validation_failures = []
    for c in spec3g3.TRANSITION_CONDITIONS:
        declared = condition_evidence.get(c, "NOT_ASSESSED")
        if declared not in STATUS_RANK:
            # unknown declared status: explicit validation failure,
            # fail closed — never reinterpret as PASS/WARNING
            validation_failures.append(
                f"COND:{c}:UNKNOWN_DECLARED_STATUS:{declared!r}")
            conds[c] = {"condition": c,
                        "declared_status": declared,
                        "effective_status": "NOT_ASSESSED",
                        "evidence": [], "invalid_refs": [],
                        "reason_codes": [
                            f"COND:{c}:UNKNOWN_DECLARED_STATUS"],
                        "validation_failure": True}
            continue
        conds[c] = assess_condition(candidate, c, declared, store,
                                    source_verifier)
    sts = [conds[c]["effective_status"]
           for c in spec3g3.TRANSITION_CONDITIONS]
    if "REJECTED" in sts:
        verdict = "INADMISSIBLE"
    elif "NOT_ASSESSED" in sts or any(
            s not in ("PASS", "WARNING", "CONDITIONAL", "REJECTED")
            for s in sts):
        verdict = "BLOCKED_NOT_ESTABLISHED"
    elif all(s == "PASS" for s in sts):
        verdict = "SUPPORTED"
    else:
        # WARNING or CONDITIONAL present, no NOT_ASSESSED/REJECTED
        verdict = "CONDITIONAL"
    codes = [rc for c in conds.values() for rc in c["reason_codes"]]
    codes += validation_failures
    codes.append(f"EV:{verdict}")
    return {"conditions": conds, "verdict": verdict,
            "reason_codes": codes,
            "validation_failures": validation_failures}
