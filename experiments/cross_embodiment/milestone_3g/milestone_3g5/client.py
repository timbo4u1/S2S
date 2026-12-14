"""Milestone 3G.5 — independent S2S Foundation Package conformance client.

Written solely against the published contract
(``PACKAGE_CONTRACT.md`` / ``package_contract_version 3g.4.x``).
This module imports NOTHING from the S2S project: no 3G.4 consumer,
no builder, no assessment modules, no PhysicsEngine. Standard library
only. It exists to prove that an external developer can consume a
relocated package using only the published contract.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

EXPECTED_CONTRACT_VERSIONS = {"3g.4.0", "3g.4.1", "3g.4.2", "3g.4.3", "3g.4.4", "3g.4.5", "3g.4.6"}
SOURCE_POINTERS_REL = "SOURCE_POINTERS.json"
ROW_MAP_SUFFIX = "source_row_maps_v1.json"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# Exact schema allowlist — mirrors the published contract; no prefix
# matching. Unknown versions are rejected, never reinterpreted.
SUPPORTED_ARTIFACT_SCHEMAS = frozenset({
    "3g.2.0",
    "3g.2.selection.v1",
    "3g.3.0/temporal_nodes_v1",
    "3g.3.0/temporal_edges_v1",
    "3g.3.0/action_transition_candidates_v1",
    "3g.3.0/action_transition_graph_v1",
    "report_v1",
    "manifest_v2",
    "manifest_v3",
    "3g.4.0/source_pointers_v1",
    "3g.4.1/source_row_map_v1",
    "3g.2.selection.v3.2.2",
    "manifest_v4",
    "3g.4.2/passport_record_index_v1",
    "3g.4.3/passport_record_index_v2",
})
SELECTION_V322_POLICY = "3g.2.selection.v3.2.2"
RECORD_INDEX_SCHEMA = "3g.4.2/passport_record_index_v1"
RECORD_INDEX2_SCHEMA = "3g.4.3/passport_record_index_v2"
INDEX_SCHEMAS = frozenset({RECORD_INDEX_SCHEMA, RECORD_INDEX2_SCHEMA})
INDEX_SUFFIX = "passport_record_index_v1.jsonl.gz"
INDEX2_SUFFIX = "passport_record_index_v2.jsonl.gz"
VIEWS322_SUFFIX = "corpus_views_v3_2_2.json"
GROUP_GRANS_V322 = ("temporal_window", "multi_device_bundle")
ALL_GRANS_V322 = ("device_window",) + GROUP_GRANS_V322
N_COLS = 54            # official PAMAP2 column count (contract)
COL_TIMESTAMP = 0      # timestamp column (contract)
KNOWN_USE_CASES = frozenset({
    "inertial_movement_pretraining", "human_activity_learning",
    "action_sequence_learning", "robot_behavior_cloning",
    "contact_aware_manipulation"})
VERDICT_BUCKET = {
    "ADMISSIBLE": "selected",
    "CONDITIONAL": "conditional",
    "BLOCKED_NOT_ESTABLISHED": "blocked_retained",
    "INADMISSIBLE": "excluded",
}
# Contract-published restriction text per gating dimension. Duplicated
# deliberately — this client imports nothing internal. Restrictions are
# emitted only for MANDATORY dimensions at WARNING under a CONDITIONAL
# verdict, per the declared use-case policy recorded in the passport's
# gating_dimensions.
CONDITIONAL_RESTRICTIONS = {
    "physical_validity":
        "physical evidence WARNING (low-confidence law passes); "
        "use with documented uncertainty",
    "semantic_observability":
        "activity labels are unverified experimenter protocol labels; "
        "label-dependent claims restricted",
    "compositional_evidence":
        "composition context absent; sequence/composition claims "
        "restricted to ordering evidence only",
    "temporal_integrity":
        "timestamp regularity WARNING; timing-sensitive uses restricted",
    "provenance":
        "provenance WARNING; traceability claims restricted",
}


class ContractError(Exception):
    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class RestrictionRequired(ContractError):
    def __init__(self, detail: str,
                 restrictions: List[Dict[str, Any]]):
        super().__init__("RESTRICTION_REQUIRED", detail)
        self.restrictions = restrictions


class VerdictDenied(ContractError):
    def __init__(self, code: str, detail: str):
        super().__init__(code, detail)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_abs_path_str(value: Any) -> bool:
    return isinstance(value, str) and bool(re.match(
        r"^(?:/{1,2}[^\s]|[A-Za-z]:[\\/]|\\\\[^\s])", value))


def _validate_source_pointers(doc: Any) -> List[str]:
    """Structural validation of SOURCE_POINTERS.json (contract-level,
    reimplemented here — this client imports nothing internal)."""
    problems: List[str] = []
    if not isinstance(doc, dict):
        return ["not a JSON object"]
    if not doc.get("dataset_id"):
        problems.append("missing dataset_id")
    subjects = doc.get("subjects")
    if not isinstance(subjects, list):
        return problems + ["subjects is not a list"]
    seen = set()
    for i, s in enumerate(subjects):
        tag = f"subjects[{i}]"
        if not isinstance(s, dict):
            problems.append(f"{tag}: not an object")
            continue
        sid = s.get("subject_id")
        if not sid or not isinstance(sid, str):
            problems.append(f"{tag}: missing/invalid subject_id")
        elif sid in seen:
            problems.append(f"{tag}: duplicate subject_id {sid!r}")
        else:
            seen.add(sid)
        art = s.get("artifact")
        if not isinstance(art, str) or not art:
            problems.append(f"{tag}: missing artifact")
        elif _is_abs_path_str(art) or "/" in art or "\\" in art \
                or ".." in art:
            problems.append(f"{tag}: artifact locator {art!r} is not "
                            "a bare filename")
        sha = s.get("artifact_sha256")
        if not isinstance(sha, str) or not _SHA256_RE.match(sha):
            problems.append(f"{tag}: artifact_sha256 missing or not "
                            "64 lowercase hex chars")
        nrv = s.get("n_rows_valid")
        if nrv is not None and (not isinstance(nrv, int)
                                or isinstance(nrv, bool) or nrv < 0):
            problems.append(f"{tag}: n_rows_valid invalid")
    return problems


def _reject_symlink_components(root: Path, parts) -> None:
    probe = root
    for part in parts:
        probe = probe / part
        if probe.is_symlink():
            raise ContractError(
                "UNSAFE_PATH",
                f"symlink component in artifact path: {part!r}")


def _safe_path(root: Path, rel: str) -> Path:
    """Resolve a package-relative path; reject absolute paths, '..'
    traversal, symlink components, and resolution outside root."""
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        raise ContractError("UNSAFE_PATH", f"illegal artifact path {rel!r}")
    _reject_symlink_components(root, p.parts)
    resolved = (root / p).resolve()
    if resolved != root and root not in resolved.parents:
        raise ContractError(
            "UNSAFE_PATH",
            f"artifact path resolves outside package: {rel!r}")
    return resolved


class IndependentClient:
    """Minimal read-only client implementing the published contract."""

    def __init__(self, package_root: Path):
        self.root = Path(package_root).resolve()
        self.manifest: Dict[str, Any] = {}
        self._artifacts: Dict[str, Dict[str, Any]] = {}
        self._passports: Optional[Dict[str, Dict[str, Any]]] = None
        self._passport_path: Optional[str] = None
        self._nodes_path: Optional[str] = None
        self._edges_path: Optional[str] = None
        self._cands_path: Optional[str] = None
        self._gact_path: Optional[str] = None
        self._rowmap_path: Optional[str] = None
        self._row_maps: Optional[Dict[str, Any]] = None
        self._pointers: Dict[str, Any] = {}
        self._verified = False
        # v3.2.2 (3g.4.2) lazy state
        self._views322_path: Optional[str] = None
        self._index_path: Optional[str] = None
        self._index_is_v2 = False
        self._selection_v322: Optional[Dict[str, Any]] = None
        self._passports_ordered: Optional[List[Dict[str, Any]]] = None
        self._ri_by_key: Dict[str, Dict[str, Any]] = {}
        self._ri_by_sid: Dict[str, List[Dict[str, Any]]] = {}
        self._sel_rev: Dict[Any, Any] = {}
        self._dw_rev: Dict[str, Dict[str, str]] = {}

    # ---------- open / integrity ----------

    @classmethod
    def open(cls, package_root, verify: bool = True) -> "IndependentClient":
        c = cls(package_root)
        mpath = c.root / "manifest.json"
        if not mpath.is_file():
            raise ContractError("MANIFEST_MISSING", str(mpath))
        c.manifest = json.loads(mpath.read_text())
        if c.manifest.get("package_contract_version") not in \
                EXPECTED_CONTRACT_VERSIONS:
            raise ContractError(
                "UNSUPPORTED_PACKAGE_VERSION",
                repr(c.manifest.get("package_contract_version")))
        for art in c.manifest.get("artifacts", []):
            rel = art.get("path", "")
            schema = str(art.get("schema", ""))
            # contract: exact allowlist — unknown versions rejected
            if schema not in SUPPORTED_ARTIFACT_SCHEMAS:
                raise ContractError("UNSUPPORTED_SCHEMA_VERSION",
                                    f"{rel}: {schema!r}")
            c._artifacts[rel] = art
        sp = c.root / SOURCE_POINTERS_REL
        if not sp.is_file():
            raise ContractError("SOURCE_POINTERS_MISSING",
                                SOURCE_POINTERS_REL)
        c._pointers = json.loads(sp.read_text())
        problems = _validate_source_pointers(c._pointers)
        if problems:
            raise ContractError("SOURCE_POINTERS_INVALID",
                                "; ".join(problems))
        pinned = {a.get("path") for a in c.manifest.get("artifacts", [])}
        if SOURCE_POINTERS_REL not in pinned:
            raise ContractError(
                "MANIFEST_INCOMPLETE",
                "SOURCE_POINTERS.json is not a hash-pinned artifact")
        # resolve canonical artifact roles by filename
        for rel in c._artifacts:
            name = Path(rel).name
            if name.startswith("passports_v2"):
                c._passport_path = rel
            elif name.startswith("observed_sequence_nodes"):
                c._nodes_path = rel
            elif name.startswith("observed_sequence_edges"):
                c._edges_path = rel
            elif name.startswith("action_transition_candidates"):
                c._cands_path = rel
            elif name.startswith("action_transition_graph"):
                c._gact_path = rel
            elif name.endswith(ROW_MAP_SUFFIX):
                c._rowmap_path = rel
            elif name == VIEWS322_SUFFIX:
                c._views322_path = rel
            elif name in (INDEX_SUFFIX, INDEX2_SUFFIX):
                c._index_path = rel
                c._index_is_v2 = name == INDEX2_SUFFIX
        if verify:
            c.verify_integrity()
        return c

    def verify_integrity(self) -> Dict[str, Any]:
        """Re-hash every manifest artifact. Raises ContractError on the
        first mismatch; distinguishes missing vs corrupted."""
        checked = []
        for rel, art in self._artifacts.items():
            p = _safe_path(self.root, rel)
            if p.is_symlink():
                raise ContractError("UNSAFE_PATH",
                                    f"artifact is a symlink: {rel}")
            if not p.is_file():
                raise ContractError("ARTIFACT_MISSING", rel)
            actual = _sha256_file(p)
            if actual != art.get("sha256"):
                raise ContractError("PACKAGE_HASH_MISMATCH",
                                    f"{rel}: got {actual[:12]}…")
            checked.append(rel)
        self._verified = True
        return {"ok": True, "n_artifacts": len(checked),
                "artifacts": checked}

    def _require_verified(self) -> None:
        if not self._verified:
            raise ContractError(
                "PACKAGE_UNVERIFIED",
                "package integrity not verified; data retrieval "
                "denied until verify_integrity() succeeds")

    @staticmethod
    def _tag(result: Dict[str, Any], c: "IndependentClient"
             ) -> Dict[str, Any]:
        out = dict(result)
        out["package_integrity"] = \
            "VERIFIED" if c._verified else "UNVERIFIED"
        return out

    def metadata(self) -> Dict[str, Any]:
        return dict(self.manifest)

    # ---------- record access ----------

    def _iter_jsonl(self, rel: str) -> Iterable[Dict[str, Any]]:
        p = _safe_path(self.root, rel)
        op = gzip.open if str(p).endswith(".gz") else open
        with op(p, "rt") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    def _load_passports(self) -> Dict[str, Dict[str, Any]]:
        if self._passports is None:
            self._passports = {}
            for p in self._iter_jsonl(self._passport_path):
                self._passports[p["segment_id"]] = p
        return self._passports

    def passport(self, segment_id: str) -> Dict[str, Any]:
        if self._v322_supported():
            p = self._passport_for_segment_v342(segment_id)
        else:
            p = self._load_passports().get(segment_id)
        if p is None:
            raise ContractError("RECORD_NOT_FOUND", segment_id)
        out = dict(p)
        out["package_integrity"] = \
            "VERIFIED" if self._verified else "UNVERIFIED"
        return out

    # ---------- use-case verdicts & restrictions ----------

    def use_case_verdict(self, segment_id: str, use_case: str
                         ) -> Dict[str, Any]:
        if use_case not in KNOWN_USE_CASES:
            raise ContractError("USE_CASE_UNKNOWN", use_case)
        res = self.passport(segment_id)["use_case_verdicts"].get(
            use_case)
        if res is None:
            raise ContractError("RECORD_NOT_FOUND",
                                f"{segment_id}:{use_case}")
        return self._tag({"segment_id": segment_id, "use_case": use_case,
                          "verdict": res["verdict"],
                          "gating_dimensions":
                              res.get("gating_dimensions", {}),
                          "reason_codes": res.get("reason_codes", [])},
                         self)

    def _restrictions(self, verdict: Dict[str, Any],
                      passport: Dict[str, Any],
                      use_case: str) -> List[Dict[str, Any]]:
        """Policy-driven restrictions: only MANDATORY dimensions at
        WARNING under a CONDITIONAL verdict restrict retrieval.
        Mandatory dims come from the verdict's recorded
        gating_dimensions (the declared use-case policy). Optional-dim
        WARNINGs remain visible in the evidence record but do not
        restrict. Emits structured objects, never prose-only."""
        if verdict["verdict"] != "CONDITIONAL":
            return []
        gating = verdict.get("gating_dimensions") or {}
        out = []
        for dim, gst in gating.items():
            if gst != "WARNING":
                continue
            out.append({
                "use_case": use_case,
                "dimension": dim,
                "status": "WARNING",
                "scope": "mandatory",
                "reason_codes": [
                    rc for rc in verdict.get("reason_codes", [])
                    if rc.startswith(f"DIM:{dim}:")
                    or rc.startswith(f"REASON:{dim}:")],
                "restriction": CONDITIONAL_RESTRICTIONS.get(dim, ""),
            })
        return out

    def inclusion_status(self, segment_id: str, use_case: str
                         ) -> Dict[str, Any]:
        v = self.use_case_verdict(segment_id, use_case)
        p = self.passport(segment_id)
        restrictions = self._restrictions(v, p, use_case)
        return self._tag({"segment_id": segment_id, "use_case": use_case,
                          "verdict": v["verdict"],
                          "bucket": VERDICT_BUCKET[v["verdict"]],
                          "restrictions": restrictions,
                          "reason_codes": v["reason_codes"]}, self)

    def permitted_data(self, segment_id: str, use_case: str,
                       acknowledge_conditional: bool = False,
                       source_resolver: Optional[Callable] = None
                       ) -> Dict[str, Any]:
        """Contract verdict gate for declared-purpose retrieval.
        Requires verified package integrity."""
        self._require_verified()
        if use_case not in KNOWN_USE_CASES:
            raise ContractError("USE_CASE_UNKNOWN", use_case)
        st = self.inclusion_status(segment_id, use_case)
        v = st["verdict"]
        if v == "CONDITIONAL" and acknowledge_conditional is not True:
            raise RestrictionRequired(
                f"{segment_id} CONDITIONAL for {use_case}",
                st["restrictions"])
        if v == "BLOCKED_NOT_ESTABLISHED":
            raise VerdictDenied(
                "VERDICT_BLOCKED",
                "mandatory evidence NOT_ASSESSED; evidence-coverage "
                "statement, NOT physical failure")
        if v == "INADMISSIBLE":
            raise VerdictDenied(
                "VERDICT_INADMISSIBLE",
                "demonstrated evidence failure for this purpose")
        return self._tag({"segment_id": segment_id, "use_case": use_case,
                          "verdict": v, "bucket": st["bucket"],
                          "restrictions": st["restrictions"],
                          "reason_codes": st["reason_codes"],
                          "source_pointer": self.source_pointer(
                              segment_id, source_resolver),
                          "notice": ("contractual enforcement, not "
                                     "cryptographic; consumers must "
                                     "honor verdicts and "
                                     "restrictions")}, self)

    # ---------- exact segment retrieval ----------

    def _row_map_entry(self, subject_id: str
                       ) -> Optional[Dict[str, Any]]:
        if self._row_maps is None:
            self._row_maps = {}
            if self._rowmap_path is not None:
                doc = json.loads(_safe_path(
                    self.root, self._rowmap_path).read_text())
                if doc.get("schema") != "3g.4.1/source_row_map_v1":
                    raise ContractError(
                        "UNSUPPORTED_SCHEMA_VERSION",
                        "source row map schema "
                        f"{doc.get('schema')!r}")
                subs = doc.get("subjects")
                if isinstance(subs, dict):
                    self._row_maps = subs
        return self._row_maps.get(subject_id)

    @staticmethod
    def _src_row_for_parsed(parsed_idx: int,
                            dropped_sorted: List[int]) -> int:
        s = int(parsed_idx)
        for d in dropped_sorted:
            if d <= s:
                s += 1
            else:
                break
        return s

    @staticmethod
    def _parsed_for_src_row(source_row_index: int,
                            dropped_sorted: List[int]) -> int:
        s = int(source_row_index)
        for d in dropped_sorted:
            if d < s:
                s -= 1
            else:
                break
        return s

    @staticmethod
    def _retrieval_error(code: str, message: str,
                         detail: Optional[Dict[str, Any]] = None
                         ) -> Dict[str, Any]:
        return {"status": "RETRIEVAL_ERROR", "error_code": code,
                "message": message, "completeness": "NONE",
                "detail": detail or {}}

    def retrieve_segment(self, segment_id: str, use_case: str,
                         source_resolver: Optional[Callable] = None,
                         acknowledge_conditional=None
                         ) -> Dict[str, Any]:
        """Exact source-segment retrieval (contract operation).

        Verdict gate -> passport -> parsed-row bounds -> verified raw
        source (full sha256) -> source_row_index mapping -> exactly
        the referenced observations. Any integrity, ordering or
        completeness failure returns a typed RETRIEVAL_ERROR — never a
        partial result labelled success.
        """
        self._require_verified()
        if use_case not in KNOWN_USE_CASES:
            raise ContractError("USE_CASE_UNKNOWN", use_case)
        p = self.passport(segment_id)
        v = self.use_case_verdict(segment_id, use_case)
        verdict = v["verdict"]
        if verdict == "CONDITIONAL":
            if acknowledge_conditional is not True:
                raise RestrictionRequired(
                    f"{segment_id} CONDITIONAL for {use_case}; "
                    "literal True acknowledgement required",
                    self._restrictions(v, p, use_case))
        elif verdict == "BLOCKED_NOT_ESTABLISHED":
            raise VerdictDenied(
                "VERDICT_BLOCKED",
                "mandatory evidence NOT_ASSESSED; evidence-coverage "
                "statement, NOT physical failure")
        elif verdict == "INADMISSIBLE":
            raise VerdictDenied(
                "VERDICT_INADMISSIBLE",
                "demonstrated evidence failure for this purpose")

        coverage = record_key = None
        if self._v322_supported():
            record_key = self._record_key_for_segment_id(segment_id)
            coverage = self._coverage_for_record(record_key, use_case)
        return self._retrieve_rows(
            p, segment_id, use_case, verdict, v, source_resolver,
            acknowledge_conditional, coverage=coverage,
            record_key=record_key)

    def _retrieve_rows(self, p: Dict[str, Any], segment_label: str,
                       use_case: str, verdict: str,
                       verdict_obj: Dict[str, Any],
                       source_resolver: Optional[Callable],
                       acknowledge_conditional,
                       coverage: Optional[Dict[str, Any]] = None,
                       record_key: Optional[str] = None
                       ) -> Dict[str, Any]:
        """Shared exact-retrieval core (contract operation).
        ``coverage`` (v3.2.2 only) gates on the published
        coverage_basis before any row is read."""
        if coverage is not None:
            gate = (self._coverage_retrieval_gate_strict(coverage)
                    if self._strict_gate_pkg()
                    else self._coverage_retrieval_gate(coverage))
            if gate is not None:
                return gate
        seg = p["segment"]
        scope = p["scope"]
        subj = scope["participant"]
        basis = seg.get("row_index_basis")
        basis_inferred = basis is None
        if basis is None:
            # Legacy v2 records: windows were built on parsed arrays;
            # documented compatibility path, flagged in the result.
            basis = "parsed_row_index"
        if basis != "parsed_row_index":
            return self._retrieval_error(
                "ROW_INDEX_BASIS_UNSUPPORTED",
                f"row_index_basis {basis!r} unsupported")
        parsed_start = int(seg["row_start"])
        n_parsed = int(seg["row_end_exclusive"]) - parsed_start
        n_samples = seg.get("n_samples")

        sp = self._source_pointer_for_subject(subj, source_resolver)
        if sp["status"] != "AVAILABLE_VERIFIED":
            return self._retrieval_error(
                "SOURCE_UNAVAILABLE", sp["status"],
                detail={"pointer_status": sp["status"],
                        **{k: sp.get(k) for k in
                           ("participant", "artifact",
                            "expected_sha256",
                            "actual_sha256")}})

        rm = self._row_map_entry(subj)
        if rm is None:
            return self._retrieval_error(
                "ROW_MAP_MISSING",
                f"package lacks source-row mapping for {subj!r}")
        drops = sorted(int(d) for d in
                       rm.get("dropped_source_row_indices", []))
        n_total = int(rm.get("n_parsed_rows", -1))
        if parsed_start < 0 or n_parsed < 0 or \
                parsed_start + n_parsed > n_total:
            return self._retrieval_error(
                "ROW_BOUNDS",
                f"parsed range [{parsed_start}, "
                f"{parsed_start + n_parsed}) outside "
                f"[0, {n_total})")
        wanted = [self._src_row_for_parsed(i, drops)
                  for i in range(parsed_start, parsed_start + n_parsed)]
        if len(set(wanted)) != len(wanted) or \
                any(b <= a for a, b in zip(wanted, wanted[1:])):
            return self._retrieval_error(
                "ROW_MAP_MISMATCH",
                "row map produced non-unique/non-increasing "
                "source_row_index values")

        want_set = set(wanted)
        found: Dict[int, Dict[str, Any]] = {}
        order: List[int] = []
        try:
            with open(sp["resolved"], "r") as f:
                for sri, line in enumerate(f):
                    if sri > wanted[-1]:
                        break
                    if sri not in want_set:
                        continue
                    parts = line.split()
                    if not parts or len(parts) != N_COLS:
                        return self._retrieval_error(
                            "SOURCE_ROW_MALFORMED",
                            f"source_row_index {sri} has "
                            f"{len(parts)} fields")
                    try:
                        vals = [float(x) for x in parts]
                    except ValueError:
                        return self._retrieval_error(
                            "SOURCE_ROW_MALFORMED",
                            f"source_row_index {sri} non-numeric")
                    found[sri] = {
                        "source_row_index": sri,
                        "parsed_row_index":
                            self._parsed_for_src_row(sri, drops),
                        "timestamp_s": vals[COL_TIMESTAMP],
                        "values": vals,
                    }
                    order.append(sri)
        except OSError as e:
            return self._retrieval_error("SOURCE_UNAVAILABLE",
                                         str(e))
        missing = [s for s in wanted if s not in found]
        if missing:
            return self._retrieval_error(
                "SOURCE_ROW_MISSING",
                f"{len(missing)} referenced source rows absent "
                f"(first: {missing[0]})")
        if order != wanted:
            return self._retrieval_error(
                "SOURCE_ROW_ORDER_INVALID",
                "recovered rows not in requested order")

        out_rows = [found[s] for s in wanted]
        if n_samples is not None and len(out_rows) != n_samples:
            return self._retrieval_error(
                "SAMPLE_COUNT_MISMATCH",
                f"n_samples={n_samples} but {len(out_rows)} "
                "recovered")
        timestamps = [r["timestamp_s"] for r in out_rows]
        if len(set(timestamps)) != len(timestamps) or \
                any(b < a for a, b in
                    zip(timestamps, timestamps[1:])):
            return self._retrieval_error(
                "TIMESTAMP_ORDER_INVALID",
                "timestamps not strictly increasing")

        return self._tag({
            "segment_id": segment_label,
            "record_key": record_key,
            "source_id": scope.get("source_id")
            or f"pamap2:{subj}",
            "dataset": scope.get("dataset"),
            "session": scope.get("session"),
            "participant": subj,
            "device": scope.get("device"),
            "placement": scope.get("placement"),
            "stream": scope.get("stream"),
            "segment_kind": scope.get("segment_kind"),
            "row_index_basis": basis,
            "row_index_basis_inferred": basis_inferred,
            "parsed_row_start": parsed_start,
            "parsed_row_end_exclusive": parsed_start + n_parsed,
            "source_row_start": out_rows[0]["source_row_index"],
            "source_row_end_inclusive":
                out_rows[-1]["source_row_index"],
            "source_row_ids": [r["source_row_index"]
                               for r in out_rows],
            "parsed_row_indices": [r["parsed_row_index"]
                                   for r in out_rows],
            "sample_count": len(out_rows),
            "n_samples": n_samples,
            "t_start_s": seg.get("t_start_s"),
            "t_end_s": seg.get("t_end_s"),
            "first_timestamp": timestamps[0] if timestamps else None,
            "last_timestamp": timestamps[-1] if timestamps else None,
            "units": "SI (accelerometer m/s^2, gyro rad/s, "
                     "magnetometer uT; heart rate bpm; timestamp s)",
            "samples": out_rows,
            "passport_id": p.get("passport_id")
            or p.get("segment_id"),
            "use_case": use_case,
            "verdict": verdict,
            "bucket": VERDICT_BUCKET[verdict],
            "restrictions": self._restrictions(verdict_obj, p,
                                               use_case),
            "acknowledged": acknowledge_conditional is True,
            "source_sha256": rm.get("source_sha256"),
            "package_integrity": "VERIFIED",
            "completeness": "COMPLETE",
            "retrieval_class": ("inspection_only"
                                if self._is_v344() or self._is_v345()
                                or self._is_v346()
                                else None),
            "notice": ("exact segment recovered and verified; "
                       "consumers must honor verdicts and "
                       "restrictions; inspection_only results are "
                       "NOT a training permission"),
        }, self)

    # ---------- evidence inspection ----------

    def physical_evidence(self, segment_id: str) -> Dict[str, Any]:
        p = self.passport(segment_id)
        phys = p["dimensions"]["physical_validity"]
        return self._tag({"segment_id": segment_id,
                          "status": phys["status"],
                          "engine_tier_reference":
                              phys.get("details", {}).get(
                                  "engine_tier_reference"),
                          "note": ("engine tier is descriptive "
                                   "reference only, NOT use-case "
                                   "readiness"),
                          "details": phys.get("details", {})}, self)

    def temporal_evidence(self, segment_id: str) -> Dict[str, Any]:
        p = self.passport(segment_id)
        return self._tag({"segment_id": segment_id,
                          "temporal_integrity":
                              p["dimensions"]["temporal_integrity"],
                          "continuity": p.get("continuity", {}),
                          "ordering_evidence": {
                              "timestamp_association": "WARNING",
                              "note": ("shared acquisition timestamps; "
                                       "NOT sample-exact "
                                       "synchronization")}}, self)

    def observed_neighbors(self, segment_id: str) -> Dict[str, Any]:
        out_edges, in_edges = [], []
        for e in self._iter_jsonl(self._edges_path):
            if e["src"] == segment_id:
                out_edges.append(e)
            if e["dst"] == segment_id:
                in_edges.append(e)
        return self._tag({"segment_id": segment_id, "outgoing": out_edges,
                          "incoming": in_edges,
                          "semantics": "chronological ordering only; "
                                       "NOT action composability"}, self)

    def action_transitions(self, segment_id: str) -> Dict[str, Any]:
        supported, candidates = [], []
        # G_act is a JSON doc, not jsonl
        gact = json.loads(_safe_path(self.root, self._gact_path)
                          .read_text())
        for e in gact.get("edges", []):
            if e.get("src") == segment_id or e.get("dst") == \
                    segment_id:
                supported.append(e)
        for c in self._iter_jsonl(self._cands_path):
            if c.get("src_passport") == segment_id or \
                    c.get("dst_passport") == segment_id:
                candidates.append(c)
        return self._tag({"segment_id": segment_id,
                          "supported_edges": supported,
                          "transition_candidates": candidates,
                          "note": "candidates are hypotheses; only "
                                  "SUPPORTED verdicts may appear as "
                                  "edges"}, self)

    def not_assessed_report(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for p in self._load_passports().values():
            for d, dim in p["dimensions"].items():
                if dim["status"] == "NOT_ASSESSED":
                    counts[d] = counts.get(d, 0) + 1
        return counts

    # ---------- source pointers ----------

    def _pointer_for(self, segment_id: str) -> Dict[str, Any]:
        subj = self.passport(segment_id)["scope"]["participant"]
        for s in self._pointers.get("subjects", []):
            if s["subject_id"] == subj:
                return s
        raise ContractError("SOURCE_POINTER_MISSING", subj)

    def source_pointer(self, segment_id: str,
                       resolver: Optional[Callable] = None
                       ) -> Dict[str, Any]:
        """Resolve raw source. ``resolver`` maps artifact filename ->
        Path or None (e.g. relocated fixture dir). Never reports an
        unavailable source as verified. Requires verified package
        integrity."""
        self._require_verified()
        subj = self.passport(segment_id)["scope"]["participant"]
        return self._source_pointer_for_subject(subj, resolver)

    def _source_pointer_for_subject(
            self, subj: str,
            resolver: Optional[Callable] = None) -> Dict[str, Any]:
        """Subject-keyed source-pointer resolution (shared by
        segment-id and record-key retrieval paths)."""
        ptr = None
        for s in self._pointers.get("subjects", []):
            if s["subject_id"] == subj:
                ptr = s
                break
        if ptr is None:
            raise ContractError("SOURCE_POINTER_MISSING", subj)
        base = {"participant": ptr["subject_id"],
                "artifact": ptr.get("artifact"),
                "expected_sha256": ptr.get("artifact_sha256")}
        if resolver is None:
            return {**base, "status": "SOURCE_UNAVAILABLE",
                    "note": "no source resolver supplied"}
        cand = resolver(ptr.get("artifact"))
        if cand is None:
            return {**base, "status": "SOURCE_UNAVAILABLE",
                    "note": "resolver returned no path; NOT verified"}
        cand = Path(cand)
        if cand.is_symlink():
            return {**base, "status": "SOURCE_UNAVAILABLE",
                    "resolved": str(cand),
                    "note": "source candidate is a symlink; rejected "
                            "— NOT verified"}
        if not cand.is_file():
            return {**base, "status": "SOURCE_UNAVAILABLE",
                    "resolved": str(cand)}
        actual = _sha256_file(cand)
        if actual == ptr["artifact_sha256"]:
            return {**base, "status": "AVAILABLE_VERIFIED",
                    "resolved": str(cand)}
        return {**base, "status": "SOURCE_HASH_MISMATCH",
                "resolved": str(cand), "actual_sha256": actual}

    # ================= v3.2.2 selection layer (3g.4.2) =================
    # Independent re-implementation of the published 3g.4.2 contract.
    # Imports nothing internal; record keys come only from the
    # hash-pinned passport_record_index_v1.jsonl.gz artifact.

    def _is_v346(self) -> bool:
        return self.manifest.get("package_contract_version") == "3g.4.6"

    def _is_v345(self) -> bool:
        return self.manifest.get("package_contract_version") == "3g.4.5"

    def _is_v344(self) -> bool:
        return self.manifest.get("package_contract_version") == "3g.4.4"

    def _is_v343(self) -> bool:
        return self.manifest.get("package_contract_version") == "3g.4.3"

    def _is_v342(self) -> bool:
        return self.manifest.get("package_contract_version") == "3g.4.2"

    def _v322_supported(self) -> bool:
        return self.manifest.get("package_contract_version") in \
            ("3g.4.2", "3g.4.3", "3g.4.4", "3g.4.5", "3g.4.6")

    def _strict_gate_pkg(self) -> bool:
        return self.manifest.get("package_contract_version") in \
            ("3g.4.3", "3g.4.4", "3g.4.5", "3g.4.6")

    def _require_v342(self, op: str) -> None:
        if not self._v322_supported():
            raise ContractError(
                "UNSUPPORTED_SELECTION_POLICY",
                f"{op} requires package_contract_version 3g.4.2 "
                f"(selection 3g.2.selection.v3.2.2); this package is "
                f"{self.manifest.get('package_contract_version')!r}")

    def _ensure_selection_v322(self) -> Dict[str, Any]:
        if self._selection_v322 is None:
            self._require_v342("v3.2.2 selection access")
            if self._views322_path is None:
                raise ContractError(
                    "ARTIFACT_MISSING", VIEWS322_SUFFIX)
            doc = json.loads(_safe_path(
                self.root, self._views322_path).read_text())
            if doc.get("policy_version") != SELECTION_V322_POLICY:
                raise ContractError(
                    "UNSUPPORTED_SELECTION_POLICY",
                    f"{self._views322_path} policy_version "
                    f"{doc.get('policy_version')!r} != "
                    f"{SELECTION_V322_POLICY!r}")
            self._selection_v322 = doc
        return self._selection_v322

    def _ensure_passports_ordered(self) -> List[Dict[str, Any]]:
        if self._passports_ordered is None:
            self._passports_ordered = list(
                self._iter_jsonl(self._passport_path))
        return self._passports_ordered

    @staticmethod
    def _validate_record_index(entries: List[Dict[str, Any]],
                               n_passports: int,
                               record_references) -> List[str]:
        """Contract-level index validation (reimplemented here — no
        internal imports). Empty list means valid."""
        problems: List[str] = []
        if len(entries) != n_passports:
            problems.append(
                f"index entries {len(entries)} != passports "
                f"{n_passports}")
        keys = [e.get("record_key") for e in entries]
        if len(set(keys)) != len(keys):
            problems.append("duplicate record_key in index")
        ordinals = sorted(
            e.get("passport_ordinal") for e in entries
            if isinstance(e.get("passport_ordinal"), int)
            and not isinstance(e.get("passport_ordinal"), bool))
        if ordinals != list(range(len(entries))):
            problems.append("passport ordinals missing/repeated/"
                            "non-contiguous")
        for i, e in enumerate(entries):
            if e.get("schema") not in INDEX_SCHEMAS:
                problems.append(f"entries[{i}]: bad schema "
                                f"{e.get('schema')!r}")
                break
            if e.get("schema") == RECORD_INDEX2_SCHEMA and \
                    not isinstance(e.get("exported_record_sha256"), str):
                problems.append(f"entries[{i}]: missing "
                                "exported_record_sha256")
                break
            ar = e.get("artifact_record") or {}
            if ar.get("ordinal") != e.get("passport_ordinal"):
                problems.append(f"entries[{i}]: artifact_record "
                                "binding invalid")
                break
        if record_references is not None:
            ref_keys = {r.get("record_key")
                        for r in record_references}
            if set(keys) != ref_keys:
                problems.append("index record_keys != "
                                "device_window.record_references keys")
        return problems

    def _ensure_record_index(self) -> None:
        if self._ri_by_key:
            return
        self._require_v342("record-key index access")
        if self._index_path is None:
            raise ContractError("ARTIFACT_MISSING", INDEX_SUFFIX)
        entries = list(self._iter_jsonl(self._index_path))
        n = len(self._ensure_passports_ordered())
        refs = (self._ensure_selection_v322().get("device_window")
                or {}).get("record_references")
        problems = self._validate_record_index(entries, n, refs)
        v2 = self._strict_gate_pkg()
        if not problems and v2:
            problems = self._validate_index_v2_bindings(
                entries, self._ensure_passports_ordered())
        if problems:
            raise ContractError(
                "RECORD_INDEX_INVALID",
                "; ".join(problems[:5]) +
                (" …" if len(problems) > 5 else ""))
        self._index_is_v2 = v2
        self._ri_by_key = {e["record_key"]: e for e in entries}
        self._ri_by_sid = {}
        for e in entries:
            sid = e.get("segment_id")
            if e.get("segment_id_kind") == "valid" and \
                    isinstance(sid, str) and sid:
                self._ri_by_sid.setdefault(sid, []).append(e)
        self._sel_rev = {}
        self._dw_rev = {}

    # ---------- record-key identity ----------

    def record_index_entry(self, record_key: str) -> Dict[str, Any]:
        self._ensure_record_index()
        e = self._ri_by_key.get(record_key)
        if e is None:
            raise ContractError(
                "RECORD_KEY_NOT_FOUND",
                f"no record index entry for record_key {record_key!r}")
        return self._tag(dict(e), self)

    def _record_key_for_segment_id(self, segment_id) -> str:
        self._require_v342("segment_id resolution")
        self._ensure_record_index()
        if not isinstance(segment_id, str) or not segment_id.strip():
            raise ContractError(
                "SEGMENT_ID_INVALID",
                f"segment_id must be a non-empty string, got "
                f"{segment_id!r}")
        cands = self._ri_by_sid.get(segment_id) or []
        if not cands:
            raise ContractError(
                "RECORD_NOT_FOUND",
                f"no passport record for segment_id {segment_id!r}")
        if len(cands) > 1:
            raise ContractError(
                "SEGMENT_ID_AMBIGUOUS",
                f"segment_id {segment_id!r} maps to {len(cands)} "
                "passport records; resolve via record_key "
                f"(e.g. {cands[0]['record_key']!r})")
        return cands[0]["record_key"]

    def segment_id_to_record_key(self, segment_id: str) -> Dict[str, Any]:
        rk = self._record_key_for_segment_id(segment_id)
        return self._tag({"segment_id": segment_id,
                          "record_key": rk}, self)

    def _passport_for_record_key(self, record_key: str
                                 ) -> Dict[str, Any]:
        e = self._ri_by_key.get(record_key)
        if e is None:
            raise ContractError(
                "RECORD_KEY_NOT_FOUND",
                f"no record index entry for record_key {record_key!r}")
        return self._ensure_passports_ordered()[e["passport_ordinal"]]

    def _passport_for_segment_v342(self, segment_id) -> Dict[str, Any]:
        return self._passport_for_record_key(
            self._record_key_for_segment_id(segment_id))

    def passport_for_record_key(self, record_key: str) -> Dict[str, Any]:
        p = self._passport_for_record_key(record_key)
        out = dict(p)
        out["record_key"] = record_key
        out["package_integrity"] = \
            "VERIFIED" if self._verified else "UNVERIFIED"
        return out

    def record_by_key(self, record_key: str) -> Dict[str, Any]:
        self._ensure_record_index()
        e = self._ri_by_key.get(record_key)
        if e is None:
            raise ContractError(
                "RECORD_KEY_NOT_FOUND",
                f"no record index entry for record_key {record_key!r}")
        return self._tag({
            "record_key": record_key,
            "passport_ordinal": e["passport_ordinal"],
            "segment_id": e.get("segment_id"),
            "segment_id_kind": e.get("segment_id_kind"),
            "segment_id_type": e.get("segment_id_type"),
            "segment_id_status": e.get("segment_id_status"),
            "segment_id_input": e.get("segment_id_input"),
            "content_hash": e.get("content_hash"),
            "passport": self._ensure_passports_ordered()[
                e["passport_ordinal"]],
        }, self)

    def resolve_record(self, ref: str) -> Dict[str, Any]:
        self._ensure_record_index()
        e = self._ri_by_key.get(ref)
        if e is not None:
            return self._tag({"via": "record_key", "record_key": ref,
                              "entry": dict(e)}, self)
        rk = self._record_key_for_segment_id(ref)
        return self._tag({"via": "segment_id", "record_key": rk,
                          "entry": dict(self._ri_by_key[rk])}, self)

    # ---------- selection membership ----------

    def _sel_granularity(self, granularity: str) -> str:
        if granularity not in ALL_GRANS_V322:
            raise ContractError(
                "GRANULARITY_UNKNOWN",
                f"unknown v3.2.2 granularity {granularity!r}; "
                f"expected one of {ALL_GRANS_V322}")
        return granularity

    def _sel_view(self, granularity: str, use_case: str):
        self._require_v342(f"{granularity} membership")
        granularity = self._sel_granularity(granularity)
        if use_case not in KNOWN_USE_CASES:
            raise ContractError("USE_CASE_UNKNOWN", use_case)
        top = self._ensure_selection_v322()[granularity]
        return top["views"][use_case], top

    def _index_entry_or_raise(self, record_key: str) -> Dict:
        self._ensure_record_index()
        e = self._ri_by_key.get(record_key)
        if e is None:
            raise ContractError(
                "RECORD_KEY_NOT_FOUND",
                f"no record index entry for record_key {record_key!r}")
        return e

    def _dw_bucket_rev(self, use_case: str) -> Dict[str, str]:
        if self._is_v346():
            return self._dw_bucket_rev_strict(use_case)
        if use_case not in self._dw_rev:
            view, _ = self._sel_view("device_window", use_case)
            rev = {}
            for b, blk in view["buckets"].items():
                for rk in blk["ids"]:
                    rev[rk] = b
            self._dw_rev[use_case] = rev
        return self._dw_rev[use_case]

    def _dw_bucket_rev_strict(self, use_case: str) -> Dict[str, str]:
        """3g.4.6 device-window bucket partition: every authoritative
        record key must have EXACTLY ONE bucket assignment."""
        if use_case in self._dw_rev:
            return self._dw_rev[use_case]
        view, _ = self._sel_view("device_window", use_case)
        buckets = view.get("buckets")
        if not isinstance(buckets, dict):
            raise ContractError(
                "SELECTION_MEMBERSHIP_UNAVAILABLE",
                f"device_window buckets for {use_case} is not a "
                "mapping")
        rev: Dict[str, str] = {}
        for b, blk in buckets.items():
            if b not in self._KNOWN_BUCKETS:
                raise ContractError(
                    "SELECTION_MEMBERSHIP_UNAVAILABLE",
                    f"device_window unknown bucket label {b!r} "
                    f"for {use_case}")
            if not isinstance(blk, dict) or \
                    not isinstance(blk.get("ids"), list):
                raise ContractError(
                    "SELECTION_MEMBERSHIP_UNAVAILABLE",
                    f"device_window bucket {b!r} for {use_case} "
                    "lacks an ids list")
            for rk in blk["ids"]:
                if not isinstance(rk, str) or not rk:
                    raise ContractError(
                        "SELECTION_MEMBERSHIP_UNAVAILABLE",
                        f"device_window bucket {b!r} for {use_case} "
                        "contains a non-string/empty id")
                if rk in rev:
                    raise ContractError(
                        "SELECTION_MEMBERSHIP_AMBIGUOUS",
                        f"record_key {rk!r} assigned to multiple "
                        f"device_window buckets ({rev[rk]!r} and "
                        f"{b!r}) for {use_case}")
                rev[rk] = b
        self._ensure_record_index()
        idx_keys = set(self._ri_by_key)
        missing = idx_keys - set(rev)
        unknown = set(rev) - idx_keys
        if missing or unknown:
            raise ContractError(
                "SELECTION_MEMBERSHIP_UNAVAILABLE",
                f"device_window partition for {use_case} incomplete: "
                f"{len(missing)} authoritative keys unassigned, "
                f"{len(unknown)} unknown keys referenced")
        cr = view.get("conditional_restrictions")
        if cr is not None:
            if not isinstance(cr, dict):
                raise ContractError(
                    "SELECTION_MEMBERSHIP_UNAVAILABLE",
                    f"device_window conditional_restrictions for "
                    f"{use_case} is not a mapping")
            for rk2, vals in cr.items():
                if rk2 not in rev:
                    raise ContractError(
                        "SELECTION_MEMBERSHIP_UNAVAILABLE",
                        f"device_window restriction references "
                        f"unknown record_key {rk2!r} for {use_case}")
                if not isinstance(vals, list) or not all(
                        isinstance(x, str) for x in vals):
                    raise ContractError(
                        "SELECTION_MEMBERSHIP_UNAVAILABLE",
                        f"device_window restriction for {rk2!r} is "
                        "not a list of strings")
        self._dw_rev[use_case] = rev
        return rev

    _AMBIG = "SELECTION_MEMBERSHIP_AMBIGUOUS"

    def _group_rev(self, granularity: str, use_case: str):
        key = (granularity, use_case)
        if key not in self._sel_rev:
            view, _ = self._sel_view(granularity, use_case)
            groups_key = ("member_verdicts"
                          if granularity == "temporal_window"
                          else "bundle_members")
            strict = self._is_v345() or self._is_v346()
            strict346 = self._is_v346()
            known_keys = None
            if strict:
                self._ensure_record_index()
                known_keys = set(self._ri_by_key)
                groups = view.get(groups_key)
                if not isinstance(groups, dict) or not groups or \
                        not isinstance(view.get("buckets"), dict):
                    raise ContractError(
                        "SELECTION_MEMBERSHIP_UNAVAILABLE",
                        f"{granularity} view for {use_case} lacks "
                        "group membership data")
            rev = {}
            for gid, det in view.get(groups_key, {}).items():
                mrk = det.get("member_record_keys")
                if not isinstance(mrk, dict):
                    if strict:
                        raise ContractError(
                            "SELECTION_MEMBERSHIP_UNAVAILABLE",
                            f"{granularity} group {gid!r} lacks a "
                            "member_record_keys mapping")
                    continue
                comp = det.get("completeness")
                md = (comp.get("member_diagnostics")
                      if isinstance(comp, dict) else None) or {}
                for lbl, keys in mrk.items():
                    if strict:
                        if not self._is_str_list(keys):
                            raise ContractError(
                                self._AMBIG,
                                f"{granularity} group {gid!r} "
                                f"member {lbl!r} record-key list is "
                                "duplicated or malformed")
                        dg = md.get(lbl)
                        drk = (dg.get("record_keys")
                               if isinstance(dg, dict) else None)
                        if drk is not None and \
                                not self._is_str_list(drk):
                            raise ContractError(
                                self._AMBIG,
                                f"{granularity} group {gid!r} "
                                f"member {lbl!r} diagnostic "
                                "record_keys duplicated/malformed")
                        if drk is not None and \
                                set(drk) != set(keys):
                            raise ContractError(
                                self._AMBIG,
                                f"{granularity} group {gid!r} "
                                f"member {lbl!r} diagnostic "
                                "record_keys disagree with "
                                "member_record_keys")
                    for rk in keys:
                        if strict:
                            if rk in rev:
                                raise ContractError(
                                    self._AMBIG,
                                    f"record_key {rk!r} maps to "
                                    "multiple "
                                    f"{granularity} groups/labels")
                            if rk not in known_keys:
                                raise ContractError(
                                    "SELECTION_MEMBERSHIP_UNAVAILABLE",
                                    f"{granularity} group {gid!r} "
                                    f"references unknown record_key "
                                    f"{rk!r}")
                        rev[rk] = (gid, lbl)
                if strict:
                    for lbl, dg in md.items():
                        if not isinstance(dg, dict):
                            continue
                        drk = dg.get("record_keys")
                        if drk is None:
                            continue
                        mapped = set(mrk.get(lbl) or [])
                        if set(drk) - mapped:
                            raise ContractError(
                                self._AMBIG,
                                f"{granularity} group {gid!r} "
                                f"member {lbl!r} diagnostics "
                                "reference record keys absent "
                                "from member_record_keys")
            buckets = {}
            if strict346:
                group_ids = set(view.get(groups_key, {}))
                vbuckets = view.get("buckets")
                if not isinstance(vbuckets, dict):
                    raise ContractError(
                        "SELECTION_MEMBERSHIP_UNAVAILABLE",
                        f"{granularity} buckets for {use_case} is "
                        "not a mapping")
                assigned = {}
                for b, blk in vbuckets.items():
                    if b not in self._KNOWN_BUCKETS:
                        raise ContractError(
                            "SELECTION_MEMBERSHIP_UNAVAILABLE",
                            f"{granularity} unknown bucket label "
                            f"{b!r} for {use_case}")
                    if not isinstance(blk, dict) or not \
                            isinstance(blk.get("ids"), list):
                        raise ContractError(
                            "SELECTION_MEMBERSHIP_UNAVAILABLE",
                            f"{granularity} bucket {b!r} for "
                            f"{use_case} lacks an ids list")
                    for gid in blk["ids"]:
                        if not isinstance(gid, str) or not gid:
                            raise ContractError(
                                "SELECTION_MEMBERSHIP_UNAVAILABLE",
                                f"{granularity} bucket {b!r} for "
                                f"{use_case} contains a "
                                "non-string/empty group id")
                        if gid in assigned:
                            raise ContractError(
                                "SELECTION_MEMBERSHIP_AMBIGUOUS",
                                f"group {gid!r} assigned to "
                                "multiple "
                                f"{granularity} buckets "
                                f"({assigned[gid]!r} and {b!r}) "
                                f"for {use_case}")
                        assigned[gid] = b
                unknown_g = set(assigned) - group_ids
                missing_g = group_ids - set(assigned)
                if unknown_g or missing_g:
                    raise ContractError(
                        "SELECTION_MEMBERSHIP_UNAVAILABLE",
                        f"{granularity} bucket partition for "
                        f"{use_case} incomplete: "
                        f"{len(missing_g)} groups unassigned, "
                        f"{len(unknown_g)} unknown group ids "
                        "referenced")
                vcr = view.get("conditional_restrictions")
                if vcr is not None:
                    if not isinstance(vcr, dict):
                        raise ContractError(
                            "SELECTION_MEMBERSHIP_UNAVAILABLE",
                            f"{granularity} conditional_restrictions "
                            f"for {use_case} is not a mapping")
                    for gid2, vals in vcr.items():
                        if gid2 not in group_ids:
                            raise ContractError(
                                "SELECTION_MEMBERSHIP_UNAVAILABLE",
                                f"{granularity} restriction "
                                f"references unknown group "
                                f"{gid2!r} for {use_case}")
                        if not isinstance(vals, list) or not all(
                                isinstance(x, str) for x in vals):
                            raise ContractError(
                                "SELECTION_MEMBERSHIP_UNAVAILABLE",
                                f"{granularity} restriction for "
                                f"{gid2!r} is not a list of "
                                "strings")
                buckets = assigned
            else:
                for b, blk in view["buckets"].items():
                    for gid in blk["ids"]:
                        buckets[gid] = b
            self._sel_rev[key] = (rev, view.get(groups_key, {}),
                                  buckets,
                                  view.get("conditional_restrictions",
                                           {}))
        return self._sel_rev[key]

    def device_window_membership(self, record_key: str,
                                 use_case: str) -> Dict[str, Any]:
        self._require_verified()
        view, top = self._sel_view("device_window", use_case)
        self._index_entry_or_raise(record_key)
        bucket = self._dw_bucket_rev(use_case).get(record_key)
        if bucket is None:
            raise ContractError(
                "SELECTION_MEMBERSHIP_UNAVAILABLE",
                f"record_key {record_key!r} has no device_window "
                f"membership for {use_case}")
        return self._tag({
            "granularity": "device_window",
            "record_key": record_key,
            "use_case": use_case,
            "policy_version": top.get("policy_version"),
            "bucket": bucket,
            "group_ref": None,
            "member_label": None,
            "conditional_restrictions":
                (view.get("conditional_restrictions") or {})
                .get(record_key, []),
        }, self)

    def _group_membership(self, granularity: str, record_key: str,
                          use_case: str) -> Dict[str, Any]:
        view, top = self._sel_view(granularity, use_case)
        self._index_entry_or_raise(record_key)
        rev, groups, buckets, restrictions = self._group_rev(
            granularity, use_case)
        hit = rev.get(record_key)
        if hit is None:
            raise ContractError(
                "SELECTION_MEMBERSHIP_UNAVAILABLE",
                f"record_key {record_key!r} has no {granularity} "
                f"membership for {use_case}")
        gid, lbl = hit
        det = groups[gid]
        return self._tag({
            "granularity": granularity,
            "record_key": record_key,
            "use_case": use_case,
            "policy_version": top.get("policy_version"),
            "group_ref": gid,
            "bucket": buckets.get(gid),
            "member_label": lbl,
            "member_verdict": (det.get("member_verdicts") or {})
            .get(lbl),
            "member_record_keys": (det.get("member_record_keys")
                                   or {}).get(lbl, []),
            "member_roles": det.get("member_roles"),
            "member_streams": det.get("member_streams"),
            "member_detail": det,
            "conditional_restrictions": restrictions.get(gid, []),
        }, self)

    def temporal_window_membership(self, record_key: str,
                                   use_case: str) -> Dict[str, Any]:
        self._require_verified()
        return self._group_membership("temporal_window", record_key,
                                      use_case)

    def bundle_membership(self, record_key: str,
                          use_case: str) -> Dict[str, Any]:
        self._require_verified()
        return self._group_membership("multi_device_bundle",
                                      record_key, use_case)

    # ---------- coverage ----------

    def _coverage_for_record(self, record_key: str,
                             use_case: str) -> Dict[str, Any]:
        mem = self.bundle_membership(record_key, use_case)
        det = mem["member_detail"]
        comp = det.get("completeness") or {}
        lbl = mem["member_label"]
        diag = (comp.get("member_diagnostics") or {}).get(lbl) or {}
        cov = diag.get("sample_coverage") or {}
        summary = (comp.get("member_coverage_summary") or {}).get(lbl)
        return {
            "record_key": record_key,
            "use_case": use_case,
            "group_ref": mem["group_ref"],
            "member_label": lbl,
            "coverage": cov,
            "coverage_basis": cov.get("coverage_basis"),
            "coverage_ok": cov.get("coverage_ok"),
            "row_bounds_state": cov.get("row_bounds_state"),
            "row_bounds": cov.get("row_bounds"),
            "row_bounds_valid": cov.get("row_bounds_valid"),
            "row_index_basis": cov.get("row_index_basis"),
            "row_index_basis_present":
                cov.get("row_index_basis_present"),
            "row_index_basis_valid": cov.get("row_index_basis_valid"),
            "member_coverage_summary": summary,
            "sample_coverage": comp.get("sample_coverage"),
            "coverage_valid_members":
                comp.get("coverage_valid_members"),
            "qualifying_members": comp.get("qualifying_members"),
        }

    def coverage_state(self, record_key: str, use_case: str
                       ) -> Dict[str, Any]:
        self._require_verified()
        self._require_v342("coverage_state")
        if use_case not in KNOWN_USE_CASES:
            raise ContractError("USE_CASE_UNKNOWN", use_case)
        cov = self._coverage_for_record(record_key, use_case)
        cov["package_integrity"] = \
            "VERIFIED" if self._verified else "UNVERIFIED"
        return cov

    @staticmethod
    def _coverage_retrieval_gate(
            coverage: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        basis = coverage.get("coverage_basis")
        detail = {"coverage_basis": basis,
                  "coverage_ok": coverage.get("coverage_ok"),
                  "row_bounds_valid":
                      coverage.get("row_bounds_valid"),
                  "row_bounds_state":
                      coverage.get("row_bounds_state"),
                  "row_index_basis_valid":
                      coverage.get("row_index_basis_valid")}
        if basis == "sample_count_only":
            return IndependentClient._retrieval_error(
                "ROW_SPAN_UNAVAILABLE",
                "coverage_basis is sample_count_only: valid sample "
                "count but row bounds unavailable; exact row "
                "retrieval impossible — coverage_ok=True does NOT "
                "imply a validated row span",
                detail=detail)
        if basis == "invalid" or coverage.get("coverage_ok") is False:
            return IndependentClient._retrieval_error(
                "COVERAGE_INVALID",
                "sample/row coverage evidence is invalid; exact "
                "retrieval denied", detail=detail)
        if coverage.get("row_bounds_valid") is False:
            return IndependentClient._retrieval_error(
                "ROW_BOUNDS_INVALID",
                "row-bound evidence present but invalid; exact "
                "retrieval denied", detail=detail)
        if coverage.get("row_index_basis_valid") is False:
            return IndependentClient._retrieval_error(
                "ROW_INDEX_BASIS_UNSUPPORTED",
                "row_index_basis is not parsed_row_index; exact "
                "retrieval undefined", detail=detail)
        return None

    @staticmethod
    def _coverage_retrieval_gate_strict(
            coverage: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """3g.4.3 fail-closed exact-retrieval gate: every required
        field must be present and literally valid."""
        detail = {"coverage_basis": coverage.get("coverage_basis"),
                  "coverage_ok": coverage.get("coverage_ok"),
                  "row_bounds_state":
                      coverage.get("row_bounds_state"),
                  "row_bounds_valid":
                      coverage.get("row_bounds_valid"),
                  "row_index_basis":
                      coverage.get("row_index_basis"),
                  "row_index_basis_valid":
                      coverage.get("row_index_basis_valid")}

        def err(code, msg):
            return IndependentClient._retrieval_error(
                code, msg, detail=detail)

        basis = coverage.get("coverage_basis")
        if basis is None:
            return err("COVERAGE_BASIS_MISSING",
                       "coverage_basis absent; exact retrieval "
                       "denied (fail closed)")
        if basis == "sample_count_only":
            return err("ROW_SPAN_UNAVAILABLE",
                       "coverage_basis is sample_count_only: row "
                       "bounds unavailable; exact row retrieval "
                       "impossible")
        if basis == "invalid":
            return err("COVERAGE_INVALID",
                       "coverage evidence is invalid; exact "
                       "retrieval denied")
        if basis != "sample_count_and_row_span":
            return err("COVERAGE_BASIS_UNKNOWN",
                       f"unknown coverage_basis {basis!r}; exact "
                       "retrieval denied (fail closed)")
        if coverage.get("coverage_ok") is not True:
            return err("COVERAGE_INVALID",
                       "coverage_ok is not literal True; exact "
                       "retrieval denied")
        if coverage.get("row_bounds_valid") is not True:
            return err("ROW_BOUNDS_UNAVAILABLE",
                       "row_bounds_valid is not literal True "
                       f"({coverage.get('row_bounds_valid')!r}); "
                       "exact row-span retrieval impossible")
        if coverage.get("row_bounds_state") != "valid":
            return err("ROW_BOUNDS_UNAVAILABLE",
                       "row_bounds_state is not 'valid'; exact "
                       "retrieval denied")
        rib = coverage.get("row_index_basis")
        if rib != "parsed_row_index":
            return err("ROW_INDEX_BASIS_UNSUPPORTED",
                       f"row_index_basis {rib!r} unsupported; "
                       "exact retrieval undefined")
        if coverage.get("row_index_basis_valid") is not True:
            return err("ROW_INDEX_BASIS_UNSUPPORTED",
                       "row_index_basis_valid is not literal True; "
                       "exact retrieval denied")
        return None

    @staticmethod
    def _exported_record_sha256(record: Dict[str, Any]) -> str:
        blob = json.dumps(record, sort_keys=True,
                          separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @classmethod
    def _validate_index_v2_bindings(cls, entries, ordered
                                    ) -> List[str]:
        problems: List[str] = []
        by_ord = {}
        for i, e in enumerate(entries):
            if e.get("schema") != RECORD_INDEX2_SCHEMA:
                problems.append(f"entries[{i}]: schema "
                                f"{e.get('schema')!r} != "
                                f"{RECORD_INDEX2_SCHEMA!r}")
                if len(problems) > 5:
                    return problems
                continue
            o = e.get("passport_ordinal")
            if o in by_ord:
                problems.append(f"duplicate passport_ordinal {o}")
            by_ord[o] = e
        for o, e in by_ord.items():
            if not isinstance(o, int) or isinstance(o, bool) or \
                    o < 0 or o >= len(ordered):
                problems.append(f"passport_ordinal {o!r} out of "
                                "range")
                continue
            want = cls._exported_record_sha256(ordered[o])
            if e.get("exported_record_sha256") != want:
                problems.append(
                    f"ordinal {o}: exported_record_sha256 mismatch "
                    "(swapped or altered passport record)")
        return problems[:20]

    # ---------- member-level authorization ----------

    def _record_verdict_status(self, record_key: str, use_case: str,
                               p: Dict[str, Any]) -> Dict[str, Any]:
        res = p["use_case_verdicts"].get(use_case)
        if res is None:
            raise ContractError("RECORD_NOT_FOUND",
                                f"passport lacks verdict for {use_case}")
        restrictions = self._restrictions(res, p, use_case)
        dw_restr = (self.device_window_membership(record_key, use_case)
                    ["conditional_restrictions"])
        return {"verdict": res["verdict"],
                "bucket": VERDICT_BUCKET[res["verdict"]],
                "gating_dimensions":
                    res.get("gating_dimensions", {}),
                "reason_codes": res.get("reason_codes", []),
                "restrictions": restrictions,
                "selection_restrictions": dw_restr}

    def permitted_training_member(
            self, record_key: str, use_case: str,
            granularity: str = "multi_device_bundle",
            acknowledge_conditional=None) -> Dict[str, Any]:
        """Member-level training authorization (3g.4.2 contract).
        See PACKAGE_CONTRACT.md — a selected group never silently
        authorizes every member."""
        self._require_verified()
        self._require_v342("permitted_training_member")
        if use_case not in KNOWN_USE_CASES:
            raise ContractError("USE_CASE_UNKNOWN", use_case)
        if self._is_v346():
            return self._ptm_v346(record_key, use_case, granularity,
                                  acknowledge_conditional)
        if self._is_v345():
            return self._ptm_v345(record_key, use_case, granularity,
                                  acknowledge_conditional)
        if self._is_v344():
            return self._ptm_v344(record_key, use_case, granularity,
                                  acknowledge_conditional)
        if self._is_v343():
            return self._ptm_v343(record_key, use_case, granularity,
                                  acknowledge_conditional)
        granularity = self._sel_granularity(granularity)
        entry = self._index_entry_or_raise(record_key)
        p = self._ensure_passports_ordered()[entry["passport_ordinal"]]
        status = self._record_verdict_status(record_key, use_case, p)

        dw = self.device_window_membership(record_key, use_case)
        membership = {"device_window": dw}
        group_ref = member_label = group_bucket = None
        member_verdict = comp = diag = None
        group_restrictions = []
        multi_device_required = None
        if granularity in GROUP_GRANS_V322:
            mem = self._group_membership(granularity, record_key,
                                         use_case)
            membership[granularity] = mem
            group_ref = mem["group_ref"]
            member_label = mem["member_label"]
            group_bucket = mem["bucket"]
            member_verdict = mem.get("member_verdict")
            group_restrictions = mem.get(
                "conditional_restrictions") or []
            det = mem.get("member_detail") or {}
            comp = det.get("completeness")
            multi_device_required = det.get("multi_device_required")
            if comp is not None and member_label is not None:
                diag = (comp.get("member_diagnostics") or {}).get(
                    member_label)
        else:
            group_bucket = dw["bucket"]
            member_label = self._member_label_for_passport(p)

        denial = None
        ev = status["verdict"]
        needs_ack = False
        if ev == "CONDITIONAL":
            needs_ack = True
        elif ev == "BLOCKED_NOT_ESTABLISHED":
            denial = "VERDICT_BLOCKED"
        elif ev == "INADMISSIBLE":
            denial = "VERDICT_INADMISSIBLE"

        member_qualification = None
        if denial is None:
            if group_bucket in ("blocked_retained", "excluded"):
                denial = "GROUP_NOT_SELECTED"
            elif member_verdict in ("BLOCKED_NOT_ESTABLISHED",
                                    "INADMISSIBLE"):
                denial = "MEMBER_VERDICT_" + member_verdict
            else:
                if member_verdict == "CONDITIONAL" or \
                        group_bucket == "conditional":
                    needs_ack = True
            if denial is None and comp is not None and diag is not None:
                if multi_device_required:
                    if not comp.get("complete"):
                        denial = "GROUP_INCOMPLETE"
                    elif member_label not in \
                            (comp.get("required_members") or []):
                        denial = "MEMBER_NOT_REQUIRED"
                    elif not diag.get("eligible") or \
                            not diag.get("segment_id_unambiguous") or \
                            not (diag.get("sample_coverage") or {}
                                 ).get("coverage_ok"):
                        denial = "MEMBER_NOT_VALID"
                    else:
                        member_qualification = "required_member"
                else:
                    qm = comp.get("qualifying_members") or []
                    mrk = (det.get("member_record_keys") or {}
                           ).get(member_label, [])
                    if member_label in qm and record_key in mrk:
                        member_qualification = "qualifying_member"
                    else:
                        denial = "MEMBER_NOT_QUALIFYING"
            elif granularity == "device_window":
                member_qualification = "record_verdict"
            elif granularity == "temporal_window":
                member_qualification = "member_verdict_only"

        if denial is None and needs_ack and \
                acknowledge_conditional is not True:
            denial = "RESTRICTION_REQUIRED"

        cov = diag.get("sample_coverage") if diag else None
        coverage_basis = (cov or {}).get("coverage_basis")
        retrievable = (
            coverage_basis == "sample_count_and_row_span"
            and (cov or {}).get("row_index_basis_valid", True)
            is not False
            and (cov or {}).get("row_bounds_valid") is not False)

        result = {
            "record_key": record_key,
            "use_case": use_case,
            "granularity": granularity,
            "authorized": denial is None,
            "denial_code": denial,
            "evidence_verdict": ev,
            "selection_bucket": group_bucket or dw["bucket"],
            "group_ref": group_ref,
            "member_label": member_label,
            "member_verdict": member_verdict,
            "member_role": (diag or {}).get("role")
            if diag else None,
            "member_qualification": member_qualification,
            "coverage_basis": coverage_basis,
            "coverage_ok": (cov or {}).get("coverage_ok"),
            "row_bounds_state": (cov or {}).get("row_bounds_state"),
            "row_bounds_valid": (cov or {}).get("row_bounds_valid"),
            "row_index_basis": (cov or {}).get("row_index_basis"),
            "row_index_basis_valid":
                (cov or {}).get("row_index_basis_valid"),
            "exact_row_retrievable": bool(retrievable),
            "restrictions": status["restrictions"],
            "selection_restrictions":
                status["selection_restrictions"] + group_restrictions,
            "reason_codes": status["reason_codes"],
            "acknowledged": acknowledge_conditional is True,
            "notice": ("member-level authorization is contractual, "
                       "not cryptographic; a selected group does not "
                       "authorize every member"),
            "memberships": membership,
        }
        result["package_integrity"] = \
            "VERIFIED" if self._verified else "UNVERIFIED"
        return result

    _KNOWN_BUCKETS = ("selected", "conditional",
                      "blocked_retained", "excluded")

    def _ptm_v343(self, record_key, use_case, granularity,
                  acknowledge_conditional) -> Dict[str, Any]:
        """3g.4.3 fail-closed member authorization (independent
        implementation of the published contract)."""
        granularity = self._sel_granularity(granularity)
        entry = self._index_entry_or_raise(record_key)
        p = self._ensure_passports_ordered()[entry["passport_ordinal"]]
        status = self._record_verdict_status(record_key, use_case, p)

        dw = self.device_window_membership(record_key, use_case)
        membership = {"device_window": dw}
        group_ref = member_label = group_bucket = None
        member_verdict = comp = diag = None
        group_restrictions = []
        bundle_det = None
        det = None
        if granularity in GROUP_GRANS_V322:
            mem = self._group_membership(granularity, record_key,
                                         use_case)
            membership[granularity] = mem
            group_ref = mem["group_ref"]
            member_label = mem["member_label"]
            group_bucket = mem["bucket"]
            member_verdict = mem.get("member_verdict")
            group_restrictions = mem.get(
                "conditional_restrictions") or []
            det = mem.get("member_detail") or {}
            comp = det.get("completeness")
            multi_device_required = det.get("multi_device_required")
            if comp is not None and member_label is not None:
                diag = (comp.get("member_diagnostics") or {}).get(
                    member_label)
            if granularity == "temporal_window":
                bmem = self.bundle_membership(record_key, use_case)
                membership["multi_device_bundle"] = bmem
                bundle_det = bmem.get("member_detail") or {}
                comp = bundle_det.get("completeness")
                multi_device_required = bundle_det.get(
                    "multi_device_required")
                member_label = bmem.get("member_label",
                                        member_label)
                diag = None
                if comp is not None and member_label is not None:
                    diag = (comp.get(
                        "member_diagnostics") or {}).get(
                            member_label)
        else:
            group_bucket = dw["bucket"]
            member_label = self._member_label_for_passport(p)
            multi_device_required = None

        denial = None
        needs_ack = False
        ev = status["verdict"]
        structural = None
        if ev == "CONDITIONAL":
            needs_ack = True
        elif ev == "BLOCKED_NOT_ESTABLISHED":
            denial = "VERDICT_BLOCKED"
        elif ev == "INADMISSIBLE":
            denial = "VERDICT_INADMISSIBLE"

        member_qualification = None
        if denial is None:
            if group_bucket not in self._KNOWN_BUCKETS:
                denial = "SELECTION_MEMBERSHIP_UNAVAILABLE"
                structural = ("group bucket missing/unknown: "
                              f"{group_bucket!r}")
            elif group_bucket in ("blocked_retained", "excluded"):
                denial = "GROUP_NOT_SELECTED"
            elif member_verdict in ("BLOCKED_NOT_ESTABLISHED",
                                    "INADMISSIBLE"):
                denial = "MEMBER_VERDICT_" + member_verdict
            else:
                if member_verdict == "CONDITIONAL" or \
                        group_bucket == "conditional":
                    needs_ack = True
            if denial is None and granularity in GROUP_GRANS_V322:
                if comp is None:
                    denial = "MEMBER_DIAGNOSTICS_UNAVAILABLE"
                    structural = "completeness diagnostics absent"
                elif diag is None:
                    denial = "MEMBER_DIAGNOSTICS_UNAVAILABLE"
                    structural = ("no member_diagnostics entry for "
                                  f"{member_label!r}")
                elif multi_device_required:
                    if "required_members" not in comp:
                        denial = "MEMBER_QUALIFICATION_UNAVAILABLE"
                        structural = ("required_members absent in "
                                      "completeness")
                    elif not comp.get("complete"):
                        denial = "GROUP_INCOMPLETE"
                    elif member_label not in \
                            (comp.get("required_members") or []):
                        denial = "MEMBER_NOT_REQUIRED"
                    elif not diag.get("eligible") or \
                            not diag.get("segment_id_unambiguous") or \
                            not (diag.get("sample_coverage") or {}
                                 ).get("coverage_ok"):
                        denial = "MEMBER_NOT_VALID"
                    else:
                        member_qualification = "required_member"
                else:
                    if "qualifying_members" not in comp:
                        denial = "MEMBER_QUALIFICATION_UNAVAILABLE"
                        structural = ("qualifying_members absent in "
                                      "completeness")
                    else:
                        qm = comp.get("qualifying_members") or []
                        mrk_map = bundle_det.get(
                            "member_record_keys") \
                            if bundle_det is not None else \
                            det.get("member_record_keys")
                        mrk = (mrk_map or {}).get(member_label, [])
                        if member_label in qm and record_key in mrk:
                            member_qualification = "qualifying_member"
                        elif member_label in qm and not mrk_map:
                            denial = "MEMBER_QUALIFICATION_UNAVAILABLE"
                            structural = ("member_record_keys "
                                          "mapping absent")
                        else:
                            denial = "MEMBER_NOT_QUALIFYING"
            elif granularity == "device_window":
                member_qualification = "record_verdict"

        if denial is None and member_qualification is None:
            denial = "MEMBER_QUALIFICATION_UNAVAILABLE"
            structural = ("member qualification could not be "
                          "established")

        if denial is None and needs_ack and \
                acknowledge_conditional is not True:
            denial = "RESTRICTION_REQUIRED"

        cov = diag.get("sample_coverage") if diag else None
        coverage_basis = (cov or {}).get("coverage_basis")
        retrievable = (
            coverage_basis == "sample_count_and_row_span"
            and (cov or {}).get("row_index_basis_valid") is True
            and (cov or {}).get("row_bounds_valid") is True
            and (cov or {}).get("coverage_ok") is True)

        result = {
            "record_key": record_key,
            "use_case": use_case,
            "granularity": granularity,
            "authorized": denial is None,
            "denial_code": denial,
            "structural_detail": structural,
            "evidence_verdict": ev,
            "selection_bucket": group_bucket or dw["bucket"],
            "group_ref": group_ref,
            "member_label": member_label,
            "member_verdict": member_verdict,
            "member_role": (diag or {}).get("role")
            if diag else None,
            "member_qualification": member_qualification,
            "coverage_basis": coverage_basis,
            "coverage_ok": (cov or {}).get("coverage_ok"),
            "row_bounds_state": (cov or {}).get("row_bounds_state"),
            "row_bounds_valid": (cov or {}).get("row_bounds_valid"),
            "row_index_basis": (cov or {}).get("row_index_basis"),
            "row_index_basis_valid":
                (cov or {}).get("row_index_basis_valid"),
            "exact_row_retrievable": bool(retrievable),
            "restrictions": status["restrictions"],
            "selection_restrictions":
                status["selection_restrictions"] + group_restrictions,
            "reason_codes": status["reason_codes"],
            "acknowledged": acknowledge_conditional is True,
            "notice": ("member-level authorization is contractual, "
                       "not cryptographic; a selected group does not "
                       "authorize every member"),
            "memberships": membership,
        }
        result["package_integrity"] = \
            "VERIFIED" if self._verified else "UNVERIFIED"
        return result

    _S_MISSING = "STRUCTURAL_FIELD_MISSING"
    _S_TYPE = "STRUCTURAL_TYPE_INVALID"
    _MV_MISSING = "MEMBER_VERDICT_UNAVAILABLE"
    _MV_INVALID = "MEMBER_VERDICT_INVALID"
    _MV_INCONSISTENT = "MEMBER_VERDICT_INCONSISTENT"

    @staticmethod
    def _is_str_list(v) -> bool:
        return isinstance(v, list) and all(
            isinstance(x, str) and x for x in v) and \
            len(set(v)) == len(v)

    def _ptm_v344(self, record_key, use_case, granularity,
                  acknowledge_conditional) -> Dict[str, Any]:
        """3g.4.4 fail-closed member authorization (independent
        implementation of the published contract)."""
        granularity = self._sel_granularity(granularity)
        entry = self._index_entry_or_raise(record_key)
        p = self._ensure_passports_ordered()[entry["passport_ordinal"]]
        status = self._record_verdict_status(record_key, use_case, p)

        dw = self.device_window_membership(record_key, use_case)
        membership = {"device_window": dw}
        group_ref = member_label = group_bucket = None
        temporal_bucket = temporal_restrictions = None
        bundle_bucket = bundle_restrictions = None
        member_verdict = comp = diag = None
        bundle_det = det = None
        multi_device_required = None
        structural = None
        if granularity in GROUP_GRANS_V322:
            mem = self._group_membership(granularity, record_key,
                                         use_case)
            membership[granularity] = mem
            group_ref = mem["group_ref"]
            member_label = mem["member_label"]
            group_bucket = mem["bucket"]
            member_verdict = mem.get("member_verdict")
            temporal_restrictions = mem.get(
                "conditional_restrictions") or []
            det = mem.get("member_detail") or {}
            comp = det.get("completeness")
            multi_device_required = det.get("multi_device_required")
            if comp is not None and member_label is not None:
                diag = (comp.get("member_diagnostics") or {}).get(
                    member_label)
            if granularity == "temporal_window":
                bmem = self.bundle_membership(record_key, use_case)
                membership["multi_device_bundle"] = bmem
                bundle_bucket = bmem.get("bucket")
                bundle_restrictions = bmem.get(
                    "conditional_restrictions") or []
                bundle_det = bmem.get("member_detail") or {}
                comp = bundle_det.get("completeness")
                multi_device_required = bundle_det.get(
                    "multi_device_required")
                member_label = bmem.get("member_label",
                                        member_label)
                diag = None
                if comp is not None and member_label is not None:
                    diag = (comp.get(
                        "member_diagnostics") or {}).get(
                            member_label)
                temporal_bucket = group_bucket
        else:
            group_bucket = dw["bucket"]
            member_label = self._member_label_for_passport(p)

        denial = None
        needs_ack = False
        ev = status["verdict"]

        def _bucket_gate(bucket, restr, scope):
            nonlocal denial, needs_ack
            if denial is not None:
                return
            if bucket not in self._KNOWN_BUCKETS:
                denial = "SELECTION_MEMBERSHIP_UNAVAILABLE"
                return (f"{scope} bucket missing/unknown: "
                        f"{bucket!r}")
            if bucket in ("blocked_retained", "excluded"):
                denial = "GROUP_NOT_SELECTED"
                return None
            if bucket == "conditional" or restr:
                needs_ack = True
            return None

        if ev == "CONDITIONAL":
            needs_ack = True
        elif ev == "BLOCKED_NOT_ESTABLISHED":
            denial = "VERDICT_BLOCKED"
        elif ev == "INADMISSIBLE":
            denial = "VERDICT_INADMISSIBLE"

        member_qualification = None
        if denial is None:
            if granularity in GROUP_GRANS_V322:
                if member_verdict is None:
                    denial = self._MV_MISSING
                    structural = "member_verdict absent"
                elif member_verdict not in VERDICT_BUCKET:
                    denial = self._MV_INVALID
                    structural = (f"unknown member_verdict "
                                  f"{member_verdict!r}")
                elif member_verdict != ev:
                    denial = self._MV_INCONSISTENT
                    structural = (f"member_verdict {member_verdict!r}"
                                  f" != passport verdict {ev!r}")
            if denial is None and granularity in GROUP_GRANS_V322:
                sd = _bucket_gate(group_bucket,
                                  temporal_restrictions, granularity)
                if sd:
                    structural = sd
                if denial is None and granularity == \
                        "temporal_window":
                    sd = _bucket_gate(bundle_bucket,
                                      bundle_restrictions,
                                      "multi_device_bundle")
                    if sd:
                        structural = sd
            if denial is None and member_verdict in (
                    "BLOCKED_NOT_ESTABLISHED", "INADMISSIBLE"):
                denial = "MEMBER_VERDICT_" + member_verdict
            elif denial is None and (member_verdict == "CONDITIONAL"
                                     or group_bucket == "conditional"
                                     or bundle_bucket == "conditional"):
                needs_ack = True

            if denial is None and granularity in GROUP_GRANS_V322:
                if comp is None or not isinstance(comp, dict):
                    denial = "MEMBER_DIAGNOSTICS_UNAVAILABLE"
                    structural = "completeness diagnostics absent"
                elif diag is None or not isinstance(diag, dict):
                    denial = "MEMBER_DIAGNOSTICS_UNAVAILABLE"
                    structural = ("no member_diagnostics entry for "
                                  f"{member_label!r}")
                elif not isinstance(multi_device_required, bool):
                    denial = self._S_TYPE
                    structural = (
                        "multi_device_required missing or not a "
                        f"bool: {multi_device_required!r}")
                elif comp.get("complete") is not True:
                    denial = "GROUP_INCOMPLETE"
                elif diag.get("eligible") is not True or \
                        diag.get("segment_id_unambiguous") \
                        is not True or \
                        (diag.get("sample_coverage") or {}
                         ).get("coverage_ok") is not True:
                    denial = "MEMBER_NOT_VALID"
                elif multi_device_required:
                    if "required_members" not in comp:
                        denial = self._S_MISSING
                        structural = ("required_members absent in "
                                      "completeness")
                    elif not self._is_str_list(
                            comp.get("required_members")):
                        denial = self._S_TYPE
                        structural = ("required_members not a list "
                                      "of unique labels")
                    elif comp.get("complete") is not True:
                        denial = "GROUP_INCOMPLETE"
                    elif member_label not in comp["required_members"]:
                        denial = "MEMBER_NOT_REQUIRED"
                    else:
                        member_qualification = "required_member"
                else:
                    if "qualifying_members" not in comp:
                        denial = self._S_MISSING
                        structural = ("qualifying_members absent in "
                                      "completeness")
                    elif not self._is_str_list(
                            comp.get("qualifying_members")):
                        denial = self._S_TYPE
                        structural = ("qualifying_members not a "
                                      "list of unique labels")
                    else:
                        qm = comp["qualifying_members"]
                        mrk_map = bundle_det.get(
                            "member_record_keys") \
                            if bundle_det is not None else \
                            det.get("member_record_keys")
                        if not isinstance(mrk_map, dict):
                            denial = self._S_TYPE
                            structural = ("member_record_keys "
                                          "not a mapping")
                        else:
                            keys = mrk_map.get(member_label)
                            if keys is None:
                                denial = self._S_MISSING
                                structural = (
                                    "member_record_keys lacks "
                                    f"{member_label!r}")
                            elif not self._is_str_list(keys):
                                denial = self._S_TYPE
                                structural = (
                                    "member_record_keys entry not "
                                    "a list of unique record keys")
                            elif keys.count(record_key) != 1:
                                denial = self._S_TYPE
                                structural = (
                                    "record_key occurs "
                                    f"{keys.count(record_key)}x "
                                    "in member_record_keys")
                            elif member_label in qm:
                                member_qualification = \
                                    "qualifying_member"
                            else:
                                denial = "MEMBER_NOT_QUALIFYING"
            elif granularity == "device_window":
                member_qualification = "record_verdict"

        if denial is None and member_qualification is None:
            denial = "MEMBER_QUALIFICATION_UNAVAILABLE"
            structural = ("member qualification could not be "
                          "established")

        if denial is None and needs_ack and \
                acknowledge_conditional is not True:
            denial = "RESTRICTION_REQUIRED"

        cov = diag.get("sample_coverage") if diag else None
        cov = cov if isinstance(cov, dict) else {}
        retrievable = bool(cov) and \
            self._coverage_retrieval_gate_strict(cov) is None

        group_restrictions = (temporal_restrictions or []) + \
            (bundle_restrictions or [])
        result = {
            "record_key": record_key,
            "use_case": use_case,
            "granularity": granularity,
            "authorized": denial is None,
            "denial_code": denial,
            "structural_detail": structural,
            "evidence_verdict": ev,
            "selection_bucket": group_bucket or dw["bucket"],
            "group_ref": group_ref,
            "member_label": member_label,
            "member_verdict": member_verdict,
            "member_role": (diag or {}).get("role")
            if diag else None,
            "member_qualification": member_qualification,
            "coverage_basis": cov.get("coverage_basis"),
            "coverage_ok": cov.get("coverage_ok"),
            "row_bounds_state": cov.get("row_bounds_state"),
            "row_bounds_valid": cov.get("row_bounds_valid"),
            "row_index_basis": cov.get("row_index_basis"),
            "row_index_basis_valid": cov.get("row_index_basis_valid"),
            "exact_row_retrievable": retrievable,
            "restrictions": status["restrictions"],
            "restrictions_by_scope": {
                "record": status["restrictions"],
                "device_window": dw.get(
                    "conditional_restrictions") or [],
                "temporal_window": temporal_restrictions or [],
                "multi_device_bundle": bundle_restrictions or [],
            },
            "selection_restrictions":
                status["selection_restrictions"] + group_restrictions,
            "reason_codes": status["reason_codes"],
            "acknowledged": acknowledge_conditional is True,
            "notice": ("member-level authorization is contractual, "
                       "not cryptographic; a selected group does not "
                       "authorize every member"),
            "memberships": membership,
        }
        if granularity == "temporal_window":
            result["temporal_bucket"] = temporal_bucket
            result["bundle_bucket"] = bundle_bucket
        result["package_integrity"] = \
            "VERIFIED" if self._verified else "UNVERIFIED"
        return result

    def _ptm_v345(self, record_key, use_case, granularity,
                  acknowledge_conditional) -> Dict[str, Any]:
        """3g.4.5 fail-closed member authorization (independent
        implementation of the published contract).

        Device-window bucket is enforced for every granularity;
        member_record_keys and diagnostic record_keys validated for
        both multi_device_required branches; restriction scopes
        reported exactly."""
        granularity = self._sel_granularity(granularity)
        entry = self._index_entry_or_raise(record_key)
        p = self._ensure_passports_ordered()[entry["passport_ordinal"]]
        status = self._record_verdict_status(record_key, use_case, p)

        dw = self.device_window_membership(record_key, use_case)
        membership = {"device_window": dw}
        group_ref = member_label = group_bucket = None
        temporal_bucket = temporal_restrictions = None
        bundle_bucket = bundle_restrictions = None
        member_verdict = comp = diag = None
        bundle_det = det = None
        multi_device_required = None
        structural = None
        if granularity in GROUP_GRANS_V322:
            mem = self._group_membership(granularity, record_key,
                                         use_case)
            membership[granularity] = mem
            group_ref = mem["group_ref"]
            member_label = mem["member_label"]
            group_bucket = mem["bucket"]
            member_verdict = mem.get("member_verdict")
            det = mem.get("member_detail") or {}
            comp = det.get("completeness")
            multi_device_required = det.get("multi_device_required")
            if comp is not None and member_label is not None:
                diag = (comp.get("member_diagnostics") or {}).get(
                    member_label)
            if granularity == "temporal_window":
                temporal_bucket = group_bucket
                temporal_restrictions = mem.get(
                    "conditional_restrictions") or []
                bmem = self.bundle_membership(record_key, use_case)
                membership["multi_device_bundle"] = bmem
                bundle_bucket = bmem.get("bucket")
                bundle_restrictions = bmem.get(
                    "conditional_restrictions") or []
                bundle_det = bmem.get("member_detail") or {}
                comp = bundle_det.get("completeness")
                multi_device_required = bundle_det.get(
                    "multi_device_required")
                member_label = bmem.get("member_label",
                                        member_label)
                diag = None
                if comp is not None and member_label is not None:
                    diag = (comp.get(
                        "member_diagnostics") or {}).get(
                            member_label)
            else:
                bundle_bucket = group_bucket
                bundle_restrictions = mem.get(
                    "conditional_restrictions") or []
        else:
            group_bucket = dw["bucket"]
            member_label = self._member_label_for_passport(p)

        dw_bucket = dw["bucket"]
        dw_restrictions = dw.get("conditional_restrictions") or []

        denial = None
        needs_ack = False
        ev = status["verdict"]

        def _bucket_gate(bucket, restr, scope):
            nonlocal denial, needs_ack
            if denial is not None:
                return None
            if bucket not in self._KNOWN_BUCKETS:
                denial = "SELECTION_MEMBERSHIP_UNAVAILABLE"
                return (f"{scope} bucket missing/unknown: "
                        f"{bucket!r}")
            if bucket in ("blocked_retained", "excluded"):
                denial = "GROUP_NOT_SELECTED"
                return None
            if bucket == "conditional" or restr:
                needs_ack = True
            return None

        if ev == "CONDITIONAL":
            needs_ack = True
        elif ev == "BLOCKED_NOT_ESTABLISHED":
            denial = "VERDICT_BLOCKED"
        elif ev == "INADMISSIBLE":
            denial = "VERDICT_INADMISSIBLE"

        member_qualification = None
        if denial is None:
            if granularity in GROUP_GRANS_V322:
                if member_verdict is None:
                    denial = self._MV_MISSING
                    structural = "member_verdict absent"
                elif member_verdict not in VERDICT_BUCKET:
                    denial = self._MV_INVALID
                    structural = (f"unknown member_verdict "
                                  f"{member_verdict!r}")
                elif member_verdict != ev:
                    denial = self._MV_INCONSISTENT
                    structural = (f"member_verdict {member_verdict!r}"
                                  f" != passport verdict {ev!r}")
            sd = _bucket_gate(dw_bucket, dw_restrictions,
                              "device_window")
            if sd:
                structural = sd
            if denial is None and granularity in GROUP_GRANS_V322:
                if granularity == "temporal_window":
                    sd = _bucket_gate(temporal_bucket,
                                      temporal_restrictions,
                                      "temporal_window")
                    if sd:
                        structural = sd
                    if denial is None:
                        sd = _bucket_gate(bundle_bucket,
                                          bundle_restrictions,
                                          "multi_device_bundle")
                        if sd:
                            structural = sd
                else:
                    sd = _bucket_gate(bundle_bucket,
                                      bundle_restrictions,
                                      "multi_device_bundle")
                    if sd:
                        structural = sd

            if denial is None and member_verdict in (
                    "BLOCKED_NOT_ESTABLISHED", "INADMISSIBLE"):
                denial = "MEMBER_VERDICT_" + member_verdict
            elif denial is None and (member_verdict == "CONDITIONAL"
                                     or dw_bucket == "conditional"
                                     or temporal_bucket == "conditional"
                                     or bundle_bucket == "conditional"):
                needs_ack = True

            if denial is None and granularity in GROUP_GRANS_V322:
                if comp is None or not isinstance(comp, dict):
                    denial = "MEMBER_DIAGNOSTICS_UNAVAILABLE"
                    structural = "completeness diagnostics absent"
                elif diag is None or not isinstance(diag, dict):
                    denial = "MEMBER_DIAGNOSTICS_UNAVAILABLE"
                    structural = ("no member_diagnostics entry for "
                                  f"{member_label!r}")
                elif not isinstance(multi_device_required, bool):
                    denial = self._S_TYPE
                    structural = (
                        "multi_device_required missing or not a "
                        f"bool: {multi_device_required!r}")
                elif comp.get("complete") is not True:
                    denial = "GROUP_INCOMPLETE"
                elif diag.get("eligible") is not True or \
                        diag.get("segment_id_unambiguous") \
                        is not True or \
                        (diag.get("sample_coverage") or {}
                         ).get("coverage_ok") is not True:
                    denial = "MEMBER_NOT_VALID"
                else:
                    mrk_map = (bundle_det.get("member_record_keys")
                               if bundle_det is not None else
                               det.get("member_record_keys"))
                    ref_ok = False
                    if not isinstance(mrk_map, dict):
                        denial = self._S_TYPE
                        structural = ("member_record_keys "
                                      "not a mapping")
                    else:
                        keys = mrk_map.get(member_label)
                        if keys is None:
                            denial = self._S_MISSING
                            structural = (
                                "member_record_keys lacks "
                                f"{member_label!r}")
                        elif not self._is_str_list(keys):
                            denial = self._S_TYPE
                            structural = (
                                "member_record_keys entry not "
                                "a list of unique record keys")
                        elif keys.count(record_key) != 1:
                            denial = self._S_TYPE
                            structural = (
                                "record_key occurs "
                                f"{keys.count(record_key)}x "
                                "in member_record_keys")
                        else:
                            drk = diag.get("record_keys")
                            if drk is None:
                                denial = self._S_MISSING
                                structural = (
                                    "member_diagnostics "
                                    "record_keys absent")
                            elif not self._is_str_list(drk):
                                denial = self._S_TYPE
                                structural = (
                                    "member_diagnostics "
                                    "record_keys not a list of "
                                    "unique record keys")
                            elif set(drk) != set(keys):
                                denial = self._AMBIG
                                structural = (
                                    "member_diagnostics "
                                    "record_keys disagree with "
                                    "member_record_keys")
                            elif drk.count(record_key) != 1:
                                denial = self._S_TYPE
                                structural = (
                                    "record_key occurs "
                                    f"{drk.count(record_key)}x "
                                    "in diagnostic record_keys")
                            else:
                                ref_ok = True
                    if denial is None and ref_ok:
                        if multi_device_required:
                            if "required_members" not in comp:
                                denial = self._S_MISSING
                                structural = (
                                    "required_members absent in "
                                    "completeness")
                            elif not self._is_str_list(
                                    comp.get("required_members")):
                                denial = self._S_TYPE
                                structural = (
                                    "required_members not a list "
                                    "of unique labels")
                            elif member_label not in \
                                    comp["required_members"]:
                                denial = "MEMBER_NOT_REQUIRED"
                            else:
                                member_qualification = \
                                    "required_member"
                        else:
                            if "qualifying_members" not in comp:
                                denial = self._S_MISSING
                                structural = (
                                    "qualifying_members absent "
                                    "in completeness")
                            elif not self._is_str_list(
                                    comp.get("qualifying_members")):
                                denial = self._S_TYPE
                                structural = (
                                    "qualifying_members not a "
                                    "list of unique labels")
                            elif member_label in \
                                    comp["qualifying_members"]:
                                member_qualification = \
                                    "qualifying_member"
                            else:
                                denial = "MEMBER_NOT_QUALIFYING"
            elif granularity == "device_window":
                member_qualification = "record_verdict"

        if denial is None and member_qualification is None:
            denial = "MEMBER_QUALIFICATION_UNAVAILABLE"
            structural = ("member qualification could not be "
                          "established")

        if denial is None and needs_ack and \
                acknowledge_conditional is not True:
            denial = "RESTRICTION_REQUIRED"

        cov = diag.get("sample_coverage") if diag else None
        cov = cov if isinstance(cov, dict) else {}
        retrievable = bool(cov) and \
            self._coverage_retrieval_gate_strict(cov) is None

        result = {
            "record_key": record_key,
            "use_case": use_case,
            "granularity": granularity,
            "authorized": denial is None,
            "denial_code": denial,
            "structural_detail": structural,
            "evidence_verdict": ev,
            "selection_bucket": group_bucket or dw_bucket,
            "device_window_bucket": dw_bucket,
            "group_ref": group_ref,
            "member_label": member_label,
            "member_verdict": member_verdict,
            "member_role": (diag or {}).get("role")
            if diag else None,
            "member_qualification": member_qualification,
            "coverage_basis": cov.get("coverage_basis"),
            "coverage_ok": cov.get("coverage_ok"),
            "row_bounds_state": cov.get("row_bounds_state"),
            "row_bounds_valid": cov.get("row_bounds_valid"),
            "row_index_basis": cov.get("row_index_basis"),
            "row_index_basis_valid": cov.get("row_index_basis_valid"),
            "exact_row_retrievable": retrievable,
            "restrictions": status["restrictions"],
            "restrictions_by_scope": {
                "record": status["restrictions"],
                "device_window": dw_restrictions,
                "temporal_window": temporal_restrictions or [],
                "multi_device_bundle": bundle_restrictions or [],
            },
            "selection_restrictions":
                status["selection_restrictions"] +
                (temporal_restrictions or []) +
                (bundle_restrictions or []),
            "reason_codes": status["reason_codes"],
            "acknowledged": acknowledge_conditional is True,
            "notice": ("member-level authorization is contractual, "
                       "not cryptographic; a selected group does not "
                       "authorize every member; the device-window "
                       "bucket is always enforced"),
            "memberships": membership,
        }
        if granularity == "temporal_window":
            result["temporal_bucket"] = temporal_bucket
            result["bundle_bucket"] = bundle_bucket
        elif granularity == "multi_device_bundle":
            result["bundle_bucket"] = bundle_bucket
        result["package_integrity"] = \
            "VERIFIED" if self._verified else "UNVERIFIED"
        return result

    def _ptm_v346(self, record_key, use_case, granularity,
                  acknowledge_conditional) -> Dict[str, Any]:
        """3g.4.6 member authorization: identical evidence gates to
        3g.4.5 plus complete bucket-partition validation via the
        strict membership resolvers."""
        return self._ptm_v345(record_key, use_case, granularity,
                              acknowledge_conditional)

    @staticmethod
    def _member_label_for_passport(p: Dict[str, Any]) -> str:
        scope = p.get("scope") or {}
        return f"{scope.get('device')}/{scope.get('stream')}"

    # ---------- record-key exact retrieval ----------

    def retrieve_record(self, record_key: str, use_case: str,
                        source_resolver: Optional[Callable] = None,
                        acknowledge_conditional=None) -> Dict[str, Any]:
        """Exact source-segment retrieval for a record_key (3g.4.2).
        Applies the verdict gate plus the v3.2.2 coverage gate:
        sample_count_only returns ROW_SPAN_UNAVAILABLE."""
        self._require_verified()
        self._require_v342("retrieve_record")
        if use_case not in KNOWN_USE_CASES:
            raise ContractError("USE_CASE_UNKNOWN", use_case)
        entry = self._index_entry_or_raise(record_key)
        p = self._ensure_passports_ordered()[entry["passport_ordinal"]]
        sid = entry.get("segment_id")
        label = sid if isinstance(sid, str) and sid else record_key

        res = p["use_case_verdicts"].get(use_case)
        if res is None:
            raise ContractError("RECORD_NOT_FOUND",
                                f"passport lacks verdict for {use_case}")
        verdict = res["verdict"]
        restrictions = self._restrictions(res, p, use_case)
        dw_restr = self.device_window_membership(
            record_key, use_case)["conditional_restrictions"]
        if verdict == "CONDITIONAL":
            if acknowledge_conditional is not True:
                raise RestrictionRequired(
                    f"{label} CONDITIONAL for {use_case}; literal "
                    "True acknowledgement required",
                    restrictions + dw_restr)
        elif verdict == "BLOCKED_NOT_ESTABLISHED":
            raise VerdictDenied(
                "VERDICT_BLOCKED",
                "mandatory evidence NOT_ASSESSED; evidence-coverage "
                "statement, NOT physical failure")
        elif verdict == "INADMISSIBLE":
            raise VerdictDenied(
                "VERDICT_INADMISSIBLE",
                "demonstrated evidence failure for this purpose")

        coverage = self._coverage_for_record(record_key, use_case)
        return self._retrieve_rows(
            p, label, use_case, verdict, res, source_resolver,
            acknowledge_conditional, coverage=coverage,
            record_key=record_key)

    def retrieve_training_record(
            self, record_key: str, use_case: str,
            granularity: str,
            source_resolver: Optional[Callable] = None,
            acknowledge_conditional=None) -> Dict[str, Any]:
        """3g.4.3 training-authorized retrieval: same member
        authorization as permitted_training_member with explicit
        granularity; denial returns a typed non-retrievable result."""
        self._require_verified()
        if not self._strict_gate_pkg():
            raise ContractError(
                "UNSUPPORTED_SELECTION_POLICY",
                "retrieve_training_record requires package "
                "contract 3g.4.3+")
        if use_case not in KNOWN_USE_CASES:
            raise ContractError("USE_CASE_UNKNOWN", use_case)
        if granularity not in ALL_GRANS_V322:
            raise ContractError(
                "GRANULARITY_UNKNOWN",
                f"granularity {granularity!r} not in "
                f"{ALL_GRANS_V322}; training retrieval fails "
                "closed without an explicit selection granularity")
        try:
            authz = self.permitted_training_member(
                record_key, use_case, granularity,
                acknowledge_conditional=acknowledge_conditional)
        except ContractError as e:
            if not self._is_v346():
                raise
            # 3g.4.6: typed membership/partition errors surface as
            # authorization errors, never row retrieval
            return self._retrieval_error(
                e.code, str(e),
                detail={"denial_code": e.code})
        if not authz.get("authorized"):
            return self._retrieval_error(
                "TRAINING_AUTHORIZATION_DENIED",
                f"member authorization denied for {record_key} "
                f"({use_case}, {granularity}): "
                f"{authz.get('denial_code')}",
                detail={"denial_code": authz.get("denial_code"),
                        "structural_detail":
                            authz.get("structural_detail"),
                        "authorization": authz})
        out = self.retrieve_record(record_key, use_case,
                                   source_resolver,
                                   acknowledge_conditional)
        retrieved = (out.get("status") != "RETRIEVAL_ERROR"
                     if self._is_v345() or self._is_v346()
                     else out.get("status") == "RETRIEVED")
        if retrieved:
            out["retrieval_class"] = "training_authorized"
            out["authorization"] = authz
            if self._is_v345() or self._is_v346():
                out["restrictions_by_scope"] = \
                    authz.get("restrictions_by_scope")
                out["all_restrictions"] = \
                    (authz.get("restrictions") or []) + \
                    (authz.get("selection_restrictions") or [])
            else:
                out["restrictions_by_scope"] = {
                    "record": authz.get("restrictions") or [],
                    "selection":
                        authz.get("selection_restrictions") or []}
        return out
