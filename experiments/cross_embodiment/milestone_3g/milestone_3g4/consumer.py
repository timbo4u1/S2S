"""Milestone 3G.4 — read-only reference consumer for s2s_foundation_package.

Standard library only. The consumer NEVER mutates package data, never
reports an unavailable source as verified, never upgrades a verdict,
and never presents candidate transitions or G_obs adjacency as
supported action edges. Restriction enforcement is contractual, not
cryptographic — see PACKAGE_CONTRACT.md.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from experiments.cross_embodiment.milestone_3g.milestone_3g4 import (
    export, recordindex, rowmaps)

PACKAGE_CONTRACT_VERSION = "3g.4.6"
SUPPORTED_PACKAGE_VERSIONS = {"3g.4.0", "3g.4.1", "3g.4.2", "3g.4.3", "3g.4.4", "3g.4.5", "3g.4.6"}
# Exact schema allowlist — no prefix matching. Unknown versions are
# rejected; old evidence is never reinterpreted under new semantics.
SUPPORTED_ARTIFACT_SCHEMAS = {
    "3g.2.0",
    "3g.2.selection.v1",
    "3g.2.selection.v3.2.2",
    "3g.3.0/temporal_nodes_v1",
    "3g.3.0/temporal_edges_v1",
    "3g.3.0/action_transition_candidates_v1",
    "3g.3.0/action_transition_graph_v1",
    "report_v1",
    "manifest_v2",
    "manifest_v3",
    "manifest_v4",
    "3g.4.0/source_pointers_v1",
    "3g.4.1/source_row_map_v1",
    "3g.4.2/passport_record_index_v1",
    "3g.4.3/passport_record_index_v2",
}
SOURCE_POINTERS_REL = "SOURCE_POINTERS.json"
ROW_MAP_SUFFIX = "source_row_maps_v1.json"

USE_CASES = ("inertial_movement_pretraining", "human_activity_learning",
             "action_sequence_learning", "robot_behavior_cloning",
             "contact_aware_manipulation")

VERDICTS = ("ADMISSIBLE", "CONDITIONAL", "BLOCKED_NOT_ESTABLISHED",
            "INADMISSIBLE")

# Mirrors selection.POLICY 3g.2.selection.v1 CONDITIONAL_RESTRICTIONS.
# Duplicated deliberately: the consumer must not depend on internal
# project modules.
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
USE_CASE_MANDATORY = {
    "inertial_movement_pretraining":
        ("provenance", "temporal_integrity", "physical_validity"),
    "human_activity_learning":
        ("provenance", "temporal_integrity", "physical_validity",
         "semantic_observability"),
    "action_sequence_learning":
        ("provenance", "temporal_integrity", "physical_validity",
         "semantic_observability", "compositional_evidence"),
    "robot_behavior_cloning":
        ("provenance", "temporal_integrity", "physical_validity",
         "semantic_observability", "compositional_evidence"),
    "contact_aware_manipulation":
        ("provenance", "temporal_integrity", "physical_validity",
         "semantic_observability", "compositional_evidence"),
}
VERDICT_TO_BUCKET = {"ADMISSIBLE": "selected",
                     "CONDITIONAL": "conditional",
                     "BLOCKED_NOT_ESTABLISHED": "blocked_retained",
                     "INADMISSIBLE": "excluded"}


class PackageError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class RestrictionError(PackageError):
    def __init__(self, code: str, message: str,
                 restrictions: Optional[List[str]] = None):
        super().__init__(code, message)
        self.restrictions = restrictions or []


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _reject_symlink_components(root: Path, rel_parts) -> None:
    """Reject any symlink among the existing components of a
    package-relative path, without following it."""
    probe = root
    for part in rel_parts:
        probe = probe / part
        if probe.is_symlink():
            raise PackageError(
                "UNSAFE_PATH",
                f"symlink component in artifact path: {part!r}")


def _safe_join(root: Path, rel: str) -> Path:
    """Resolve a package-relative path; reject absolute paths, '..'
    traversal, symlink components, and anything resolving outside the
    canonical package root."""
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        raise PackageError("UNSAFE_PATH",
                           f"artifact path escapes package: {rel!r}")
    _reject_symlink_components(root, p.parts)
    resolved = (root / p).resolve()
    if resolved != root and root not in resolved.parents:
        raise PackageError("UNSAFE_PATH",
                           f"artifact path resolves outside package: "
                           f"{rel!r}")
    return resolved


class FoundationPackage:
    """Read-only handle to a verified s2s_foundation_package."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self._verified = False
        self._manifest: Optional[Dict[str, Any]] = None
        self._source_pointers: Optional[Dict[str, Any]] = None
        self._passports: Optional[Dict[str, Dict[str, Any]]] = None
        self._edges_out: Optional[Dict[str, List[Dict[str, Any]]]] = None
        self._edges_in: Optional[Dict[str, List[Dict[str, Any]]]] = None
        self._candidates: Optional[List[Dict[str, Any]]] = None
        self._g_act_edges: Optional[List[Dict[str, Any]]] = None
        self._gap_nodes: Optional[Dict[str, Dict[str, Any]]] = None
        self._views_index: Optional[Dict[str, Any]] = None
        self._row_maps: Optional[Dict[str, Any]] = None
        # v3.2.2 (3g.4.2) lazy state — the ~694 MB selection artifact
        # is loaded at most once per handle, on first v3.2.2 query.
        self._selection_v322: Optional[Dict[str, Any]] = None
        self._passports_ordered: Optional[List[Dict[str, Any]]] = None
        self._record_index: Optional[List[Dict[str, Any]]] = None
        self._ri_by_key: Dict[str, Dict[str, Any]] = {}
        self._ri_by_sid: Dict[str, List[Dict[str, Any]]] = {}
        self._sel_rev: Dict[Any, Any] = {}
        self._dw_rev: Dict[str, Dict[str, str]] = {}
        self._index_is_v2 = False

    # ---------------- open / verify ----------------

    @classmethod
    def open(cls, path, verify: bool = True) -> "FoundationPackage":
        pkg = cls(Path(path))
        manifest_path = pkg.root / "manifest.json"
        if not manifest_path.exists():
            raise PackageError("MANIFEST_MISSING",
                               f"no manifest.json in {pkg.root}")
        manifest = json.loads(manifest_path.read_text())
        ver = manifest.get("package_contract_version")
        if ver not in SUPPORTED_PACKAGE_VERSIONS:
            raise PackageError(
                "UNSUPPORTED_PACKAGE_VERSION",
                f"package_contract_version {ver!r} not in "
                f"{sorted(SUPPORTED_PACKAGE_VERSIONS)}")
        pkg._manifest = manifest
        for art in manifest.get("artifacts", []):
            schema = str(art.get("schema", ""))
            if schema not in SUPPORTED_ARTIFACT_SCHEMAS:
                raise PackageError(
                    "UNSUPPORTED_SCHEMA_VERSION",
                    f"artifact {art.get('path')!r} schema {schema!r}")
        sp = pkg.root / SOURCE_POINTERS_REL
        if not sp.is_file():
            raise PackageError("SOURCE_POINTERS_MISSING",
                               "SOURCE_POINTERS.json absent")
        pkg._source_pointers = json.loads(sp.read_text())
        problems = export.validate_source_pointers(pkg._source_pointers)
        if problems:
            raise PackageError("SOURCE_POINTERS_INVALID",
                               "; ".join(problems))
        pinned = {a.get("path") for a in manifest.get("artifacts", [])}
        if SOURCE_POINTERS_REL not in pinned:
            raise PackageError(
                "MANIFEST_INCOMPLETE",
                "SOURCE_POINTERS.json is not a hash-pinned manifest "
                "artifact")
        if verify:
            pkg.verify_integrity()
        return pkg

    def _require_verified(self) -> None:
        """Data retrieval is denied until package integrity is
        verified. Diagnostic inspection remains available but is
        labelled UNVERIFIED."""
        if not self._verified:
            raise PackageError(
                "PACKAGE_UNVERIFIED",
                "package integrity not verified; call "
                "verify_integrity() or open(verify=True) before any "
                "data retrieval")

    def _integrity_label(self) -> str:
        return "VERIFIED" if self._verified else "UNVERIFIED"

    @staticmethod
    def _tag(result: Dict[str, Any], pkg: "FoundationPackage"
             ) -> Dict[str, Any]:
        out = dict(result)
        out["package_integrity"] = pkg._integrity_label()
        return out

    def verify_integrity(self) -> Dict[str, Any]:
        """Re-hash every manifest artifact; raise on mismatch."""
        results = []
        for art in self._manifest["artifacts"]:
            target = _safe_join(self.root, art["path"])
            if not target.exists():
                raise PackageError("ARTIFACT_MISSING",
                                   f"{art['path']} listed but absent")
            if target.is_symlink():
                raise PackageError("UNSAFE_PATH",
                                   f"artifact is a symlink: "
                                   f"{art['path']}")
            actual = _sha256(target)
            if actual != art["sha256"]:
                raise PackageError(
                    "PACKAGE_HASH_MISMATCH",
                    f"{art['path']}: {actual} != {art['sha256']}")
            results.append({"path": art["path"], "sha256": actual,
                            "ok": True})
        self._verified = True
        return {"ok": True, "artifacts": results}

    # ---------------- metadata ----------------

    def metadata(self) -> Dict[str, Any]:
        return dict(self._manifest)

    def source_pointers(self) -> Dict[str, Any]:
        return dict(self._source_pointers or {})

    # ---------------- lazy indexes ----------------

    def _iter_jsonl(self, rel: str) -> Iterable[Dict[str, Any]]:
        path = _safe_join(self.root, rel)
        if not path.exists():
            raise PackageError("ARTIFACT_MISSING", rel)
        op = gzip.open if str(path).endswith(".gz") else open
        with op(path, "rt") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    def _artifact_path(self, suffix: str) -> str:
        for art in self._manifest["artifacts"]:
            if art["path"].endswith(suffix):
                return art["path"]
        raise PackageError("ARTIFACT_MISSING",
                           f"no artifact ending {suffix!r}")

    def _ensure_passports(self):
        if self._passports is None:
            self._passports = {}
            for p in self._iter_jsonl(self._artifact_path(
                    "passports_v2.jsonl.gz")):
                self._passports[p["segment_id"]] = p
        return self._passports

    def _ensure_edges(self):
        if self._edges_out is None:
            self._edges_out, self._edges_in = {}, {}
            for e in self._iter_jsonl(self._artifact_path(
                    "observed_sequence_edges_v1.jsonl.gz")):
                self._edges_out.setdefault(e["src"], []).append(e)
                self._edges_in.setdefault(e["dst"], []).append(e)
        return self._edges_out, self._edges_in

    def _ensure_candidates(self):
        if self._candidates is None:
            self._candidates = list(self._iter_jsonl(self._artifact_path(
                "action_transition_candidates_v1.jsonl.gz")))
        return self._candidates

    def _ensure_g_act(self):
        if self._g_act_edges is None:
            doc = json.loads(_safe_join(
                self.root,
                self._artifact_path("action_transition_graph_v1.json")
            ).read_text())
            self._g_act_edges = doc.get("edges", [])
        return self._g_act_edges

    def _ensure_gap_nodes(self):
        if self._gap_nodes is None:
            self._gap_nodes = {}
            for n in self._iter_jsonl(self._artifact_path(
                    "observed_sequence_nodes_v1.jsonl.gz")):
                if n["node_kind"] == "gap_node":
                    self._gap_nodes[n["node_id"]] = n
        return self._gap_nodes

    def _ensure_views_index(self):
        if self._views_index is None:
            doc = json.loads(_safe_join(
                self.root,
                self._artifact_path("corpus_views_v2.json")).read_text())
            idx = {}
            for gran, gdoc in doc.items():
                if not isinstance(gdoc, dict) or "views" not in gdoc:
                    continue
                for uc, v in gdoc["views"].items():
                    for bucket, b in v.get("buckets", {}).items():
                        for rid in b.get("ids", []):
                            idx.setdefault(rid, []).append(
                                {"granularity": gran, "use_case": uc,
                                 "bucket": bucket})
            self._views_index = idx
        return self._views_index

    # ---------------- resolution ----------------

    def resolve(self, ref: str) -> Dict[str, Any]:
        """Resolve a stable identifier to its record(s)."""
        if self._v322_supported():
            v322 = self._resolve_v322_ref(ref)
            if v322 is not None:
                return self._tag(v322, self)
        passports = self._ensure_passports()
        if ref in passports:
            return self._tag({"kind": "evidence_passport", "ref": ref,
                              "record": passports[ref]}, self)
        gaps = self._ensure_gap_nodes()
        if ref in gaps:
            return self._tag({"kind": "gap_node", "ref": ref,
                              "record": gaps[ref]}, self)
        for e in self._edges_out_flat():
            if e["edge_id"] == ref:
                return self._tag({"kind": "observed_sequence_edge",
                                  "ref": ref, "record": e}, self)
        for c in self._ensure_candidates():
            if c["candidate_id"] == ref:
                return self._tag({"kind": "transition_candidate",
                                  "ref": ref, "record": c}, self)
        views = self._ensure_views_index()
        if ref in views:
            return self._tag({"kind": "view_reference", "ref": ref,
                              "memberships": views[ref]}, self)
        raise PackageError("RECORD_NOT_FOUND", f"unresolvable ref {ref!r}")

    def _edges_out_flat(self):
        out, _ = self._ensure_edges()
        return [e for es in out.values() for e in es]

    # ---------------- passports & verdicts ----------------

    def passport(self, segment_id: str) -> Dict[str, Any]:
        if self._v322_supported():
            # v3.2.2 packages resolve segment_id through the
            # authoritative record index: ambiguous IDs raise a typed
            # error instead of silently picking one record.
            p = self._passport_for_segment_v322(segment_id)
        else:
            p = self._ensure_passports().get(segment_id)
        if p is None:
            raise PackageError("RECORD_NOT_FOUND",
                               f"no passport {segment_id!r}")
        out = dict(p)
        out["package_integrity"] = self._integrity_label()
        return out

    def use_case_verdict(self, segment_id: str, uc: str) -> Dict[str, Any]:
        if uc not in USE_CASES:
            raise PackageError("USE_CASE_UNKNOWN", f"unknown use case {uc!r}")
        p = self.passport(segment_id)
        res = p["use_case_verdicts"].get(uc)
        if res is None:
            raise PackageError("RECORD_NOT_FOUND",
                               f"passport lacks verdict for {uc}")
        return self._tag({"segment_id": segment_id, "use_case": uc,
                          "verdict": res["verdict"],
                          "gating_dimensions":
                              res.get("gating_dimensions", {}),
                          "reason_codes": res.get("reason_codes", [])},
                         self)

    def inclusion_status(self, segment_id: str, uc: str) -> Dict[str, Any]:
        v = self.use_case_verdict(segment_id, uc)
        restrictions = self._restrictions(segment_id, uc, v)
        return self._tag({"segment_id": segment_id, "use_case": uc,
                          "bucket": VERDICT_TO_BUCKET[v["verdict"]],
                          "verdict": v["verdict"],
                          "restrictions": restrictions,
                          "reason_codes": v["reason_codes"]}, self)

    def _restrictions(self, segment_id: str, uc: str,
                      verdict: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Policy-driven restrictions: only MANDATORY dimensions with
        WARNING status restrict a CONDITIONAL verdict. Optional-dim
        WARNINGs stay visible in the evidence record but do not
        restrict. Structured objects — never prose-only."""
        if verdict["verdict"] != "CONDITIONAL":
            return []
        return self._restrictions_for_passport(
            self.passport(segment_id), uc, verdict)

    def _restrictions_for_passport(self, p: Dict[str, Any], uc: str,
                                   verdict: Dict[str, Any]
                                   ) -> List[Dict[str, Any]]:
        """Structured restrictions for an already-resolved passport —
        same policy semantics as ``_restrictions``."""
        # Mandatory dims are the declared policy surface recorded in
        # the verdict's gating_dimensions; fall back to the mirrored
        # policy table for records lacking it.
        gating = verdict.get("gating_dimensions") or {
            d: p["dimensions"][d]["status"]
            for d in USE_CASE_MANDATORY[uc]}
        out = []
        for d, gst in gating.items():
            if gst != "WARNING":
                continue
            dim_obj = p["dimensions"][d]
            out.append({
                "use_case": uc,
                "dimension": d,
                "status": "WARNING",
                "scope": "mandatory",
                "reason_codes": [
                    rc for rc in verdict.get("reason_codes", [])
                    if rc.startswith(f"DIM:{d}:")
                    or rc.startswith(f"REASON:{d}:")],
                "restriction": CONDITIONAL_RESTRICTIONS[d],
            })
        return out

    # ---------------- evidence inspection ----------------

    def physical_evidence(self, segment_id: str) -> Dict[str, Any]:
        p = self.passport(segment_id)
        phys = p["dimensions"]["physical_validity"]
        return self._tag({
            "segment_id": segment_id,
            "status": phys["status"],
            "engine_tier_reference": phys["details"].get(
                "engine_tier_reference"),
            "note": ("engine tier is descriptive reference only, NOT "
                     "use-case readiness"),
            "details": phys["details"],
        }, self)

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
        out, inn = self._ensure_edges()
        return self._tag({"segment_id": segment_id,
                          "outgoing": out.get(segment_id, []),
                          "incoming": inn.get(segment_id, []),
                          "semantics": ("chronological ordering only; "
                                        "NOT action composability")},
                         self)

    def action_transitions(self, segment_id: str) -> Dict[str, Any]:
        """Supported edges (G_act) and candidate assessments — kept
        strictly separate. Candidates are NEVER returned as edges."""
        supported = [e for e in self._ensure_g_act()
                     if e.get("src") == segment_id
                     or e.get("dst") == segment_id]
        cands = [c for c in self._ensure_candidates()
                 if c["src_passport"] == segment_id
                 or c["dst_passport"] == segment_id]
        return self._tag({
            "segment_id": segment_id,
            "supported_edges": supported,
            "transition_candidates": cands,
            "note": ("candidates are assessed hypotheses; only "
                     "SUPPORTED candidates may appear in "
                     "supported_edges. For PAMAP2 supported_edges is "
                     "always empty."),
        }, self)

    def gap_node(self, node_id: str) -> Dict[str, Any]:
        n = self._ensure_gap_nodes().get(node_id)
        if n is None:
            raise PackageError("RECORD_NOT_FOUND",
                               f"no gap node {node_id!r}")
        return self._tag(dict(n), self)

    # ---------------- purpose-gated data retrieval ----------------

    def permitted_data(self, segment_id: str, use_case: str,
                       acknowledge_conditional: bool = False,
                       source_dirs: Optional[Iterable[Path]] = None
                       ) -> Dict[str, Any]:
        """Retrieve data for a declared purpose under verdict rules.

        ADMISSIBLE -> allow. CONDITIONAL -> requires explicit
        acknowledgement and returns all restrictions. BLOCKED -> deny
        unrestricted retrieval (inspection still allowed via
        passport()). INADMISSIBLE -> deny for this purpose.

        Requires verified package integrity (PACKAGE_UNVERIFIED
        otherwise).
        """
        self._require_verified()
        status = self._enforce_verdict(segment_id, use_case,
                                       acknowledge_conditional)
        v = status["verdict"]

        return {
            "segment_id": segment_id,
            "use_case": use_case,
            "verdict": v,
            "bucket": status["bucket"],
            "restrictions": status["restrictions"],
            "reason_codes": status["reason_codes"],
            "source_pointer": self.resolve_source_pointer(
                segment_id, source_dirs),
            "notice": ("contractual enforcement, not cryptographic; "
                       "consumers must honor verdicts and restrictions"),
        }

    def _enforce_verdict(self, segment_id: str, use_case: str,
                         acknowledge_conditional) -> Dict[str, Any]:
        """Shared verdict gate for permitted_data and
        retrieve_segment. Acknowledgement must be literal True."""
        if use_case not in USE_CASES:
            raise PackageError("USE_CASE_UNKNOWN", use_case)
        status = self.inclusion_status(segment_id, use_case)
        v = status["verdict"]
        if v == "ADMISSIBLE":
            pass
        elif v == "CONDITIONAL":
            if acknowledge_conditional is not True:
                raise RestrictionError(
                    "RESTRICTION_REQUIRED",
                    f"{segment_id} is CONDITIONAL for {use_case}; "
                    "explicit acknowledgement (literal True) "
                    "required",
                    restrictions=status["restrictions"])
        elif v == "BLOCKED_NOT_ESTABLISHED":
            raise RestrictionError(
                "VERDICT_BLOCKED",
                f"{segment_id} is BLOCKED_NOT_ESTABLISHED for "
                f"{use_case}: mandatory evidence NOT_ASSESSED. This "
                "is an evidence-coverage statement, NOT a demonstrated "
                "physical failure.",
                restrictions=["evidence inspection permitted via "
                              "passport(); training retrieval denied"])
        else:  # INADMISSIBLE
            raise RestrictionError(
                "VERDICT_INADMISSIBLE",
                f"{segment_id} is INADMISSIBLE for {use_case}: "
                "demonstrated evidence failure. Inspection and "
                "assessment for other purposes remain permitted.")
        return status

    # -- row-map loading --------------------------------------------------

    def _subject_row_map(self, subject_id: str
                         ) -> Optional[Dict[str, Any]]:
        """Load the package's per-subject source-row map entry, or
        None if the package lacks row-map provenance."""
        if self._row_maps is None:
            doc = None
            for a in self._manifest.get("artifacts", []):
                rel = str(a.get("path", ""))
                if rel.endswith(ROW_MAP_SUFFIX):
                    doc = json.loads(_safe_join(
                        self.root, rel).read_text())
            if doc is None:
                self._row_maps = {}
            else:
                if doc.get("schema") != "3g.4.1/source_row_map_v1":
                    raise PackageError(
                        "UNSUPPORTED_SCHEMA_VERSION",
                        "source row map schema "
                        f"{doc.get('schema')!r}")
                subs = doc.get("subjects")
                if isinstance(subs, dict):
                    self._row_maps = subs
                elif isinstance(subs, list):
                    self._row_maps = {
                        e.get("subject_id"): e for e in subs}
        return self._row_maps.get(subject_id)

    def retrieve_segment(self, segment_id: str, use_case: str,
                         source_dirs: Optional[Iterable[Path]] = None,
                         acknowledge_conditional=None
                         ) -> Dict[str, Any]:
        """Exact source-segment retrieval.

        Resolves the passport, enforces the verdict gate, resolves and
        hash-verifies the complete raw source, then extracts exactly
        the passport-referenced original source rows. Returns a typed
        error dict — never a partial result labelled success — on any
        integrity, ordering or completeness failure.
        """
        self._require_verified()
        status = self._enforce_verdict(segment_id, use_case,
                                       acknowledge_conditional)
        p = self.passport(segment_id)
        coverage = record_key = None
        if self._v322_supported():
            record_key = self._record_key_for_segment_id(segment_id)
            coverage = self._coverage_for_record(record_key, use_case)
        return self._retrieve_rows(
            p, segment_id, use_case, status, source_dirs,
            acknowledge_conditional, coverage=coverage,
            record_key=record_key)

    def _retrieve_rows(self, p: Dict[str, Any], segment_id: str,
                       use_case: str, status: Dict[str, Any],
                       source_dirs: Optional[Iterable[Path]],
                       acknowledge_conditional,
                       coverage: Optional[Dict[str, Any]] = None,
                       record_key: Optional[str] = None
                       ) -> Dict[str, Any]:
        """Shared exact-retrieval core: verdict status + resolved
        passport in, verified rows or a typed RETRIEVAL_ERROR out.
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
            # Legacy v2 records predate the explicit basis field;
            # their windows were built on parsed arrays, so the
            # documented compatibility path treats them as
            # parsed_row_index — flagged, never silent.
            basis = "parsed_row_index"
        if basis != "parsed_row_index":
            return self._retrieval_error(
                "ROW_INDEX_BASIS_UNSUPPORTED",
                f"segment row_index_basis {basis!r} is not "
                "parsed_row_index; exact retrieval undefined")
        parsed_start = int(seg["row_start"])
        n_parsed = int(seg["row_end_exclusive"]) - parsed_start
        n_samples = seg.get("n_samples")

        sp = self._source_pointer_for_subject(subj, source_dirs)
        if sp["status"] != "AVAILABLE_VERIFIED":
            return self._retrieval_error(
                "SOURCE_UNAVAILABLE", sp["status"],
                detail={"pointer_status": sp["status"],
                        **{k: sp.get(k) for k in
                           ("participant", "artifact",
                            "expected_sha256",
                            "actual_sha256")}})

        rm_entry = self._subject_row_map(subj)
        if rm_entry is None:
            return self._retrieval_error(
                "ROW_MAP_MISSING",
                "package lacks source-row mapping for subject "
                f"{subj!r}; exact retrieval impossible")
        try:
            out_rows = rowmaps.extract_segment_rows(
                Path(sp["resolved_path"]), rm_entry,
                parsed_start, n_parsed)
        except (OSError, ValueError) as e:
            return self._retrieval_error("SOURCE_PARSE_ERROR",
                                         str(e))
        except rowmaps.RowMapError as e:
            return self._retrieval_error(e.code, str(e))

        if n_samples is not None and len(out_rows) != n_samples:
            return self._retrieval_error(
                "SAMPLE_COUNT_MISMATCH",
                f"segment expects n_samples={n_samples} but "
                f"{len(out_rows)} rows recovered")

        timestamps = [r["timestamp_s"] for r in out_rows]
        if len(set(timestamps)) != len(timestamps) or \
                any(b < a for a, b in zip(timestamps, timestamps[1:])):
            return self._retrieval_error(
                "TIMESTAMP_ORDER_INVALID",
                "recovered timestamps are not strictly increasing")

        return self._tag({
            "segment_id": segment_id,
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
            "verdict": status["verdict"],
            "bucket": status["bucket"],
            "restrictions": status["restrictions"],
            "acknowledged": acknowledge_conditional is True,
            "source_sha256": (self._subject_row_map(subj) or {})
            .get("source_sha256"),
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

    @staticmethod
    def _retrieval_error(code: str, message: str,
                         detail: Optional[Dict[str, Any]] = None
                         ) -> Dict[str, Any]:
        return {"status": "RETRIEVAL_ERROR", "error_code": code,
                "message": message, "completeness": "NONE",
                "detail": detail or {}}

    def resolve_source_pointer(self, segment_id: str,
                               source_dirs: Optional[Iterable[Path]]
                               = None) -> Dict[str, Any]:
        """Resolve the raw-source pointer for a segment's subject.

        Returns availability status; an unavailable source is NEVER
        reported as verified. Requires verified package integrity.
        """
        self._require_verified()
        p = self.passport(segment_id)
        return self._source_pointer_for_subject(
            p["scope"]["participant"], source_dirs)

    def _source_pointer_for_subject(
            self, subj: str,
            source_dirs: Optional[Iterable[Path]] = None
            ) -> Dict[str, Any]:
        """Subject-keyed source-pointer resolution (shared by
        segment-id and record-key retrieval paths)."""
        ptr = None
        for s in (self._source_pointers or {}).get("subjects", []):
            if s["subject_id"] == subj:
                ptr = s
                break
        if ptr is None:
            return {"status": "SOURCE_POINTER_MISSING",
                    "participant": subj}
        out = {"status": "SOURCE_UNAVAILABLE", "participant": subj,
               "artifact": ptr.get("artifact"),
               "expected_sha256": ptr.get("artifact_sha256"),
               "note": ("source not found under supplied directories; "
                        "NOT verified")}
        art_name = ptr.get("artifact")
        if not isinstance(art_name, str) or not art_name or \
                Path(art_name).name != art_name:
            return {"status": "SOURCE_POINTER_INVALID",
                    "participant": subj,
                    "note": ("artifact locator is not a bare filename; "
                             "refusing to resolve")}
        if source_dirs:
            for d in source_dirs:
                cand = Path(d) / art_name
                if cand.is_symlink():
                    out["status"] = "SOURCE_UNAVAILABLE"
                    out["note"] = ("source candidate is a symlink; "
                                   "rejected — NOT verified")
                    break
                if cand.exists():
                    actual = _sha256(cand)
                    if actual == ptr["artifact_sha256"]:
                        out["status"] = "AVAILABLE_VERIFIED"
                        out["resolved_path"] = str(cand)
                        out.pop("note", None)
                    else:
                        out["status"] = "SOURCE_HASH_MISMATCH"
                        out["actual_sha256"] = actual
                        out["note"] = ("source sha256 does not match "
                                       "pointer; NOT verified")
                    break
        return out

    # ================= v3.2.2 selection layer (3g.4.2) =================
    #
    # Record-key identity, selection membership, member-level
    # authorization and coverage semantics for packages built under
    # contract 3g.4.2 (selection policy 3g.2.selection.v3.2.2).
    # record_key is the authoritative occurrence identifier;
    # segment_id is preserved separately and is NOT a unique key.

    SELECTION_V322_POLICY = "3g.2.selection.v3.2.2"
    RECORD_INDEX_SCHEMA = recordindex.INDEX_SCHEMA
    RECORD_INDEX2_SCHEMA = recordindex.INDEX2_SCHEMA
    SELECTION_V322_ARTIFACT_SUFFIX = "corpus_views_v3_2_2.json"
    RECORD_INDEX_SUFFIX = recordindex.INDEX_FILENAME
    RECORD_INDEX2_SUFFIX = recordindex.INDEX2_FILENAME
    GROUP_GRANS_V322 = ("temporal_window", "multi_device_bundle")
    ALL_GRANS_V322 = ("device_window",) + GROUP_GRANS_V322

    def _is_v346(self) -> bool:
        return self._manifest.get("package_contract_version") == \
            "3g.4.6"

    def _is_v345(self) -> bool:
        return self._manifest.get("package_contract_version") == \
            "3g.4.5"

    def _is_v344(self) -> bool:
        return self._manifest.get("package_contract_version") == \
            "3g.4.4"

    def _is_v343(self) -> bool:
        return self._manifest.get("package_contract_version") == \
            "3g.4.3"

    def _is_v342(self) -> bool:
        return self._manifest.get("package_contract_version") == \
            "3g.4.2"

    def _v322_supported(self) -> bool:
        return self._manifest.get("package_contract_version") in \
            ("3g.4.2", "3g.4.3", "3g.4.4", "3g.4.5", "3g.4.6")

    def _strict_gate_pkg(self) -> bool:
        return self._manifest.get("package_contract_version") in \
            ("3g.4.3", "3g.4.4", "3g.4.5", "3g.4.6")

    def _require_v342(self, op: str) -> None:
        if not self._v322_supported():
            raise PackageError(
                "UNSUPPORTED_SELECTION_POLICY",
                f"{op} requires package_contract_version 3g.4.2 "
                f"(selection 3g.2.selection.v3.2.2); this package is "
                f"{self._manifest.get('package_contract_version')!r}")

    def _ensure_selection_v322(self) -> Dict[str, Any]:
        """Lazy-load the complete v3.2.2 selection artifact at most
        once per handle (~694 MB, ~7 s, ~2.4 GB peak measured)."""
        if self._selection_v322 is None:
            self._require_v342("v3.2.2 selection access")
            rel = self._artifact_path(self.SELECTION_V322_ARTIFACT_SUFFIX)
            doc = json.loads(_safe_join(self.root, rel).read_text())
            if doc.get("policy_version") != self.SELECTION_V322_POLICY:
                raise PackageError(
                    "UNSUPPORTED_SELECTION_POLICY",
                    f"{rel} policy_version "
                    f"{doc.get('policy_version')!r} != "
                    f"{self.SELECTION_V322_POLICY!r}")
            self._selection_v322 = doc
        return self._selection_v322

    def _ensure_passports_ordered(self) -> List[Dict[str, Any]]:
        """Passport records in artifact (ordinal) order — the binding
        target of passport_record_index_v1.jsonl.gz."""
        if self._passports_ordered is None:
            self._passports_ordered = list(self._iter_jsonl(
                self._artifact_path("passports_v2.jsonl.gz")))
        return self._passports_ordered

    def _ensure_record_index(self) -> None:
        """Load + fail-closed validate the record-key index against
        the passport count and device_window.record_references.
        3g.4.3 packages carry index v2, which additionally binds each
        entry to the exact exported passport record via
        exported_record_sha256 — verified here against the already
        loaded ordinal-ordered passport records."""
        if self._record_index is not None:
            return
        self._require_v342("record-key index access")
        v2 = self._strict_gate_pkg()
        suffix = self.RECORD_INDEX2_SUFFIX if v2 \
            else self.RECORD_INDEX_SUFFIX
        try:
            rel = self._artifact_path(suffix)
        except PackageError:
            if v2:
                raise
            rel = self._artifact_path(self.RECORD_INDEX_SUFFIX)
        entries = list(self._iter_jsonl(rel))
        ordered = self._ensure_passports_ordered()
        n = len(ordered)
        refs = (self._ensure_selection_v322().get("device_window")
                or {}).get("record_references")
        problems = recordindex.validate_index_entries(entries, n, refs)
        if v2:
            problems += self._validate_index_v2_bindings(
                entries, ordered)
        if problems:
            raise PackageError(
                "RECORD_INDEX_INVALID",
                "; ".join(problems[:5]) +
                (" …" if len(problems) > 5 else ""))
        self._index_is_v2 = v2
        self._record_index = entries
        self._ri_by_key = {e["record_key"]: e for e in entries}
        self._ri_by_sid = {}
        for e in entries:
            sid = e.get("segment_id")
            if e.get("segment_id_kind") == "valid" and \
                    isinstance(sid, str) and sid:
                self._ri_by_sid.setdefault(sid, []).append(e)
        self._sel_rev = {}
        self._dw_rev = {}

    def _validate_index_v2_bindings(self, entries, ordered
                                    ) -> List[str]:
        """3g.4.3 index-v2 binding check: every entry's
        exported_record_sha256 must equal the canonical-JSON hash of
        the exported passport record at its passport_ordinal. Also
        requires the v2 schema on every entry."""
        problems = []
        by_ord = {}
        for i, e in enumerate(entries):
            if e.get("schema") != self.RECORD_INDEX2_SCHEMA:
                problems.append(f"entries[{i}]: schema "
                                f"{e.get('schema')!r} != "
                                f"{self.RECORD_INDEX2_SCHEMA!r}")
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
            want = recordindex.exported_record_sha256(ordered[o])
            if e.get("exported_record_sha256") != want:
                problems.append(
                    f"ordinal {o}: exported_record_sha256 mismatch "
                    "(swapped or altered passport record)")
        return problems[:20]

    # ---------- record-key identity ----------

    def record_index_entry(self, record_key: str) -> Dict[str, Any]:
        self._ensure_record_index()
        e = self._ri_by_key.get(record_key)
        if e is None:
            raise PackageError(
                "RECORD_KEY_NOT_FOUND",
                f"no record index entry for record_key {record_key!r}")
        return self._tag(dict(e), self)

    def _record_key_for_segment_id(self, segment_id) -> str:
        self._require_v342("segment_id resolution")
        self._ensure_record_index()
        if not isinstance(segment_id, str) or not segment_id.strip():
            raise PackageError(
                "SEGMENT_ID_INVALID",
                f"segment_id must be a non-empty string, got "
                f"{segment_id!r}")
        cands = self._ri_by_sid.get(segment_id) or []
        if not cands:
            raise PackageError(
                "RECORD_NOT_FOUND",
                f"no passport record for segment_id {segment_id!r}")
        if len(cands) > 1:
            raise PackageError(
                "SEGMENT_ID_AMBIGUOUS",
                f"segment_id {segment_id!r} maps to {len(cands)} "
                "passport records; resolve via record_key "
                f"(e.g. {cands[0]['record_key']!r})")
        return cands[0]["record_key"]

    def segment_id_to_record_key(self, segment_id: str) -> Dict[str, Any]:
        """Map a legacy segment_id to its record_key. Raises
        SEGMENT_ID_INVALID / RECORD_NOT_FOUND / SEGMENT_ID_AMBIGUOUS."""
        rk = self._record_key_for_segment_id(segment_id)
        return self._tag({"segment_id": segment_id,
                          "record_key": rk}, self)

    def _passport_for_record_key(self, record_key: str
                                 ) -> Dict[str, Any]:
        e = self._ri_by_key.get(record_key)
        if e is None:
            raise PackageError(
                "RECORD_KEY_NOT_FOUND",
                f"no record index entry for record_key {record_key!r}")
        return self._ensure_passports_ordered()[e["passport_ordinal"]]

    def _passport_for_segment_v322(self, segment_id) -> Dict[str, Any]:
        return self._passport_for_record_key(
            self._record_key_for_segment_id(segment_id))

    def passport_for_record_key(self, record_key: str) -> Dict[str, Any]:
        """Sanitized passport bound to a record_key via the index."""
        p = self._passport_for_record_key(record_key)
        out = dict(p)
        out["record_key"] = record_key
        out["package_integrity"] = self._integrity_label()
        return out

    def record_by_key(self, record_key: str) -> Dict[str, Any]:
        """Full record-key resolution: index entry + bound passport."""
        self._ensure_record_index()
        e = self._ri_by_key.get(record_key)
        if e is None:
            raise PackageError(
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
        """Resolve a record_key OR a unique legacy segment_id.
        record_key lookup takes precedence; an ambiguous segment_id
        raises SEGMENT_ID_AMBIGUOUS rather than picking a record."""
        self._ensure_record_index()
        e = self._ri_by_key.get(ref)
        if e is not None:
            return self._tag({"via": "record_key", "record_key": ref,
                              "entry": dict(e)}, self)
        rk = self._record_key_for_segment_id(ref)
        return self._tag({"via": "segment_id", "record_key": rk,
                          "entry": dict(self._ri_by_key[rk])}, self)

    def _resolve_v322_ref(self, ref: str):
        """resolve() helper: record_key or unique segment_id."""
        self._ensure_record_index()
        e = self._ri_by_key.get(ref)
        if e is not None:
            return {"kind": "evidence_passport_record",
                    "ref": ref, "record_key": ref,
                    "passport_ordinal": e["passport_ordinal"],
                    "segment_id": e.get("segment_id"),
                    "record": self._ensure_passports_ordered()[
                        e["passport_ordinal"]]}
        if isinstance(ref, str) and ref.strip():
            cands = self._ri_by_sid.get(ref) or []
            if len(cands) > 1:
                raise PackageError(
                    "SEGMENT_ID_AMBIGUOUS",
                    f"segment_id {ref!r} maps to {len(cands)} "
                    "records; use record_key")
            if len(cands) == 1:
                e = cands[0]
                return {"kind": "evidence_passport",
                        "ref": ref, "record_key": e["record_key"],
                        "record": self._ensure_passports_ordered()[
                            e["passport_ordinal"]]}
        return None

    # ---------- selection membership ----------

    def _sel_granularity(self, granularity: str) -> str:
        if granularity not in self.ALL_GRANS_V322:
            raise PackageError(
                "GRANULARITY_UNKNOWN",
                f"unknown v3.2.2 granularity {granularity!r}; "
                f"expected one of {self.ALL_GRANS_V322}")
        return granularity

    def _sel_view(self, granularity: str, use_case: str):
        self._require_v342(f"{granularity} membership")
        granularity = self._sel_granularity(granularity)
        if use_case not in USE_CASES:
            raise PackageError("USE_CASE_UNKNOWN", use_case)
        top = self._ensure_selection_v322()[granularity]
        return top["views"][use_case], top

    def _index_entry_or_raise(self, record_key: str) -> Dict:
        self._ensure_record_index()
        e = self._ri_by_key.get(record_key)
        if e is None:
            raise PackageError(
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
        record key must have EXACTLY ONE bucket assignment. Validates
        the complete partition (and the conditional_restrictions
        map) before caching; any duplicate/conflicting/unknown/
        missing/malformed assignment fails closed."""
        if use_case in self._dw_rev:
            return self._dw_rev[use_case]
        view, _ = self._sel_view("device_window", use_case)
        buckets = view.get("buckets")
        if not isinstance(buckets, dict):
            raise PackageError(
                "SELECTION_MEMBERSHIP_UNAVAILABLE",
                f"device_window buckets for {use_case} is not a "
                "mapping")
        rev: Dict[str, str] = {}
        for b, blk in buckets.items():
            if b not in self._KNOWN_BUCKETS:
                raise PackageError(
                    "SELECTION_MEMBERSHIP_UNAVAILABLE",
                    f"device_window unknown bucket label {b!r} "
                    f"for {use_case}")
            if not isinstance(blk, dict) or                     not isinstance(blk.get("ids"), list):
                raise PackageError(
                    "SELECTION_MEMBERSHIP_UNAVAILABLE",
                    f"device_window bucket {b!r} for {use_case} "
                    "lacks an ids list")
            for rk in blk["ids"]:
                if not isinstance(rk, str) or not rk:
                    raise PackageError(
                        "SELECTION_MEMBERSHIP_UNAVAILABLE",
                        f"device_window bucket {b!r} for {use_case} "
                        "contains a non-string/empty id")
                if rk in rev:
                    raise PackageError(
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
            raise PackageError(
                "SELECTION_MEMBERSHIP_UNAVAILABLE",
                f"device_window partition for {use_case} incomplete: "
                f"{len(missing)} authoritative keys unassigned, "
                f"{len(unknown)} unknown keys referenced")
        cr = view.get("conditional_restrictions")
        if cr is not None:
            if not isinstance(cr, dict):
                raise PackageError(
                    "SELECTION_MEMBERSHIP_UNAVAILABLE",
                    f"device_window conditional_restrictions for "
                    f"{use_case} is not a mapping")
            for rk2, vals in cr.items():
                if rk2 not in rev:
                    raise PackageError(
                        "SELECTION_MEMBERSHIP_UNAVAILABLE",
                        f"device_window restriction references "
                        f"unknown record_key {rk2!r} for {use_case}")
                if not isinstance(vals, list) or not all(
                        isinstance(x, str) for x in vals):
                    raise PackageError(
                        "SELECTION_MEMBERSHIP_UNAVAILABLE",
                        f"device_window restriction for {rk2!r} is "
                        "not a list of strings")
        self._dw_rev[use_case] = rev
        return rev

    _AMBIG = "SELECTION_MEMBERSHIP_AMBIGUOUS"

    def _group_rev(self, granularity: str, use_case: str):
        """record_key -> (group_id, member_label) plus the published
        per-group member details, built lazily per granularity/UC.
        3g.4.5 additionally fails closed on any ambiguous or
        malformed member->record-key mapping: duplicate keys within
        a member list, a key shared by two labels or two groups, keys
        absent from the record index, and diagnostic record_keys that
        disagree with the authoritative member mapping."""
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
                    raise PackageError(
                        "SELECTION_MEMBERSHIP_UNAVAILABLE",
                        f"{granularity} view for {use_case} lacks "
                        "group membership data")
            rev = {}
            for gid, det in view.get(groups_key, {}).items():
                mrk = det.get("member_record_keys")
                if not isinstance(mrk, dict):
                    if strict:
                        raise PackageError(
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
                            raise PackageError(
                                self._AMBIG,
                                f"{granularity} group {gid!r} "
                                f"member {lbl!r} record-key list is "
                                "duplicated or malformed")
                        dg = md.get(lbl)
                        drk = (dg.get("record_keys")
                               if isinstance(dg, dict) else None)
                        if drk is not None and \
                                not self._is_str_list(drk):
                            raise PackageError(
                                self._AMBIG,
                                f"{granularity} group {gid!r} "
                                f"member {lbl!r} diagnostic "
                                "record_keys duplicated/malformed")
                        if drk is not None and \
                                set(drk) != set(keys):
                            raise PackageError(
                                self._AMBIG,
                                f"{granularity} group {gid!r} "
                                f"member {lbl!r} diagnostic "
                                "record_keys disagree with "
                                "member_record_keys")
                    for rk in keys:
                        if strict:
                            if rk in rev:
                                raise PackageError(
                                    self._AMBIG,
                                    f"record_key {rk!r} maps to "
                                    "multiple "
                                    f"{granularity} groups/labels")
                            if rk not in known_keys:
                                raise PackageError(
                                    "SELECTION_MEMBERSHIP_UNAVAILABLE",
                                    f"{granularity} group {gid!r} "
                                    f"references unknown record_key "
                                    f"{rk!r}")
                        rev[rk] = (gid, lbl)
                if strict:
                    # diagnostics may not reference keys outside the
                    # authoritative member mapping
                    for lbl, dg in md.items():
                        if not isinstance(dg, dict):
                            continue
                        drk = dg.get("record_keys")
                        if drk is None:
                            continue
                        mapped = set(mrk.get(lbl) or [])
                        if set(drk) - mapped:
                            raise PackageError(
                                self._AMBIG,
                                f"{granularity} group {gid!r} "
                                f"member {lbl!r} diagnostics "
                                "reference record keys absent "
                                "from member_record_keys")
            buckets = {}
            if strict346:
                # 3g.4.6: validate the COMPLETE group bucket
                # partition before building the reverse index —
                # every group id must have exactly one bucket
                group_ids = set(view.get(groups_key, {}))
                vbuckets = view.get("buckets")
                if not isinstance(vbuckets, dict):
                    raise PackageError(
                        "SELECTION_MEMBERSHIP_UNAVAILABLE",
                        f"{granularity} buckets for {use_case} is "
                        "not a mapping")
                assigned = {}
                for b, blk in vbuckets.items():
                    if b not in self._KNOWN_BUCKETS:
                        raise PackageError(
                            "SELECTION_MEMBERSHIP_UNAVAILABLE",
                            f"{granularity} unknown bucket label "
                            f"{b!r} for {use_case}")
                    if not isinstance(blk, dict) or not \
                            isinstance(blk.get("ids"), list):
                        raise PackageError(
                            "SELECTION_MEMBERSHIP_UNAVAILABLE",
                            f"{granularity} bucket {b!r} for "
                            f"{use_case} lacks an ids list")
                    for gid in blk["ids"]:
                        if not isinstance(gid, str) or not gid:
                            raise PackageError(
                                "SELECTION_MEMBERSHIP_UNAVAILABLE",
                                f"{granularity} bucket {b!r} for "
                                f"{use_case} contains a "
                                "non-string/empty group id")
                        if gid in assigned:
                            raise PackageError(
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
                    raise PackageError(
                        "SELECTION_MEMBERSHIP_UNAVAILABLE",
                        f"{granularity} bucket partition for "
                        f"{use_case} incomplete: "
                        f"{len(missing_g)} groups unassigned, "
                        f"{len(unknown_g)} unknown group ids "
                        "referenced")
                vcr = view.get("conditional_restrictions")
                if vcr is not None:
                    if not isinstance(vcr, dict):
                        raise PackageError(
                            "SELECTION_MEMBERSHIP_UNAVAILABLE",
                            f"{granularity} conditional_restrictions "
                            f"for {use_case} is not a mapping")
                    for gid2, vals in vcr.items():
                        if gid2 not in group_ids:
                            raise PackageError(
                                "SELECTION_MEMBERSHIP_UNAVAILABLE",
                                f"{granularity} restriction "
                                f"references unknown group "
                                f"{gid2!r} for {use_case}")
                        if not isinstance(vals, list) or not all(
                                isinstance(x, str) for x in vals):
                            raise PackageError(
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
        """Device-window (granularity A) membership for a record_key:
        bucket + record-key-keyed conditional restrictions."""
        self._require_verified()
        view, top = self._sel_view("device_window", use_case)
        self._index_entry_or_raise(record_key)
        bucket = self._dw_bucket_rev(use_case).get(record_key)
        if bucket is None:
            raise PackageError(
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
            raise PackageError(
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
        """Temporal-window (granularity B) membership."""
        self._require_verified()
        return self._group_membership("temporal_window", record_key,
                                      use_case)

    def bundle_membership(self, record_key: str,
                          use_case: str) -> Dict[str, Any]:
        """Multi-device bundle (granularity C) membership, including
        the published completeness diagnostics for the member's
        label."""
        self._require_verified()
        return self._group_membership("multi_device_bundle",
                                      record_key, use_case)

    # ---------- coverage ----------

    def _coverage_for_record(self, record_key: str,
                             use_case: str) -> Dict[str, Any]:
        """Published v3.2.2 coverage diagnostics for the member label
        containing record_key (bundle granularity completeness)."""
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
        """Coverage basis + row-bound validation state for a record.
        coverage_ok=True NEVER implies a validated row span;
        row_bounds_valid=None is preserved distinctly from True."""
        self._require_verified()
        self._require_v342("coverage_state")
        if use_case not in USE_CASES:
            raise PackageError("USE_CASE_UNKNOWN", use_case)
        cov = self._coverage_for_record(record_key, use_case)
        cov["package_integrity"] = self._integrity_label()
        return cov

    @staticmethod
    def _coverage_retrieval_gate(
            coverage: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """v3.2.2 exact-retrieval gate: only validated row-span
        evidence with a supported row-index basis may retrieve."""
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
            return FoundationPackage._retrieval_error(
                "ROW_SPAN_UNAVAILABLE",
                "coverage_basis is sample_count_only: valid sample "
                "count but row bounds unavailable; exact row "
                "retrieval impossible — coverage_ok=True does NOT "
                "imply a validated row span",
                detail=detail)
        if basis == "invalid" or coverage.get("coverage_ok") is False:
            return FoundationPackage._retrieval_error(
                "COVERAGE_INVALID",
                "sample/row coverage evidence is invalid; exact "
                "retrieval denied", detail=detail)
        if coverage.get("row_bounds_valid") is False:
            return FoundationPackage._retrieval_error(
                "ROW_BOUNDS_INVALID",
                "row-bound evidence present but invalid; exact "
                "retrieval denied", detail=detail)
        if coverage.get("row_index_basis_valid") is False:
            return FoundationPackage._retrieval_error(
                "ROW_INDEX_BASIS_UNSUPPORTED",
                "row_index_basis is not parsed_row_index; exact "
                "retrieval undefined", detail=detail)
        return None

    @staticmethod
    def _coverage_retrieval_gate_strict(
            coverage: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """3g.4.3 fail-closed exact-retrieval gate. EVERY required
        field must be present and literally valid — absent fields,
        None, unknown enums and truthy non-Booleans all deny."""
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
            return FoundationPackage._retrieval_error(
                code, msg, detail=detail)

        basis = coverage.get("coverage_basis")
        if basis is None:
            return err("COVERAGE_BASIS_MISSING",
                       "coverage_basis absent; exact retrieval "
                       "denied (fail closed)")
        if basis == "sample_count_only":
            return err("ROW_SPAN_UNAVAILABLE",
                       "coverage_basis is sample_count_only: valid "
                       "sample count but row bounds unavailable; "
                       "exact row retrieval impossible")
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
                       "exact row-span retrieval impossible — "
                       "None/absent is NOT valid evidence")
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

    # ---------- member-level authorization ----------

    def _record_verdict_status(self, record_key: str, use_case: str,
                               p: Dict[str, Any]) -> Dict[str, Any]:
        """Evidence verdict + dw conditional restrictions for a
        record_key (record-aware analogue of inclusion_status)."""
        res = p["use_case_verdicts"].get(use_case)
        if res is None:
            raise PackageError("RECORD_NOT_FOUND",
                               f"passport lacks verdict for {use_case}")
        verdict = {"verdict": res["verdict"],
                   "gating_dimensions":
                       res.get("gating_dimensions", {}),
                   "reason_codes": res.get("reason_codes", [])}
        restrictions = self._restrictions_for_passport(p, use_case,
                                                       verdict)
        # v3.2.2 also publishes record-key-keyed restriction strings
        # in the device-window view; surface both.
        dw_restr = (self.device_window_membership(record_key, use_case)
                    ["conditional_restrictions"])
        return {"verdict": verdict["verdict"],
                "bucket": VERDICT_TO_BUCKET[verdict["verdict"]],
                "gating_dimensions": verdict["gating_dimensions"],
                "reason_codes": verdict["reason_codes"],
                "restrictions": restrictions,
                "selection_restrictions": dw_restr}

    def permitted_training_member(
            self, record_key: str, use_case: str,
            granularity: str = "multi_device_bundle",
            acknowledge_conditional=None) -> Dict[str, Any]:
        """Member-level training authorization for one record
        occurrence under selection policy v3.2.2.

        Distinguishes evidence verdict, group-level selection
        verdict, member role, member qualification, coverage basis,
        conditional restrictions and exact retrievability. A selected
        group NEVER silently authorizes every member: single-device
        minimum-member profiles require membership in
        completeness.qualifying_members resolved through
        member_record_keys; multi-device profiles require
        completeness.complete plus required-member validity.
        Conditional use requires acknowledge_conditional literal
        True. Returns a structured result — policy denials are data,
        not exceptions; lookup/integrity failures raise typed errors.
        """
        self._require_verified()
        self._require_v342("permitted_training_member")
        if use_case not in USE_CASES:
            raise PackageError("USE_CASE_UNKNOWN", use_case)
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

        # ---- membership per granularity ----
        dw = self.device_window_membership(record_key, use_case)
        membership = {"device_window": dw}
        group_ref = member_label = group_bucket = None
        member_verdict = comp = diag = None
        group_restrictions = []
        multi_device_required = None
        if granularity in self.GROUP_GRANS_V322:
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

        # ---- authorization evaluation ----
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
                denial = ("MEMBER_VERDICT_" + member_verdict)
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
            and (cov or {}).get("row_index_basis_valid", True) is not False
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
        result["package_integrity"] = self._integrity_label()
        return result

    _KNOWN_BUCKETS = ("selected", "conditional",
                      "blocked_retained", "excluded")

    def _ptm_v343(self, record_key, use_case, granularity,
                  acknowledge_conditional) -> Dict[str, Any]:
        """3g.4.3 fail-closed member authorization. Every required
        structural field must be present and valid; missing
        diagnostics, qualification sets, member mappings, buckets or
        completeness data deny — never authorize on absent evidence.
        Temporal-window granularity additionally proves bundle-level
        qualification (the temporal view carries no completeness)."""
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
        if granularity in self.GROUP_GRANS_V322:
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
            # temporal_window carries no completeness: qualification
            # must be proven at the bundle level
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
            if denial is None and granularity in self.GROUP_GRANS_V322:
                # fail-closed completeness requirements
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
                        elif member_label in qm and \
                                not mrk_map:
                            denial = "MEMBER_QUALIFICATION_UNAVAILABLE"
                            structural = ("member_record_keys "
                                          "mapping absent")
                        else:
                            denial = "MEMBER_NOT_QUALIFYING"
            elif granularity == "device_window":
                member_qualification = "record_verdict"

        if denial is None and member_qualification is None:
            denial = "MEMBER_QUALIFICATION_UNAVAILABLE"
            structural = "member qualification could not be "
            "established"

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
        result["package_integrity"] = self._integrity_label()
        return result

    # structural denial codes used by _ptm_v344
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
        """3g.4.4 fail-closed member authorization.

        Extends 3g.4.3 semantics: temporal_window granularity enforces
        BOTH the temporal group bucket/restrictions AND the
        corresponding bundle bucket/restrictions/qualification;
        contract Booleans require literal True / type-is-bool;
        collection fields are type-validated; member verdict must be
        known and consistent with the passport verdict;
        exact_row_retrievable reuses the strict coverage gate;
        restrictions are reported per scope."""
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
        if granularity in self.GROUP_GRANS_V322:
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
                # temporal view carries no completeness: the
                # corresponding bundle supplies qualification AND
                # its own bucket/restrictions are enforced too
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
                # temporal bucket kept separately for reporting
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
                structural_detail = (f"{scope} bucket missing/"
                                     f"unknown: {bucket!r}")
                return structural_detail
            if bucket in ("blocked_retained", "excluded"):
                denial = "GROUP_NOT_SELECTED"
                return None
            if bucket == "conditional" or restr:
                needs_ack = True
            return None

        # evidence verdict gate
        if ev == "CONDITIONAL":
            needs_ack = True
        elif ev == "BLOCKED_NOT_ESTABLISHED":
            denial = "VERDICT_BLOCKED"
        elif ev == "INADMISSIBLE":
            denial = "VERDICT_INADMISSIBLE"

        member_qualification = None
        if denial is None:
            # ---- strict member-verdict evidence ----
            if granularity in self.GROUP_GRANS_V322:
                if member_verdict is None:
                    denial = self._MV_MISSING
                    structural = "member_verdict absent"
                elif member_verdict not in VERDICTS:
                    denial = self._MV_INVALID
                    structural = (f"unknown member_verdict "
                                  f"{member_verdict!r}")
                elif member_verdict != ev:
                    denial = self._MV_INCONSISTENT
                    structural = (f"member_verdict {member_verdict!r}"
                                  f" != passport verdict {ev!r}")
            # ---- bucket gates: group bucket always; bundle bucket
            # additionally for temporal_window ----
            if denial is None and granularity in \
                    self.GROUP_GRANS_V322:
                sd = _bucket_gate(group_bucket, temporal_restrictions,
                                  granularity)
                if sd:
                    structural = sd
                if denial is None and granularity == \
                        "temporal_window":
                    sd = _bucket_gate(bundle_bucket,
                                      bundle_restrictions,
                                      "multi_device_bundle")
                    if sd:
                        structural = sd
            elif granularity == "device_window":
                pass  # dw bucket already validated by membership()

            if denial is None and member_verdict in (
                    "BLOCKED_NOT_ESTABLISHED", "INADMISSIBLE"):
                denial = "MEMBER_VERDICT_" + member_verdict
            elif denial is None and (member_verdict == "CONDITIONAL"
                                     or group_bucket == "conditional"
                                     or bundle_bucket == "conditional"):
                needs_ack = True

            # ---- strict completeness / qualification ----
            if denial is None and granularity in \
                    self.GROUP_GRANS_V322:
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
            structural = "member qualification could not be " \
                "established"

        if denial is None and needs_ack and \
                acknowledge_conditional is not True:
            denial = "RESTRICTION_REQUIRED"

        cov = diag.get("sample_coverage") if diag else None
        cov = cov if isinstance(cov, dict) else {}
        # exact_row_retrievable uses the SAME strict gate as actual
        # retrieval — a weaker duplicate expression is forbidden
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
        result["package_integrity"] = self._integrity_label()
        return result

    def _ptm_v345(self, record_key, use_case, granularity,
                  acknowledge_conditional) -> Dict[str, Any]:
        """3g.4.5 fail-closed member authorization.

        Extends 3g.4.4: the device-window bucket is an authorization
        gate for EVERY granularity (a selected temporal group or
        bundle cannot rehabilitate a blocked/excluded/conditional
        device window); member_record_keys AND diagnostic record_keys
        are validated for BOTH multi_device_required branches;
        restriction scopes are reported exactly (bundle restrictions
        never land under temporal_window for direct bundle
        authorization)."""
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
        if granularity in self.GROUP_GRANS_V322:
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
                # temporal group supplies its own bucket/restrictions;
                # the corresponding bundle supplies qualification AND
                # its own bucket/restrictions — both are enforced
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
                # direct multi_device_bundle authorization: the
                # bundle's bucket/restrictions live under the
                # multi_device_bundle scope — never temporal_window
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

        # evidence verdict gate
        if ev == "CONDITIONAL":
            needs_ack = True
        elif ev == "BLOCKED_NOT_ESTABLISHED":
            denial = "VERDICT_BLOCKED"
        elif ev == "INADMISSIBLE":
            denial = "VERDICT_INADMISSIBLE"

        member_qualification = None
        if denial is None:
            # ---- strict member-verdict evidence ----
            if granularity in self.GROUP_GRANS_V322:
                if member_verdict is None:
                    denial = self._MV_MISSING
                    structural = "member_verdict absent"
                elif member_verdict not in VERDICTS:
                    denial = self._MV_INVALID
                    structural = (f"unknown member_verdict "
                                  f"{member_verdict!r}")
                elif member_verdict != ev:
                    denial = self._MV_INCONSISTENT
                    structural = (f"member_verdict {member_verdict!r}"
                                  f" != passport verdict {ev!r}")
            # ---- bucket gates: device-window bucket is ALWAYS
            # enforced first; group buckets cannot override a denied
            # device window ----
            sd = _bucket_gate(dw_bucket, dw_restrictions,
                              "device_window")
            if sd:
                structural = sd
            if denial is None and granularity in \
                    self.GROUP_GRANS_V322:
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

            # ---- strict completeness / qualification ----
            if denial is None and granularity in \
                    self.GROUP_GRANS_V322:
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
                    # ---- record-key membership: enforced for BOTH
                    # multi_device_required branches ----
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
                                    "member_diagnostics record_keys "
                                    "absent")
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
            structural = "member qualification could not be " \
                "established"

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
            # status["selection_restrictions"] already carries the
            # device-window restrictions; add the enforced group
            # scopes — no scope is dropped or misattributed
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
        result["package_integrity"] = self._integrity_label()
        return result

    def _ptm_v346(self, record_key, use_case, granularity,
                  acknowledge_conditional) -> Dict[str, Any]:
        """3g.4.6 member authorization: identical evidence gates to
        3g.4.5, but device-window and group bucket partitions are
        validated completely (exactly-one assignment per record
        key / group id) before any membership is resolved. The
        strictness lives in _dw_bucket_rev_strict and the v3.4.6
        branch of _group_rev, which this path reaches through the
        shared membership resolvers."""
        return self._ptm_v345(record_key, use_case, granularity,
                              acknowledge_conditional)

    @staticmethod
    def _member_label_for_passport(p: Dict[str, Any]) -> str:
        scope = p.get("scope") or {}
        return f"{scope.get('device')}/{scope.get('stream')}"

    # ---------- record-key exact retrieval ----------

    def retrieve_record(self, record_key: str, use_case: str,
                        source_dirs: Optional[Iterable[Path]] = None,
                        acknowledge_conditional=None) -> Dict[str, Any]:
        """Exact source-segment retrieval for a record_key.

        Same guarantees as retrieve_segment plus the v3.2.2 coverage
        gate: sample_count_only evidence returns ROW_SPAN_UNAVAILABLE
        rather than a fabricated or approximate row range."""
        self._require_verified()
        self._require_v342("retrieve_record")
        if use_case not in USE_CASES:
            raise PackageError("USE_CASE_UNKNOWN", use_case)
        entry = self._index_entry_or_raise(record_key)
        p = self._ensure_passports_ordered()[entry["passport_ordinal"]]
        sid = entry.get("segment_id")
        label = sid if isinstance(sid, str) and sid else record_key

        res = p["use_case_verdicts"].get(use_case)
        if res is None:
            raise PackageError("RECORD_NOT_FOUND",
                               f"passport lacks verdict for {use_case}")
        verdict = {"verdict": res["verdict"],
                   "gating_dimensions":
                       res.get("gating_dimensions", {}),
                   "reason_codes": res.get("reason_codes", [])}
        restrictions = self._restrictions_for_passport(p, use_case,
                                                       verdict)
        dw_restr = self.device_window_membership(
            record_key, use_case)["conditional_restrictions"]
        status = {"verdict": verdict["verdict"],
                  "bucket": VERDICT_TO_BUCKET[verdict["verdict"]],
                  "restrictions": restrictions,
                  "reason_codes": verdict["reason_codes"]}
        # verdict gate (same rules as _enforce_verdict)
        v = status["verdict"]
        if v == "CONDITIONAL":
            if acknowledge_conditional is not True:
                raise RestrictionError(
                    "RESTRICTION_REQUIRED",
                    f"{label} is CONDITIONAL for {use_case}; "
                    "explicit acknowledgement (literal True) "
                    "required",
                    restrictions=restrictions + dw_restr)
        elif v == "BLOCKED_NOT_ESTABLISHED":
            raise RestrictionError(
                "VERDICT_BLOCKED",
                f"{label} is BLOCKED_NOT_ESTABLISHED for "
                f"{use_case}: mandatory evidence NOT_ASSESSED. This "
                "is an evidence-coverage statement, NOT a "
                "demonstrated physical failure.",
                restrictions=["evidence inspection permitted via "
                              "record_by_key(); training retrieval "
                              "denied"])
        elif v == "INADMISSIBLE":
            raise RestrictionError(
                "VERDICT_INADMISSIBLE",
                f"{label} is INADMISSIBLE for {use_case}: "
                "demonstrated evidence failure. Inspection and "
                "assessment for other purposes remain permitted.")

        coverage = self._coverage_for_record(record_key, use_case)
        return self._retrieve_rows(
            p, label, use_case, status, source_dirs,
            acknowledge_conditional, coverage=coverage,
            record_key=record_key)

    def retrieve_training_record(
            self, record_key: str, use_case: str,
            granularity: str,
            source_dirs: Optional[Iterable[Path]] = None,
            acknowledge_conditional=None) -> Dict[str, Any]:
        """3g.4.3 training-authorized retrieval.

        Runs the SAME member-level authorization as
        permitted_training_member with an explicit granularity
        (device_window | temporal_window | multi_device_bundle).
        Missing/unsupported granularity fails closed. Any denial
        returns a typed non-retrievable result — never rows.
        Inspection-only callers must use retrieve_record /
        retrieve_segment, which are labelled inspection paths and do
        NOT perform member authorization."""
        self._require_verified()
        if not self._strict_gate_pkg():
            raise PackageError(
                "UNSUPPORTED_SELECTION_POLICY",
                "retrieve_training_record requires package "
                "contract 3g.4.3+")
        if use_case not in USE_CASES:
            raise PackageError("USE_CASE_UNKNOWN", use_case)
        if granularity not in self.ALL_GRANS_V322:
            raise PackageError(
                "GRANULARITY_UNKNOWN",
                f"granularity {granularity!r} not in "
                f"{self.ALL_GRANS_V322}; training retrieval fails "
                "closed without an explicit selection granularity")
        try:
            authz = self.permitted_training_member(
                record_key, use_case, granularity,
                acknowledge_conditional=acknowledge_conditional)
        except PackageError as e:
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
        # authorized: reuse the inspection retrieval core, then attach
        # the member-authorization scopes/restrictions to the result.
        out = self.retrieve_record(record_key, use_case, source_dirs,
                                   acknowledge_conditional)
        # 3g.4.5: success payloads carry no "status" key — detect
        # retrieval errors explicitly instead of matching "RETRIEVED"
        retrieved = (out.get("status") != "RETRIEVAL_ERROR"
                     if self._is_v345() or self._is_v346()
                     else out.get("status") == "RETRIEVED")
        if retrieved:
            out["retrieval_class"] = "training_authorized"
            out["authorization"] = authz
            if self._is_v345() or self._is_v346():
                # preserve the complete four-scope restriction
                # object; the aggregate lives under all_restrictions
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
