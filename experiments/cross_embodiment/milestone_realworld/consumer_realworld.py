"""RealWorld HAR consumer — contract successor for the 7A.3 package.

``RealWorldPackage`` extends ``FoundationPackageRowBoundsFix``
(3g.4.7 row-bounds contract) with a dataset-specific source layer:

- SOURCE_POINTERS entries are keyed by stream
  ``participant:session:device`` (one merged acc+gyro CSV per
  activity-session position) instead of PAMAP2's one-file-per-
  subject layout.
- Row maps are per-stream (``provenance/source_row_maps_rw.json``,
  schema ``3g.4.7-realworld/source_row_map_v1``).
- Row extraction parses the merged CSV via ``rowmaps_rw``.

Every authorization, verdict, coverage-gate, identity, hash and
temporal check is inherited unchanged; only the source-resolution
layer is dataset-specific. ``FoundationPackage.open`` and the
3G.4.6/3G.4.7 PAMAP2 paths are untouched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from experiments.cross_embodiment.milestone_3g.milestone_3g4 import (
    consumer as _consumer, export, rowmaps)
from experiments.cross_embodiment.milestone_3g.milestone_3g4 \
    .consumer import (PackageError, RestrictionError, _safe_join,
                      SOURCE_POINTERS_REL)
from experiments.cross_embodiment.milestone_3g.milestone_3g4 \
    .consumer_3g4_7 import FoundationPackageRowBoundsFix
from experiments.cross_embodiment.milestone_realworld import (
    rowmaps_rw)

CONSUMER_REVISION = "3g.4.7-realworld-consumer"
PACKAGE_CONTRACT_VERSION = "3g.4.7-realworld"
POINTERS_SCHEMA = "3g.4.7-realworld/source_pointers_v2"
ROW_MAP_SUFFIX = "source_row_maps_rw.json"
ROW_MAP_SCHEMA = "3g.4.7-realworld/source_row_map_v1"

_RW_VERSIONS = set(_consumer.SUPPORTED_PACKAGE_VERSIONS) | {
    PACKAGE_CONTRACT_VERSION}
_RW_SCHEMAS = set(_consumer.SUPPORTED_ARTIFACT_SCHEMAS) | {
    POINTERS_SCHEMA, ROW_MAP_SCHEMA,
    "manifest_realworld_v1"}


def _stream_key(scope: Dict[str, Any]) -> str:
    return (f"{scope.get('participant')}:{scope.get('session')}:"
            f"{scope.get('device')}")


class RealWorldPackage(FoundationPackageRowBoundsFix):
    """3G.4.7 row-bounds fix + RealWorld per-stream source layer."""

    CONSUMER_REVISION = CONSUMER_REVISION

    # ---- version predicates: the RealWorld package implements the
    # full 3g.4.6 contract surface (plus the stream-pointer layer),
    # so every v3.4.x dispatch check must treat it equivalently ----
    def _is_v346(self):
        return super()._is_v346() or \
            self._manifest.get("package_contract_version") == \
            PACKAGE_CONTRACT_VERSION

    def _is_v345(self):
        return super()._is_v345() or \
            self._manifest.get("package_contract_version") == \
            PACKAGE_CONTRACT_VERSION

    def _is_v344(self):
        return super()._is_v344() or \
            self._manifest.get("package_contract_version") == \
            PACKAGE_CONTRACT_VERSION

    def _is_v343(self):
        return super()._is_v343() or \
            self._manifest.get("package_contract_version") == \
            PACKAGE_CONTRACT_VERSION

    def _is_v342(self):
        return super()._is_v342() or \
            self._manifest.get("package_contract_version") == \
            PACKAGE_CONTRACT_VERSION

    def _v322_supported(self):
        return super()._v322_supported() or \
            self._manifest.get("package_contract_version") == \
            PACKAGE_CONTRACT_VERSION

    def _strict_gate_pkg(self):
        return super()._strict_gate_pkg() or \
            self._manifest.get("package_contract_version") == \
            PACKAGE_CONTRACT_VERSION

    # ---------------- open ----------------

    @classmethod
    def open(cls, path, verify: bool = True) -> "RealWorldPackage":
        pkg = cls(Path(path))
        manifest_path = pkg.root / "manifest.json"
        if not manifest_path.exists():
            raise PackageError("MANIFEST_MISSING",
                               f"no manifest.json in {pkg.root}")
        manifest = json.loads(manifest_path.read_text())
        ver = manifest.get("package_contract_version")
        if ver not in _RW_VERSIONS:
            raise PackageError(
                "UNSUPPORTED_PACKAGE_VERSION",
                f"package_contract_version {ver!r} not in "
                f"{sorted(_RW_VERSIONS)}")
        pkg._manifest = manifest
        for art in manifest.get("artifacts", []):
            schema = str(art.get("schema", ""))
            if schema not in _RW_SCHEMAS:
                raise PackageError(
                    "UNSUPPORTED_SCHEMA_VERSION",
                    f"artifact {art.get('path')!r} schema "
                    f"{schema!r}")
        sp = pkg.root / SOURCE_POINTERS_REL
        if not sp.is_file():
            raise PackageError("SOURCE_POINTERS_MISSING",
                               "SOURCE_POINTERS.json absent")
        pkg._source_pointers = json.loads(sp.read_text())
        problems = export.validate_source_pointers(
            pkg._source_pointers)
        if problems:
            raise PackageError("SOURCE_POINTERS_INVALID",
                               "; ".join(problems))
        pinned = {a.get("path")
                  for a in manifest.get("artifacts", [])}
        if SOURCE_POINTERS_REL not in pinned:
            raise PackageError(
                "MANIFEST_INCOMPLETE",
                "SOURCE_POINTERS.json is not a hash-pinned "
                "manifest artifact")
        if verify:
            pkg.verify_integrity()
        return pkg

    # ---------------- per-stream source layer ----------------

    def _pointer_for_key(self, key: str,
                         source_dirs: Optional[Iterable[Path]]
                         ) -> Dict[str, Any]:
        """Stream-keyed pointer resolution (RealWorld layout)."""
        ptr = None
        for s in (self._source_pointers or {}).get("streams", []):
            if s.get("stream_key") == key:
                ptr = s
                break
        if ptr is None:
            # fall back to subjects list for schema compatibility
            for s in (self._source_pointers or {}).get(
                    "subjects", []):
                if s.get("subject_id") == key:
                    ptr = s
                    break
        if ptr is None:
            return {"status": "SOURCE_POINTER_MISSING",
                    "stream_key": key}
        out = {"status": "SOURCE_UNAVAILABLE", "stream_key": key,
               "artifact": ptr.get("artifact"),
               "expected_sha256": ptr.get("artifact_sha256"),
               "note": ("source not found under supplied "
                        "directories; NOT verified")}
        art_name = ptr.get("artifact")
        if not isinstance(art_name, str) or not art_name or \
                Path(art_name).name != art_name:
            return {"status": "SOURCE_POINTER_INVALID",
                    "stream_key": key,
                    "note": ("artifact locator is not a bare "
                             "filename; refusing to resolve")}
        if source_dirs:
            for d in source_dirs:
                cand = Path(d) / art_name
                if cand.is_symlink():
                    out["status"] = "SOURCE_UNAVAILABLE"
                    out["note"] = ("source candidate is a symlink; "
                                   "rejected — NOT verified")
                    break
                if cand.exists():
                    actual = _consumer._sha256(cand)
                    if actual == ptr["artifact_sha256"]:
                        out["status"] = "AVAILABLE_VERIFIED"
                        out["resolved_path"] = str(cand)
                        out.pop("note", None)
                    else:
                        out["status"] = "SOURCE_HASH_MISMATCH"
                        out["actual_sha256"] = actual
                        out["note"] = ("source sha256 does not "
                                       "match pointer; NOT "
                                       "verified")
                    break
        return out

    def _stream_row_map(self, key: str
                        ) -> Optional[Dict[str, Any]]:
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
                if doc.get("schema") != ROW_MAP_SCHEMA:
                    raise PackageError(
                        "UNSUPPORTED_SCHEMA_VERSION",
                        "source row map schema "
                        f"{doc.get('schema')!r}")
                streams = doc.get("streams")
                if isinstance(streams, dict):
                    self._row_maps = streams
                elif isinstance(streams, list):
                    self._row_maps = {
                        e.get("stream_key"): e for e in streams}
                else:
                    self._row_maps = {}
        return self._row_maps.get(key)

    # ---------------- retrieval (dataset-specific copy) ----------

    def _retrieve_rows(self, p: Dict[str, Any], segment_id: str,
                       use_case: str, status: Dict[str, Any],
                       source_dirs: Optional[Iterable[Path]],
                       acknowledge_conditional,
                       coverage: Optional[Dict[str, Any]] = None,
                       record_key: Optional[str] = None
                       ) -> Dict[str, Any]:
        """Identical to FoundationPackage._retrieve_rows except the
        source layer resolves per (participant, session, device)
        stream and parses the merged CSV via rowmaps_rw."""
        if coverage is not None:
            gate = (self._coverage_retrieval_gate_strict(coverage)
                    if self._strict_gate_pkg()
                    else self._coverage_retrieval_gate(coverage))
            if gate is not None:
                return gate
        seg = p["segment"]
        scope = p["scope"]
        subj = scope["participant"]
        skey = _stream_key(scope)
        basis = seg.get("row_index_basis")
        basis_inferred = basis is None
        if basis is None:
            basis = "parsed_row_index"
        if basis != "parsed_row_index":
            return self._retrieval_error(
                "ROW_INDEX_BASIS_UNSUPPORTED",
                f"segment row_index_basis {basis!r} is not "
                "parsed_row_index; exact retrieval undefined")
        parsed_start = int(seg["row_start"])
        n_parsed = int(seg["row_end_exclusive"]) - parsed_start
        n_samples = seg.get("n_samples")

        sp = self._pointer_for_key(skey, source_dirs)
        if sp["status"] != "AVAILABLE_VERIFIED":
            return self._retrieval_error(
                "SOURCE_UNAVAILABLE", sp["status"],
                detail={"pointer_status": sp["status"],
                        **{k: sp.get(k) for k in
                           ("stream_key", "artifact",
                            "expected_sha256",
                            "actual_sha256")}})

        rm_entry = self._stream_row_map(skey)
        if rm_entry is None:
            return self._retrieval_error(
                "ROW_MAP_MISSING",
                "package lacks source-row mapping for stream "
                f"{skey!r}; exact retrieval impossible")
        try:
            out_rows = rowmaps_rw.extract_merged_rows(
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
                any(b < a for a, b in zip(timestamps,
                                          timestamps[1:])):
            return self._retrieval_error(
                "TIMESTAMP_ORDER_INVALID",
                "recovered timestamps are not strictly "
                "increasing")

        return self._tag({
            "segment_id": segment_id,
            "record_key": record_key,
            "source_id": scope.get("source_id")
            or f"realworld2016:{subj}",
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
            "units": "accel m/s^2; gyro as-recorded "
                     "(units unverified); timestamp s",
            "samples": out_rows,
            "passport_id": p.get("passport_id")
            or p.get("segment_id"),
            "use_case": use_case,
            "verdict": status["verdict"],
            "bucket": status["bucket"],
            "restrictions": status["restrictions"],
            "acknowledged": acknowledge_conditional is True,
            "source_sha256": (self._stream_row_map(skey) or {})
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

    def resolve_source_pointer(self, segment_id: str,
                               source_dirs=None) -> Dict[str, Any]:
        self._require_verified()
        p = self.passport(segment_id)
        return self._pointer_for_key(_stream_key(p["scope"]),
                                     source_dirs)
