"""Correction 4 (package contract 3g.4.2) — passport→record_key index.

Builds and validates ``passports/passport_record_index_v1.jsonl.gz``,
the authoritative occurrence-level binding between sanitized Evidence
Passport records and v3.2.2 ``record_key`` identifiers.

Record keys are produced ONLY by the frozen selection implementation
(``selection._passport_segment_meta_v3_2_2``) evaluated over the
original (pre-sanitization) passport stream — never by a second,
independently written algorithm. Sanitization replaces absolute local
paths with basenames and preserves record order/count, so index
ordinal *i* binds unambiguously to sanitized passport line *i*.

The builder fails closed when:

- the record-key count differs from the passport count;
- any record key is duplicated;
- passport ordinals are missing, repeated or non-contiguous;
- the index does not match ``device_window.record_references`` of the
  approved ``corpus_views_v3_2_2.json`` artifact;
- exported passport records cannot be bound unambiguously.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

INDEX_SCHEMA = "3g.4.2/passport_record_index_v1"
INDEX_FILENAME = "passport_record_index_v1.jsonl.gz"
INDEX_REL = f"passports/{INDEX_FILENAME}"
# Package-relative artifact the ordinals bind to.
PASSPORT_ARTIFACT_REL = "passports/passports_v2.jsonl.gz"

# Correction 4.1 — index v2 binds each entry to the exact sanitized
# exported passport record via exported_record_sha256.
INDEX2_SCHEMA = "3g.4.3/passport_record_index_v2"
INDEX2_FILENAME = "passport_record_index_v2.jsonl.gz"
INDEX2_REL = f"passports/{INDEX2_FILENAME}"
INDEX_SCHEMAS = {INDEX_SCHEMA, INDEX2_SCHEMA}


def exported_record_sha256(record: Dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON serialization of one exported
    (sanitized) passport record. Canonical form: sorted keys, no
    whitespace, ensure_ascii=False, UTF-8 — identical to the
    serialization used when the artifact was written, so consumers
    can recompute it by streaming the passport file."""
    import hashlib as _hl
    blob = json.dumps(record, sort_keys=True,
                      separators=(",", ":"), ensure_ascii=False)
    return _hl.sha256(blob.encode("utf-8")).hexdigest()


class RecordIndexError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_passports(path: Path) -> List[Dict[str, Any]]:
    return list(iter_jsonl(path))


def _index_entry(meta: Dict[str, Any],
                 record_ref: Dict[str, Any]) -> Dict[str, Any]:
    """One index line. ``record_ref`` is the matching
    ``device_window.record_references`` entry — the cross-check that
    ties the recomputed metadata to the published artifact."""
    ordinal = meta["record_index"]
    return {
        "schema": INDEX_SCHEMA,
        "record_key": meta["record_key"],
        "passport_ordinal": ordinal,
        "segment_id": meta["segment_id"],
        "segment_id_kind": meta["segment_id_kind"],
        "segment_id_type": meta["segment_id_type"],
        "segment_id_status": meta["segment_id_status"],
        "segment_id_input": meta["segment_id_input"],
        "content_hash": meta["content_hash"],
        "artifact_record": {
            "artifact": PASSPORT_ARTIFACT_REL,
            "ordinal": ordinal,
        },
        "device_window_reference": {
            "segment_id_kind": record_ref.get("segment_id_kind"),
            "segment_id_type": record_ref.get("segment_id_type"),
            "segment_id_input": record_ref.get("segment_id_input"),
        },
    }


def build_index_entries(original_passports: Path,
                        n_exported_passports: int,
                        record_references: List[Dict[str, Any]]
                        ) -> List[Dict[str, Any]]:
    """Compute index entries from the ORIGINAL passport stream and
    cross-check against the published v3.2.2 record references.

    Fails closed (RecordIndexError) on any count, uniqueness,
    contiguity or reference mismatch.
    """
    # Imported lazily so consumers of this module (e.g. the 3G.4
    # consumer) do not pull in selection internals at import time.
    from experiments.cross_embodiment.milestone_3g import selection
    passports = load_passports(original_passports)
    if len(passports) != n_exported_passports:
        raise RecordIndexError(
            "RECORD_INDEX_COUNT_MISMATCH",
            f"original passports {len(passports)} != exported "
            f"{n_exported_passports}; ordinal binding impossible")
    if len(record_references) != len(passports):
        raise RecordIndexError(
            "RECORD_INDEX_COUNT_MISMATCH",
            f"device_window.record_references "
            f"{len(record_references)} != passports {len(passports)}")

    metas = selection._passport_segment_meta_v3_2_2(passports)
    if len(metas) != len(passports):
        raise RecordIndexError(
            "RECORD_INDEX_COUNT_MISMATCH",
            "segment metadata count != passport count")

    ref_by_key: Dict[str, Dict[str, Any]] = {}
    for r in record_references:
        rk = r.get("record_key")
        if rk in ref_by_key:
            raise RecordIndexError(
                "RECORD_INDEX_DUPLICATE_KEY",
                f"device_window.record_references duplicates "
                f"record_key {rk!r}")
        ref_by_key[rk] = r

    entries: List[Dict[str, Any]] = []
    seen_keys = set()
    seen_ordinals = set()
    for meta in metas:
        rk = meta["record_key"]
        if rk in seen_keys:
            raise RecordIndexError(
                "RECORD_INDEX_DUPLICATE_KEY",
                f"duplicate record_key {rk!r}")
        seen_keys.add(rk)
        ordinal = meta["record_index"]
        if ordinal in seen_ordinals:
            raise RecordIndexError(
                "RECORD_INDEX_ORDINAL_INVALID",
                f"duplicate passport_ordinal {ordinal}")
        seen_ordinals.add(ordinal)
        ref = ref_by_key.get(rk)
        if ref is None:
            raise RecordIndexError(
                "RECORD_INDEX_REFERENCE_MISMATCH",
                f"record_key {rk!r} absent from "
                "device_window.record_references")
        # Cross-check recomputed metadata against the published
        # reference for the same key. ``content_hash`` is taken from
        # the artifact reference (authoritative): the approved views
        # were built over temporally-enriched passports, so a hash
        # recomputed on the raw passport stream legitimately differs.
        # record_key equality is already established by the lookup;
        # for record:v1 keys the hash is embedded in the key itself.
        for f_meta, f_ref in (
                ("segment_id", "segment_id"),
                ("segment_id_status", "segment_id_status")):
            if meta[f_meta] != ref.get(f_ref):
                raise RecordIndexError(
                    "RECORD_INDEX_REFERENCE_MISMATCH",
                    f"record_key {rk!r} field {f_ref}: recomputed "
                    f"{meta[f_meta]!r} != artifact {ref.get(f_ref)!r}")
        entry = _index_entry(meta, ref)
        entry["content_hash"] = ref.get("content_hash")
        entries.append(entry)

    if seen_ordinals != set(range(len(passports))):
        raise RecordIndexError(
            "RECORD_INDEX_ORDINAL_INVALID",
            "passport ordinals are missing, repeated or "
            "non-contiguous")
    if set(ref_by_key) != seen_keys:
        raise RecordIndexError(
            "RECORD_INDEX_REFERENCE_MISMATCH",
            "device_window.record_references contains record_keys "
            "not produced by the passport metadata pass")
    return entries


def build_index_entries_v2(original_passports: Path,
                           exported_passports: Path,
                           record_references: List[Dict[str, Any]]
                           ) -> List[Dict[str, Any]]:
    """v2 index: identical occurrence binding as v1 plus
    ``exported_record_sha256`` — a hash of the exact sanitized
    exported passport record at each ordinal. Fails closed on the
    same conditions as v1 plus passport-count/hash mismatches."""
    n_exported = _count_jsonl(exported_passports)
    entries_v1 = build_index_entries(
        original_passports, n_exported, record_references)
    exported = load_passports(exported_passports)
    if len(exported) != len(entries_v1):
        raise RecordIndexError(
            "RECORD_INDEX_COUNT_MISMATCH",
            f"exported passports {len(exported)} != index entries "
            f"{len(entries_v1)}")
    out = []
    for e, rec in zip(entries_v1, exported):
        e2 = dict(e)
        e2["schema"] = INDEX2_SCHEMA
        e2["exported_record_sha256"] = exported_record_sha256(rec)
        out.append(e2)
    return out


def _count_jsonl(path: Path) -> int:
    n = 0
    for _ in iter_jsonl(path):
        n += 1
    return n


def write_index(path: Path, entries: List[Dict[str, Any]]) -> None:
    """Deterministic JSONL.gz write: ordinal order, canonical JSON,
    gzip MTIME=0 and fixed compression level so identical logical
    content always produces byte-identical output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(entries, key=lambda e: e["passport_ordinal"])
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                           mtime=0, compresslevel=9) as f:
            for e in ordered:
                f.write((json.dumps(e, sort_keys=True,
                                    separators=(",", ":"))
                         + "\n").encode("utf-8"))


def validate_index_entries(entries: List[Dict[str, Any]],
                           n_passports: int,
                           record_references: Optional[
                               List[Dict[str, Any]]] = None
                           ) -> List[str]:
    """Structural validation of parsed index entries. Returns a list
    of problems; empty means valid. Used by consumers (fail closed on
    any problem) and by tests."""
    problems: List[str] = []
    if len(entries) != n_passports:
        problems.append(
            f"index entries {len(entries)} != passports "
            f"{n_passports}")
    keys = [e.get("record_key") for e in entries]
    if len(set(keys)) != len(keys):
        problems.append("duplicate record_key in index")
    ordinals = sorted(e.get("passport_ordinal") for e in entries
                      if isinstance(e.get("passport_ordinal"), int)
                      and not isinstance(e.get("passport_ordinal"),
                                         bool))
    if ordinals != list(range(len(entries))):
        problems.append("passport ordinals missing/repeated/"
                        "non-contiguous")
    for i, e in enumerate(entries):
        if e.get("schema") not in INDEX_SCHEMAS:
            problems.append(f"entries[{i}]: bad schema "
                            f"{e.get('schema')!r}")
            break
        if e.get("schema") == INDEX2_SCHEMA and \
                not isinstance(e.get("exported_record_sha256"), str):
            problems.append(f"entries[{i}]: missing "
                            "exported_record_sha256")
            break
        ar = e.get("artifact_record") or {}
        if ar.get("artifact") != PASSPORT_ARTIFACT_REL or \
                ar.get("ordinal") != e.get("passport_ordinal"):
            problems.append(f"entries[{i}]: artifact_record binding "
                            "invalid")
            break
    if record_references is not None:
        ref_keys = {r.get("record_key") for r in record_references}
        if set(keys) != ref_keys:
            problems.append("index record_keys != "
                            "device_window.record_references keys")
    return problems
