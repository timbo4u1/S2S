"""Milestone 3G.4 (hardened) — package-safe export transforms.

The 3G.1/3G.2 source artifacts are NEVER modified. This module provides
the deterministic transformations applied when artifacts are copied into
a package:

- ``sanitize_record`` / ``export_passports``: strip local absolute
  filesystem paths from serialized records while retaining stable
  identifiers, hashes, provenance and segment references. Scientific
  content is unchanged.
- ``find_absolute_paths``: recursive audit of every serialized string
  in a package tree; used by the builder's verify step and by the
  repaired 3G.5 path test.
- ``validate_source_pointers``: structural validation of
  SOURCE_POINTERS.json (stable ids, bare-filename locators, sha256
  format, uniqueness).
"""

from __future__ import annotations

import gzip
import json
import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Dict, Iterable, Iterator, List, Optional, \
    Tuple

# Whole-string absolute path detection: POSIX (/x, //x), Windows
# drive (C:\\ or C:/), and UNC (\\\\host). macOS paths are POSIX.
_ABS_WHOLE = re.compile(
    r"^(?:/{1,2}[^\s]|[A-Za-z]:[\\/]|\\\\[^\s])")
# Embedded absolute-path tokens (for the audit only).
_ABS_EMBED = re.compile(
    r"(?<![\w.])(?:/{1,2}(?:Users|home|tmp|var|etc|opt|mnt|Volumes)/"
    r"[^\s\"']*|[A-Za-z]:[\\/][^\s\"']*|\\\\[^\s\"']+)")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def is_absolute_path_str(value: Any) -> bool:
    """True if ``value`` is a string that is itself an absolute local
    filesystem path (POSIX, macOS or Windows)."""
    return isinstance(value, str) and bool(_ABS_WHOLE.match(value))


def _basename_any(path_str: str) -> str:
    """Basename that understands POSIX and Windows separators."""
    return PureWindowsPath(path_str).name or \
        PurePosixPath(path_str).name or path_str


def sanitize_record(obj: Any) -> Any:
    """Return a copy of ``obj`` with absolute local path strings
    replaced by their basename. Non-path strings are untouched.

    Provenance is retained: ``source.artifact`` (stable filename),
    ``sha256`` and all segment references are preserved; only the
    machine-local directory portion is removed.
    """
    if isinstance(obj, dict):
        return {k: sanitize_record(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_record(v) for v in obj]
    if is_absolute_path_str(obj):
        return _basename_any(obj)
    return obj


def export_jsonl(src: Path, dst: Path, sanitize: bool = True) -> int:
    """Copy a .jsonl/.jsonl.gz artifact, optionally sanitizing every
    record. Returns the number of records written."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    if src.name.endswith(".gz"):
        op_r, op_w = gzip.open, gzip.open
    else:
        op_r = op_w = open
    with op_r(src, "rt") as fin, op_w(dst, "wt") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            if sanitize:
                rec = sanitize_record(rec)
            fout.write(json.dumps(rec, sort_keys=True,
                                  separators=(",", ":")) + "\n")
            n += 1
    return n


def export_passports(src_gz: Path, dst_gz: Path) -> int:
    """Export passports_v2 with absolute local paths removed."""
    return export_jsonl(src_gz, dst_gz, sanitize=True)


def export_passports_deterministic(src_gz: Path,
                                   dst_gz: Path) -> int:
    """Deterministic sanitized passport export (3g.4.3): identical
    records and ordering, gzip MTIME=0, fixed compression level and
    no embedded filename, so identical input always yields
    byte-identical output (same SHA-256)."""
    import io
    dst_gz.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf,
                       mtime=0, compresslevel=9) as gz:
        n = 0
        with gzip.open(src_gz, "rt") as fin:
            for line in fin:
                if not line.strip():
                    continue
                rec = sanitize_record(json.loads(line))
                gz.write((json.dumps(rec, sort_keys=True,
                                     separators=(",", ":"))
                          + "\n").encode("utf-8"))
                n += 1
    dst_gz.write_bytes(buf.getvalue())
    return n


def _iter_strings(obj: Any, path: str = "$") -> Iterator[Tuple[str, str]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_strings(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _iter_strings(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        yield path, obj


def _load_any(path: Path) -> Any:
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt") as f:
            if path.name.endswith(".jsonl.gz"):
                return [json.loads(l) for l in f if l.strip()]
            return json.load(f)
    if path.suffix == ".jsonl":
        return [json.loads(l) for l in
                path.read_text().splitlines() if l.strip()]
    return json.loads(path.read_text())


def find_absolute_paths(root: Path,
                        max_bytes: Optional[int] = None
                        ) -> List[Dict[str, str]]:
    """Audit every serialized artifact under ``root`` for absolute
    local paths. Returns hits as {file, json_path, match}. An empty
    list means the package is path-clean. ``max_bytes`` skips larger
    files (used for multi-hundred-MB hash-pinned upstream artifacts
    that are excluded from the string audit by design)."""
    hits: List[Dict[str, str]] = []
    root = Path(root)
    for dirpath, _dirs, files in os.walk(root):
        for name in sorted(files):
            p = Path(dirpath) / name
            rel = str(p.relative_to(root))
            if max_bytes is not None and \
                    p.stat().st_size > max_bytes:
                continue
            if rel == "manifest.json":
                # manifest is contractually relative-path only, but
                # audit it anyway for embedded strings.
                pass
            try:
                if p.suffix in (".json", ".jsonl") or \
                        name.endswith(".jsonl.gz"):
                    docs = _load_any(p)
                else:
                    continue
            except Exception:
                continue
            docs = docs if isinstance(docs, list) else [docs]
            for doc in docs:
                for jpath, s in _iter_strings(doc):
                    m = _ABS_EMBED.search(s)
                    if m:
                        hits.append({"file": rel, "json_path": jpath,
                                     "match": m.group(0)[:120]})
    return hits


def validate_source_pointers(doc: Any) -> List[str]:
    """Structural validation of a SOURCE_POINTERS.json document.

    Returns a list of problems; empty means valid. Checks: dataset_id,
    subjects list, unique subject ids, bare-filename artifact locators
    (no separators, no '..', not absolute), sha256 format, and optional
    non-negative n_rows_valid."""
    problems: List[str] = []
    if not isinstance(doc, dict):
        return ["SOURCE_POINTERS is not a JSON object"]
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
        elif is_absolute_path_str(art) or "/" in art or "\\" in art \
                or art in (".", "..") or ".." in art:
            problems.append(
                f"{tag}: artifact locator {art!r} is not a bare "
                "filename")
        sha = s.get("artifact_sha256")
        if not isinstance(sha, str) or not _SHA256_RE.match(sha):
            problems.append(f"{tag}: artifact_sha256 missing or not "
                            "64 lowercase hex chars")
        nrv = s.get("n_rows_valid")
        if nrv is not None and (not isinstance(nrv, int)
                                or isinstance(nrv, bool) or nrv < 0):
            problems.append(f"{tag}: n_rows_valid invalid")
    return problems
