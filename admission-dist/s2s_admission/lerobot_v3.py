#!/usr/bin/env python3
"""
LeRobot Dataset v3.0 -> s2s.profile.v1 adapter (local directories only).

Transforms a local LeRobot v3 dataset into a valid ``s2s.profile.v1``
profile that the existing ``s2s-admission`` engine can assess, validate,
manifest and verify. This module contains NO admission logic — it only
extracts evidence and emits the documented profile contract.

Hard rules honoured here:

- ``pyarrow`` is imported lazily; the core package stays dependency-free.
- Only ``codebase_version == "v3.0"`` is accepted. Anything else
  (including v2.1 layouts) is rejected explicitly.
- Unknown/unestablished evidence stays unknown: units, reference frames
  and camera synchronisation are NEVER inferred from feature names,
  FPS values, frame counts or file co-location.
- Camera synchronisation is metadata-only: without explicit sync
  evidence the adapter emits ``NOT_ASSESSED`` / ``ABSENT`` — never
  ``VERIFIED``/``SYNCED``.
- Content integrity is honest about coverage: each episode's declared
  ``content_path`` points at an adapter-generated JSONL extract of the
  episode's actual Parquet rows (hash-covered). Source data/video shard
  SHA-256s are recorded as provenance metadata, NOT as per-episode
  content hashes. Video shards are existence-checked only — never
  decoded or hashed in this version.
"""
import hashlib
import json
import math
import re
import time
from pathlib import Path

ADAPTER_VERSION = "s2s.lerobot_v3_adapter.v1"
EPISODE_IDENTITY_ANCHOR_VERSION = "s2s.episode_identity_anchor.v1"
SUPPORTED_CODEBASE_VERSIONS = frozenset({"v3.0"})

_EPS_BATCH = 8192

# scope columns whose presence/validity determines whether a row can be
# assigned to an episode diagnostic group
_SCOPE_COLUMNS = ("index", "episode_index", "frame_index", "timestamp",
                  "task_index")


def _scope_int_status(value):
    """Strict integer check for scope columns. Returns
    (int_value, status) with status in {"ok", "null", "invalid"}.
    Bools, floats, strings and other types are invalid — never
    silently truncated or parsed."""
    if value is None:
        return None, "null"
    if isinstance(value, bool) or not isinstance(value, int):
        return None, "invalid"
    return value, "ok"


class LeRobotAdapterError(Exception):
    """Structured adapter failure (invalid/missing dataset evidence)."""

    def __init__(self, error, message, **details):
        self.error = error
        self.details = details
        super().__init__(f"{error}: {message}")

    def to_dict(self):
        d = {"error": self.error, "message": str(self),
             "adapter_version": ADAPTER_VERSION}
        d.update(self.details)
        return d


def _require_pyarrow():
    try:
        import pyarrow.parquet as pq  # noqa: F401
    except ImportError as exc:
        raise LeRobotAdapterError(
            "pyarrow_required",
            "the LeRobot v3 adapter requires pyarrow "
            "(install s2s-admission[lerobot] or `pip install pyarrow`)",
        ) from exc
    import pyarrow.parquet as pq
    return pq


def _sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _load_json(path, what):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError as exc:
        raise LeRobotAdapterError(f"{what}_missing",
                                  f"{what} not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise LeRobotAdapterError(f"{what}_invalid_json",
                                  f"{what} is not valid JSON: {exc}") from exc


def _fmt_path(template, chunk_index, file_index, **extra):
    """Render a LeRobot v3 path template like
    ``data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet`` or
    ``videos/{video_key}/chunk-.../file-...mp4``."""
    kwargs = {"chunk_index": int(chunk_index),
              "file_index": int(file_index)}
    kwargs.update(extra)
    return template.format(**kwargs)


# ---------------------------------------------------------------------------
# metadata loading
# ---------------------------------------------------------------------------
def _load_info(root):
    info_path = root / "meta" / "info.json"
    info = _load_json(info_path, "meta/info.json")
    if not isinstance(info, dict):
        raise LeRobotAdapterError("info_invalid",
                                  "meta/info.json is not a JSON object")
    cb = info.get("codebase_version")
    if cb not in SUPPORTED_CODEBASE_VERSIONS:
        raise LeRobotAdapterError(
            "unsupported_format",
            f"unsupported LeRobot codebase_version {cb!r}; "
            f"only {sorted(SUPPORTED_CODEBASE_VERSIONS)} is supported",
            codebase_version=cb)
    for key in ("fps", "features", "data_path", "total_episodes"):
        if key not in info:
            raise LeRobotAdapterError(
                "info_missing_field",
                f"meta/info.json lacks required field '{key}'",
                missing=key)
    if not isinstance(info["features"], dict) or not info["features"]:
        raise LeRobotAdapterError("info_invalid",
                                  "meta/info.json 'features' must be a "
                                  "non-empty object")
    if not isinstance(info["total_episodes"], int) \
            or isinstance(info["total_episodes"], bool) \
            or info["total_episodes"] < 1:
        raise LeRobotAdapterError("info_invalid",
                                  "meta/info.json 'total_episodes' must "
                                  "be a positive integer")
    fps = info.get("fps")
    if not isinstance(fps, (int, float)) or isinstance(fps, bool) \
            or not math.isfinite(fps) or fps <= 0:
        raise LeRobotAdapterError("info_invalid",
                                  "meta/info.json 'fps' must be a "
                                  "positive finite number")
    if "video_path" not in info:
        info["video_path"] = None
    return info


def _load_episode_meta(root, pq):
    """Read all meta/episodes/**/*.parquet shards into a list of dicts."""
    ep_dir = root / "meta" / "episodes"
    files = sorted(ep_dir.rglob("*.parquet")) if ep_dir.is_dir() else []
    if not files:
        raise LeRobotAdapterError(
            "episode_metadata_missing",
            "no meta/episodes/**/*.parquet files found")
    rows = []
    for f in files:
        t = pq.read_table(f)
        rows.extend(t.to_pylist())
    if not rows:
        raise LeRobotAdapterError("episode_metadata_empty",
                                  "episode metadata contains no records")
    return rows


def _col(rec, name, default=None):
    return rec.get(name, default)


def _episode_records(meta_rows):
    """Normalise episode-metadata rows; detect duplicates."""
    eps = []
    seen = set()
    required = ("episode_index", "length", "dataset_from_index",
                "dataset_to_index", "data/chunk_index",
                "data/file_index")
    for i, r in enumerate(meta_rows):
        missing = [k for k in required if k not in r]
        if missing:
            raise LeRobotAdapterError(
                "episode_metadata_invalid",
                f"episode metadata row {i} lacks fields {missing}")
        idx = r["episode_index"]
        if not isinstance(idx, int) or isinstance(idx, bool):
            raise LeRobotAdapterError(
                "episode_metadata_invalid",
                f"episode_index must be an integer, got {idx!r}")
        if idx in seen:
            raise LeRobotAdapterError(
                "duplicate_episode_index",
                f"duplicate episode_index {idx} in episode metadata")
        seen.add(idx)
        for k in ("length", "dataset_from_index", "dataset_to_index",
                  "data/chunk_index", "data/file_index"):
            v = r[k]
            if not isinstance(v, int) or isinstance(v, bool):
                raise LeRobotAdapterError(
                    "episode_metadata_invalid",
                    f"field '{k}' must be an integer, got {v!r}")
        length = r["length"]
        frm, to = r["dataset_from_index"], r["dataset_to_index"]
        if length < 0 or to - frm != length or length == 0:
            raise LeRobotAdapterError(
                "episode_metadata_invalid",
                f"episode {idx}: inconsistent length/row-range "
                f"(length={length}, from={frm}, to={to})")
        videos = {}
        for k, v in r.items():
            if k.startswith("videos/") and k.endswith("/chunk_index"):
                cam = k[len("videos/"):-len("/chunk_index")]
                videos.setdefault(cam, {})["chunk_index"] = v
            elif k.startswith("videos/") \
                    and k.endswith("/file_index"):
                cam = k[len("videos/"):-len("/file_index")]
                videos.setdefault(cam, {})["file_index"] = v
            elif k.startswith("videos/") \
                    and k.endswith("/from_timestamp"):
                cam = k[len("videos/"):-len("/from_timestamp")]
                videos.setdefault(cam, {})["from_timestamp"] = v
            elif k.startswith("videos/") \
                    and k.endswith("/to_timestamp"):
                cam = k[len("videos/"):-len("/to_timestamp")]
                videos.setdefault(cam, {})["to_timestamp"] = v
        eps.append({
            "episode_index": idx,
            "length": length,
            "from_index": frm,
            "to_index": to,
            "data_chunk": r["data/chunk_index"],
            "data_file": r["data/file_index"],
            "videos": videos,
            "tasks": r.get("tasks") or [],
            "meta_chunk": r.get("meta/episodes/chunk_index"),
            "meta_file": r.get("meta/episodes/file_index"),
        })
    eps.sort(key=lambda e: e["episode_index"])
    return eps


# ---------------------------------------------------------------------------
# actual Parquet row inspection (bounded memory)
# ---------------------------------------------------------------------------
def _finite_iter(values):
    """Yield False on the first non-finite/non-numeric value."""
    for row in values:
        flat = row if isinstance(row, list) else [row]
        for v in flat:
            if isinstance(v, bool) or v is None:
                continue
            if isinstance(v, (int, float)):
                if not math.isfinite(v):
                    return False
            else:
                return False
    return True


_SHARD_PART_RE = re.compile(r"^(?:chunk|file)-(\d+)$")


def _shard_sort_key(path):
    """Order data shards by (chunk_index, file_index) parsed from path
    parts (``chunk-000``/``file-000``); unparsed paths sort last by
    string. Deterministic regardless of filesystem discovery order."""
    chunk = file = -1
    for part in path.parts:
        m = _SHARD_PART_RE.match(part)
        if m:
            if part.startswith("chunk-"):
                chunk = int(m.group(1))
            else:
                file = int(m.group(1))
    return (chunk, file, str(path))


def _data_shard_segments(root, pq):
    """Ordered data shards with cumulative global row offsets.

    LeRobot v3 stores rows in ``data/chunk-XXX/file-YYY.parquet`` files
    ordered by (chunk_index, file_index); the global row index runs
    0..total_frames-1 across the concatenation of all files. Returns a
    list of dicts ``{path, rel, start, num_rows}`` where ``start`` is
    the global index of the file's first row."""
    files = sorted((root / "data").rglob("*.parquet"),
                   key=_shard_sort_key)
    segs = []
    offset = 0
    for f in files:
        n = pq.ParquetFile(str(f)).metadata.num_rows
        segs.append({
            "path": f,
            "rel": f.relative_to(root).as_posix(),
            "start": offset,
            "end": offset + n,
            "num_rows": n,
        })
        offset += n
    return segs


def _iter_episode_rows(pq, segments, from_index, to_index,
                       columns, batch_size=_EPS_BATCH):
    """Yield (global_row_index, row_dict) for rows in [from,to).

    ``segments`` is the ordered shard list from
    ``_data_shard_segments``; the global row index is the shard's
    cumulative start offset plus the row's position within that file —
    NOT the position within a single file. Episodes may span shard
    boundaries."""
    wanted = set(columns)
    for seg in segments:
        if seg["end"] <= from_index or seg["start"] >= to_index:
            continue
        pf = pq.ParquetFile(str(seg["path"]))
        pos = 0
        for batch in pf.iter_batches(batch_size=batch_size):
            names = batch.schema.names
            n = batch.num_rows
            for i in range(n):
                g = seg["start"] + pos + i
                if g < from_index:
                    continue
                if g >= to_index:
                    return
                row = {c: batch.column(names.index(c))[i].as_py()
                       for c in names if c in wanted}
                yield g, row
            pos += n


def _scan_episode(pq, root, info, ep, segments=None):
    """Inspect the actual Parquet rows for one episode.

    Returns (scan_result, problems) where problems is a list of
    machine-readable integrity issues."""
    problems = []
    rel = _fmt_path(info["data_path"], ep["data_chunk"], ep["data_file"])
    declared_shard = root / rel
    if not declared_shard.is_file():
        raise LeRobotAdapterError(
            "data_shard_missing",
            f"data shard for episode {ep['episode_index']} not found: "
            f"{rel}",
            episode_index=ep["episode_index"], path=rel)
    if segments is None:
        segments = _data_shard_segments(root, pq)
    # shards actually contributing rows to this episode's range
    ep_segments = [s for s in segments
                   if s["end"] > ep["from_index"]
                   and s["start"] < ep["to_index"]]

    features = info["features"]
    video_keys = {k for k, f in features.items()
                  if isinstance(f, dict) and f.get("dtype") == "video"}
    tabular = {k: f for k, f in features.items() if k not in video_keys}
    action_name = "action" if "action" in tabular else None
    state_names = sorted(k for k in tabular
                         if k.startswith("observation.")
                         and tabular[k].get("dtype") != "video")

    wanted = {"episode_index", "frame_index", "timestamp", "index"}
    wanted |= {action_name} if action_name else set()
    wanted |= set(state_names)
    wanted |= {k for k in tabular if k in ("action",)}
    wanted = {w for w in wanted if w}

    # column presence is the union over the shards that actually
    # contribute rows to this episode (an episode may span files)
    seg_schemas = [set(pq.ParquetFile(str(s["path"]))
                           .schema_arrow.names)
                   for s in ep_segments] or [set()]
    shard_cols = set().union(*seg_schemas)
    columns_present = {c: (c in shard_cols) for c in _SCOPE_COLUMNS}
    ep_col_present = "episode_index" in shard_cols

    n_rows = 0
    ep_null_rows = 0
    ep_invalid_rows = 0
    ep_mismatch_rows = 0
    idx_pos_mismatch_rows = 0
    idx_pos_mismatches = []
    ts_prev = None
    ts_monotonic = True
    ts_seen = False
    frame_indices = []
    global_indices = []
    action_finite = True
    action_dim_declared = None
    action_dim_actual_ok = True
    action_dim_seen = None
    state_finite = True
    state_seen = False

    if action_name:
        shp = tabular[action_name].get("shape") or []
        try:
            action_dim_declared = int(math.prod(
                [int(d) for d in shp])) if shp else None
        except (TypeError, ValueError):
            action_dim_declared = None

    try:
        gen = _iter_episode_rows(pq, ep_segments, ep["from_index"],
                                 ep["to_index"], wanted)
        for g, row in gen:
            n_rows += 1
            if ep_col_present:
                ev, est = _scope_int_status(row.get("episode_index"))
                if est == "null":
                    ep_null_rows += 1
                elif est == "invalid":
                    ep_invalid_rows += 1
                elif ev != ep["episode_index"]:
                    ep_mismatch_rows += 1
            fi = row.get("frame_index")
            if fi is not None:
                frame_indices.append(fi)
            gi = row.get("index")
            if gi is not None:
                global_indices.append(gi)
                giv, gist = _scope_int_status(gi)
                if gist == "ok" and giv != g:
                    idx_pos_mismatch_rows += 1
                    if len(idx_pos_mismatches) < 50:
                        seg = next(
                            (s for s in ep_segments
                             if s["start"] <= g < s["end"]), None)
                        idx_pos_mismatches.append({
                            "shard": seg["rel"] if seg else None,
                            "shard_row": (g - seg["start"])
                            if seg else None,
                            "expected_global_index": g,
                            "actual_index": giv,
                            "episode_index": ep["episode_index"],
                        })
            ts = row.get("timestamp")
            if ts is not None:
                ts_seen = True
                if not isinstance(ts, (int, float)) \
                        or isinstance(ts, bool) \
                        or not math.isfinite(ts):
                    ts_monotonic = False
                    problems.append({
                        "code": "timestamp_non_finite",
                        "row": n_rows - 1})
                elif ts_prev is not None and ts < ts_prev:
                    ts_monotonic = False
                    problems.append({
                        "code": "timestamp_non_monotonic",
                        "row": n_rows - 1,
                        "previous": ts_prev, "value": ts})
                else:
                    ts_prev = ts
            if action_name:
                av = row.get(action_name)
                if av is None:
                    action_finite = False
                    problems.append({"code": "action_missing_value",
                                     "row": n_rows - 1})
                else:
                    flat = av if isinstance(av, list) else [av]
                    if action_dim_seen is None:
                        action_dim_seen = len(flat)
                    elif len(flat) != action_dim_seen:
                        action_dim_actual_ok = False
                        problems.append({
                            "code": "action_dim_inconsistent",
                            "row": n_rows - 1,
                            "expected": action_dim_seen,
                            "actual": len(flat)})
                    for v in flat:
                        if isinstance(v, bool) or v is None:
                            continue
                        if not isinstance(v, (int, float)) \
                                or not math.isfinite(v):
                            action_finite = False
                            problems.append({
                                "code": "action_non_finite",
                                "row": n_rows - 1})
                            break
            for s in state_names:
                sv = row.get(s)
                if sv is None:
                    continue
                state_seen = True
                flat = sv if isinstance(sv, list) else [sv]
                for v in flat:
                    if isinstance(v, bool) or v is None:
                        continue
                    if not isinstance(v, (int, float)) \
                            or not math.isfinite(v):
                        state_finite = False
                        problems.append({
                            "code": "observation_non_finite",
                            "feature": s, "row": n_rows - 1})
                        break
                if not state_finite:
                    break
            if not action_finite and not state_finite:
                # keep scanning for row/frame/timestamp integrity but
                # stop emitting duplicate finiteness problems
                pass
    except Exception as exc:  # parquet-level corruption
        raise LeRobotAdapterError(
            "data_shard_unreadable",
            f"data shard for episode {ep['episode_index']} could not "
            f"be read: {exc}",
            episode_index=ep["episode_index"], path=rel) from exc

    # ---- integrity checks on collected observations ----
    if n_rows != ep["length"]:
        problems.append({
            "code": "row_count_mismatch",
            "declared_length": ep["length"], "actual_rows": n_rows})
    if not ep_col_present:
        # the data shard carries no episode_index column at all, so no
        # row-to-episode assignment can be established for this episode
        problems.append({
            "code": "episode_index_column_absent",
            "episode_index": ep["episode_index"],
            "detail": "data shard has no episode_index column; "
                      "row-to-episode assignment cannot be established"})
    else:
        if ep_null_rows:
            problems.append({
                "code": "episode_index_null_rows",
                "episode_index": ep["episode_index"],
                "rows": ep_null_rows,
                "detail": "rows with null episode_index cannot be "
                          "assigned to a declared episode"})
        if ep_invalid_rows:
            problems.append({
                "code": "episode_index_invalid_rows",
                "episode_index": ep["episode_index"],
                "rows": ep_invalid_rows,
                "detail": "rows with non-integer episode_index cannot "
                          "be assigned to a declared episode"})
        if ep_mismatch_rows:
            problems.append({"code": "episode_index_mismatch",
                             "expected": ep["episode_index"],
                             "rows": ep_mismatch_rows})
    if frame_indices:
        if len(set(frame_indices)) != len(frame_indices):
            problems.append({"code": "duplicate_frame_index"})
        # frame_index semantics: per-episode 0..len-1 OR global range.
        lo, hi = min(frame_indices), max(frame_indices)
        contiguous_local = (lo == 0 and hi == ep["length"] - 1
                            and len(set(frame_indices)) == ep["length"])
        contiguous_global = (lo == ep["from_index"]
                            and hi == ep["to_index"] - 1
                            and len(set(frame_indices)) == ep["length"])
        if not (contiguous_local or contiguous_global):
            problems.append({
                "code": "frame_index_not_contiguous",
                "min": lo, "max": hi, "unique":
                len(set(frame_indices))})
    if global_indices:
        if len(set(global_indices)) != len(global_indices):
            problems.append({"code": "duplicate_global_index"})
        if min(global_indices) != ep["from_index"] \
                or max(global_indices) != ep["to_index"] - 1:
            problems.append({
                "code": "global_index_range_mismatch",
                "min": min(global_indices), "max": max(global_indices),
                "expected": [ep["from_index"], ep["to_index"] - 1]})
    if idx_pos_mismatch_rows:
        problems.append({
            "code": "global_index_position_mismatch",
            "rows": idx_pos_mismatch_rows,
            "mismatches": idx_pos_mismatches,
            "mismatches_truncated": max(
                0, idx_pos_mismatch_rows - len(idx_pos_mismatches)),
            "detail": "index column value differs from the row's "
                      "computed global position across ordered data "
                      "shards; each entry gives shard, row position "
                      "within the shard, expected global index, "
                      "actual index value and episode_index"})

    dim_ok = True
    dim = None
    if action_name:
        if action_dim_declared is None:
            dim = action_dim_seen
            dim_ok = dim is not None
        else:
            dim = action_dim_declared
            dim_ok = (action_dim_seen == action_dim_declared
                      and action_dim_actual_ok)

    verified_pair = bool(
        action_name and state_seen and action_finite
        and state_finite and dim is not None and dim_ok)

    return {
        "episode_index": ep["episode_index"],
        "n_rows": n_rows,
        "data_shard": rel,
        "data_shard_path": str(declared_shard),
        "data_shards": [{
            "path": s["rel"],
            "row_range": [max(ep["from_index"], s["start"]),
                          min(ep["to_index"], s["end"])],
        } for s in ep_segments],
        "columns_present": columns_present,
        "episode_index_null_rows": ep_null_rows,
        "episode_index_invalid_rows": ep_invalid_rows,
        "episode_index_mismatch_rows": ep_mismatch_rows,
        "action_feature": action_name,
        "state_features": state_names,
        "video_features": sorted(video_keys),
        "timestamp_seen": ts_seen,
        "timestamp_monotonic": ts_monotonic,
        "action_all_finite": action_finite if action_name else None,
        "state_all_finite": (state_finite if state_seen else None),
        "action_dim": dim,
        "action_dim_ok": dim_ok,
        "verified_pair": verified_pair,
        "problems": problems,
    }, problems


# ---------------------------------------------------------------------------
# profile construction
# ---------------------------------------------------------------------------
def _episode_content_path(ep_idx):
    return f"content/lerobot_ep_{ep_idx:06d}.jsonl"


# ---------------------------------------------------------------------------
# dataset fingerprint + episode-identity sidecar (s2s.episode_identity_anchor.v1)
# ---------------------------------------------------------------------------
def dataset_fingerprint(info, all_eps):
    """Deterministic fingerprint binding an identity sidecar to this
    exact dataset declaration (info.json identity fields + declared
    episode metadata). Does NOT cover data content — it identifies
    WHICH dataset the sidecar was authored for."""
    payload = {
        "dataset_id": info.get("dataset_id"),
        "codebase_version": info.get("codebase_version"),
        "fps": info.get("fps"),
        "total_episodes": info.get("total_episodes"),
        "total_frames": info.get("total_frames"),
        "episodes": sorted(
            [e["episode_index"], e["length"], e["from_index"],
             e["to_index"]] for e in all_eps),
    }
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()


def compute_dataset_fingerprint(root):
    """Public helper: fingerprint a local LeRobot v3 dataset root so a
    sidecar author can populate ``dataset_binding.dataset_fingerprint``.
    Requires pyarrow (lazy)."""
    pq = _require_pyarrow()
    root = Path(root).expanduser().resolve()
    info = _load_info(root)
    all_eps = _episode_records(_load_episode_meta(root, pq))
    return dataset_fingerprint(info, all_eps)


def _load_episode_identity_anchor(path, fingerprint, declared_indices):
    """Load and validate an ``s2s.episode_identity_anchor.v1`` sidecar.

    Raises LeRobotAdapterError on any validation failure — an invalid
    or foreign-dataset sidecar is rejected, never silently accepted.
    Returns the validated anchor dict."""
    anchor = _load_json(path, "episode_identity_anchor")
    if not isinstance(anchor, dict):
        raise LeRobotAdapterError(
            "episode_identity_anchor_invalid",
            "episode identity anchor is not a JSON object")
    if anchor.get("anchor_version") != EPISODE_IDENTITY_ANCHOR_VERSION:
        raise LeRobotAdapterError(
            "episode_identity_anchor_invalid",
            f"unsupported anchor_version "
            f"{anchor.get('anchor_version')!r}; expected "
            f"{EPISODE_IDENTITY_ANCHOR_VERSION!r}")
    binding = anchor.get("dataset_binding")
    if not isinstance(binding, dict) \
            or not binding.get("dataset_fingerprint"):
        raise LeRobotAdapterError(
            "episode_identity_anchor_invalid",
            "dataset_binding.dataset_fingerprint is required")
    if binding["dataset_fingerprint"] != fingerprint:
        raise LeRobotAdapterError(
            "episode_identity_anchor_dataset_mismatch",
            "sidecar dataset_fingerprint does not match this dataset; "
            "refusing to apply an anchor authored for different data",
            sidecar_fingerprint=binding["dataset_fingerprint"],
            dataset_fingerprint=fingerprint)
    prov = anchor.get("provenance")
    if not isinstance(prov, dict):
        raise LeRobotAdapterError(
            "episode_identity_anchor_invalid",
            "provenance object is required")
    if prov.get("independent_of_lerobot_episode_index") is not True:
        raise LeRobotAdapterError(
            "episode_identity_anchor_not_independent",
            "provenance.independent_of_lerobot_episode_index must be "
            "true; a mapping derived from the same episode_index "
            "assignment being tested cannot verify identity",
            provenance=prov)
    ep_map = anchor.get("episode_map")
    if not isinstance(ep_map, dict) or not ep_map:
        raise LeRobotAdapterError(
            "episode_identity_anchor_invalid",
            "episode_map must be a non-empty object mapping "
            "source_episode_id -> expected episode_index")
    for sid, eidx in ep_map.items():
        if not isinstance(sid, str) or not sid.strip():
            raise LeRobotAdapterError(
                "episode_identity_anchor_invalid",
                f"episode_map key must be a non-empty string, "
                f"got {sid!r}")
        if not isinstance(eidx, int) or isinstance(eidx, bool):
            raise LeRobotAdapterError(
                "episode_identity_anchor_invalid",
                f"episode_map[{sid!r}] must be an integer "
                f"episode_index, got {eidx!r}")
        if eidx not in declared_indices:
            raise LeRobotAdapterError(
                "episode_identity_anchor_invalid",
                f"episode_map[{sid!r}]={eidx} is not a declared "
                f"episode_index in this dataset")
    rows = anchor.get("rows")
    if not isinstance(rows, list):
        raise LeRobotAdapterError(
            "episode_identity_anchor_invalid",
            "rows must be a list of {index, source_episode_id} "
            "objects")
    seen_idx = set()
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            raise LeRobotAdapterError(
                "episode_identity_anchor_invalid",
                f"rows[{i}] must be an object")
        idx = r.get("index")
        if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
            raise LeRobotAdapterError(
                "episode_identity_anchor_invalid",
                f"rows[{i}].index must be a non-negative integer, "
                f"got {idx!r}")
        if idx in seen_idx:
            raise LeRobotAdapterError(
                "episode_identity_anchor_duplicate_index",
                f"duplicate global row index {idx} in sidecar")
        seen_idx.add(idx)
        sid = r.get("source_episode_id")
        if not isinstance(sid, str) or not sid.strip():
            raise LeRobotAdapterError(
                "episode_identity_anchor_invalid",
                f"rows[{i}].source_episode_id must be a non-empty "
                f"string, got {sid!r}")
        if sid not in ep_map:
            raise LeRobotAdapterError(
                "episode_identity_anchor_unknown_source_episode",
                f"rows[{i}].source_episode_id {sid!r} has no entry "
                f"in episode_map")
    return anchor


def _scan_scope_columns(pq, root):
    """Single lightweight columnar pass over data/**/*.parquet
    collecting only scope/identity columns (index, episode_index,
    frame_index, timestamp, task_index) for dataset-level row
    accounting and sidecar verification.

    Returns a dict; ``index_map`` maps each observed global ``index``
    value to its ``episode_index`` column value ("__duplicate__" when
    the index value occurs more than once). Built only when both
    columns are present with valid integer values."""
    files = sorted((root / "data").rglob("*.parquet"))
    out = {
        "data_files": len(files),
        "total_rows": 0,
        "columns_present_files": {c: 0 for c in _SCOPE_COLUMNS},
        "index_null": 0,
        "index_invalid": 0,
        "index_duplicate_extras": 0,
        "index_values_seen": set(),
        "episode_index_null": 0,
        "episode_index_invalid": 0,
        "episode_index_value_counts": {},
        "task_index_value_counts": {},
        "task_index_null": 0,
        "task_index_invalid": 0,
        "frame_index_null": 0,
        "timestamp_null": 0,
        "index_map": {},
        "index_map_usable": False,
    }
    for f in files:
        pf = pq.ParquetFile(str(f))
        names = set(pf.schema_arrow.names)
        out["total_rows"] += pf.metadata.num_rows
        for c in _SCOPE_COLUMNS:
            if c in names:
                out["columns_present_files"][c] += 1
        want = [c for c in ("index", "episode_index", "frame_index",
                            "timestamp", "task_index") if c in names]
        if not want:
            continue
        idx_col = []
        ep_col = []
        fi_col = []
        ts_col = []
        tk_col = []
        for batch in pf.iter_batches(batch_size=_EPS_BATCH,
                                     columns=want):
            bnames = batch.schema.names
            def col(name):
                return (batch.column(bnames.index(name)).to_pylist()
                        if name in bnames else None)
            idx_col.extend(col("index") or [])
            ep_col.extend(col("episode_index") or [])
            fi_col.extend(col("frame_index") or [])
            ts_col.extend(col("timestamp") or [])
            tk_col.extend(col("task_index") or [])
        n = len(idx_col) if idx_col else pf.metadata.num_rows
        # pad shorter column lists defensively (parquet columns in one
        # file always share row count; guard anyway)
        def pad(lst):
            return lst + [None] * (n - len(lst))
        idx_col, ep_col = pad(idx_col), pad(ep_col)
        fi_col, ts_col, tk_col = (pad(fi_col), pad(ts_col),
                                  pad(tk_col))
        have_idx = "index" in names
        have_ep = "episode_index" in names
        have_tk = "task_index" in names
        for i in range(n):
            if have_idx:
                iv, ist = _scope_int_status(idx_col[i])
                if ist == "null":
                    out["index_null"] += 1
                elif ist == "invalid":
                    out["index_invalid"] += 1
                elif iv in out["index_values_seen"]:
                    out["index_duplicate_extras"] += 1
                    if have_ep:
                        ev2, _ = _scope_int_status(ep_col[i])
                        out["index_map"][iv] = "__duplicate__"
                else:
                    out["index_values_seen"].add(iv)
                    if have_ep:
                        ev2, _ = _scope_int_status(ep_col[i])
                        out["index_map"][iv] = (
                            ev2 if ev2 is not None else "__invalid__")
            if have_ep:
                ev, est = _scope_int_status(ep_col[i])
                if est == "null":
                    out["episode_index_null"] += 1
                elif est == "invalid":
                    out["episode_index_invalid"] += 1
                else:
                    out["episode_index_value_counts"][ev] = \
                        out["episode_index_value_counts"].get(ev, 0) + 1
            if have_tk:
                tv, tst = _scope_int_status(tk_col[i])
                if tst == "null":
                    out["task_index_null"] += 1
                elif tst == "invalid":
                    out["task_index_invalid"] += 1
                elif tst == "ok":
                    out["task_index_value_counts"][tv] = \
                        out["task_index_value_counts"].get(tv, 0) + 1
            if "frame_index" in names and fi_col[i] is None:
                out["frame_index_null"] += 1
            if "timestamp" in names and ts_col[i] is None:
                out["timestamp_null"] += 1
    out["index_values_seen"] = None  # set not JSON-serialisable
    out["index_map_usable"] = bool(
        out["index_map"]
        and out["columns_present_files"]["index"] > 0
        and out["columns_present_files"]["episode_index"] > 0)
    return out


def _episode_range_owner(all_eps):
    """Return a function mapping a global row index to the declared
    episode whose [from_index, to_index) contains it, or None."""
    ivs = sorted((e["from_index"], e["to_index"], e["episode_index"])
                 for e in all_eps)
    import bisect
    starts = [f for f, _, _ in ivs]

    def owner(idx):
        i = bisect.bisect_right(starts, idx) - 1
        if i < 0:
            return None
        f, t, eidx = ivs[i]
        return eidx if f <= idx < t else None
    return owner


def _structural_consistency(info, all_eps, scope, ep_reports,
                            full_selection):
    """Dataset-level structural consistency: declared episode metadata
    vs observed data columns. REPORT-ONLY — never feeds eligibility
    verdicts. Distinct from independent identity verification."""
    declared = {e["episode_index"] for e in all_eps}
    length_of = {e["episode_index"]: e["length"] for e in all_eps}
    ep_index_files = scope["columns_present_files"]["episode_index"]
    ep_index_absent_everywhere = (
        scope["data_files"] > 0 and ep_index_files == 0)
    # column-derived findings are only meaningful when the
    # episode_index column exists in at least one data file
    col_counts = (scope["episode_index_value_counts"]
                  if not ep_index_absent_everywhere else {})
    col_eps = set(col_counts)
    undeclared = sorted(col_eps - declared)
    no_rows_claimed = (sorted(declared - col_eps)
                       if not ep_index_absent_everywhere else [])
    count_mismatches = sorted(
        ep for ep, c in col_counts.items()
        if ep in length_of and c != length_of[ep])

    # declared-range partition analysis (global index space)
    ivs = sorted((e["from_index"], e["to_index"], e["episode_index"])
                 for e in all_eps)
    overlaps, gaps, covered = [], 0, 0
    prev_to = None
    for f, t, eidx in ivs:
        if prev_to is not None:
            if f < prev_to:
                overlaps.append({"episode_index": eidx,
                                 "from_index": f,
                                 "overlaps_previous_until": prev_to})
            elif f > prev_to:
                gaps += f - prev_to
        covered += t - f
        prev_to = max(prev_to or t, t)
    total_frames = info.get("total_frames")
    uncovered_tail = None
    if isinstance(total_frames, int) and covered <= total_frames:
        uncovered_tail = total_frames - covered

    per_episode = []
    for rep in ep_reports:
        codes = [p["code"] for p in rep.get("integrity_problems", [])]
        eidx = rep["episode_index"]
        if ep_index_absent_everywhere or any(
                c == "episode_index_column_absent" for c in codes):
            status = "not_assessable"
        elif codes:
            status = "inconsistent"
        else:
            status = "consistent"
        per_episode.append({
            "episode_index": eidx,
            "status": status,
            "problem_codes": codes,
        })

    dataset_problems = []
    total_ep_declared = info.get("total_episodes")
    if isinstance(total_ep_declared, int) \
            and not isinstance(total_ep_declared, bool) \
            and total_ep_declared != len(all_eps):
        dataset_problems.append({
            "code": "episode_metadata_count_mismatch",
            "info_total_episodes": total_ep_declared,
            "episode_metadata_rows": len(all_eps)})
    if undeclared:
        dataset_problems.append({
            "code": "undeclared_episode_index_values",
            "episode_indices": undeclared,
            "rows": sum(col_counts[e] for e in undeclared)})
    if no_rows_claimed:
        dataset_problems.append({
            "code": "declared_episodes_with_no_matching_rows",
            "episode_indices": no_rows_claimed})
    if count_mismatches:
        dataset_problems.append({
            "code": "episode_column_row_count_mismatch",
            "episodes": count_mismatches,
            "detail": "episode_index column value counts differ "
                      "from declared episode lengths"})
    if overlaps:
        dataset_problems.append({
            "code": "declared_range_overlap", "overlaps": overlaps})
    if gaps or uncovered_tail:
        dataset_problems.append({
            "code": "declared_range_gaps",
            "uncovered_index_space_rows": gaps + (uncovered_tail or 0),
            "detail": "global index ranges not covered by any "
                      "declared episode (estimated orphan rows)"})
    if scope["index_duplicate_extras"]:
        dataset_problems.append({
            "code": "duplicate_global_index_values",
            "extra_occurrences": scope["index_duplicate_extras"]})
    if scope["episode_index_null"] or scope["episode_index_invalid"]:
        dataset_problems.append({
            "code": "unassigned_episode_index_rows",
            "null_rows": scope["episode_index_null"],
            "invalid_rows": scope["episode_index_invalid"]})

    if ep_index_absent_everywhere:
        status = "not_assessable"
    elif dataset_problems or any(
            p["status"] == "inconsistent" for p in per_episode):
        status = "inconsistent"
    else:
        status = "consistent"

    return {
        "status": status,
        "scope": "structural_consistency",
        "definition": "declared episode metadata (meta/episodes) and "
                      "observed data-column consistency only; NOT "
                      "independent verification of source episode "
                      "identity",
        "selection": "full" if full_selection else "partial",
        "declared_episodes": len(all_eps),
        "episodes_assessed": len(per_episode),
        "per_episode": per_episode,
        "dataset_problems": dataset_problems,
        "undeclared_episode_indices": undeclared,
        "declared_episodes_without_data_rows": no_rows_claimed,
        "episode_index_column_files": ep_index_files,
        "data_files": scope["data_files"],
    }


def _episode_identity_verify(anchor, scope, all_eps, info):
    """Independent episode-identity verification via sidecar.

    Outcomes: VERIFIED / MISMATCH / NOT_VERIFIABLE. For each mapped
    row the sidecar's expected episode_index (via episode_map) is
    compared against BOTH the observed episode_index column value and
    the declared-range owner of the row's global index. MISMATCH is
    warning-only; NOT_VERIFIABLE never changes admission."""
    base = {
        "anchor_version": anchor.get("anchor_version"),
        "dataset_fingerprint":
            (anchor.get("dataset_binding") or {}).get(
                "dataset_fingerprint"),
        "provenance": anchor.get("provenance"),
    }
    if not scope["index_map_usable"]:
        return {**base, "status": "NOT_VERIFIABLE",
                "reason": "dataset lacks usable index/episode_index "
                          "columns; sidecar rows cannot be located"}
    owner = _episode_range_owner(all_eps)
    ep_map = anchor["episode_map"]
    rows = anchor.get("rows") or []
    index_map = scope["index_map"]
    anchor_indices = {r["index"] for r in rows}
    checked = unmatched = mismatched = 0
    mismatches = []
    per_episode = {}
    for r in rows:
        idx = r["index"]
        expected = ep_map[r["source_episode_id"]]
        actual_col = index_map.get(idx, "__absent__")
        if actual_col == "__absent__":
            unmatched += 1
            continue
        checked += 1
        range_owner = owner(idx)
        ok = (actual_col == expected and range_owner == expected)
        if not ok:
            mismatched += 1
            mismatches.append({
                "index": idx,
                "source_episode_id": r["source_episode_id"],
                "expected_episode_index": expected,
                "observed_episode_index_column":
                    actual_col if actual_col != "__duplicate__"
                    else "duplicate_global_index",
                "declared_range_owner": range_owner,
            })
            for e in (expected, range_owner, actual_col
                      if isinstance(actual_col, int) else None):
                if e is not None:
                    per_episode[e] = per_episode.get(e, 0) + 1
    if mismatched:
        status = "MISMATCH"
    elif checked:
        status = "VERIFIED"
    else:
        status = "NOT_VERIFIABLE"
    return {
        **base,
        "status": status,
        "rows_mapped": len(rows),
        "rows_checked": checked,
        "rows_unmatched": unmatched,
        "rows_mismatched": mismatched,
        "dataset_rows_total": scope["total_rows"],
        "dataset_rows_not_covered_by_anchor": len(
            [k for k in index_map if k not in anchor_indices]),
        "mismatches": mismatches[:50],
        "mismatches_truncated": max(0, mismatched - 50),
        "episodes_involved": sorted(per_episode),
        "note": "VERIFIED/MISMATCH cover only sidecar-mapped rows; "
                "unmapped dataset rows are not independently "
                "verified. MISMATCH is warning-only and does not "
                "change admission verdicts.",
    }


def _no_anchor_identity():
    return {
        "status": "NOT_VERIFIABLE",
        "reason": "no_episode_identity_anchor_supplied",
        "detail": "no independent source-identity sidecar was "
                  "provided; structural consistency may be assessed "
                  "but episode identity cannot be independently "
                  "verified",
    }


def build_profile(root, out_dir=None, episodes=None, dataset_id=None,
                  scan_rows=True, episode_identity_anchor=None):
    """Build a ``s2s.profile.v1`` profile + adapter report for a local
    LeRobot v3 dataset directory.

    Returns ``(profile, report)``. The profile is also written to
    ``<out_dir>/profile.json`` when ``out_dir`` is given, together with
    per-episode content extracts under ``<out_dir>/content/``.
    """
    pq = _require_pyarrow()
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise LeRobotAdapterError("dataset_root_missing",
                                  f"dataset root not found: {root}")
    info = _load_info(root)
    meta_rows = _load_episode_meta(root, pq)
    all_eps = _episode_records(meta_rows)

    if episodes is None:
        selected = all_eps
    else:
        want = set(int(e) for e in episodes)
        selected = [e for e in all_eps if e["episode_index"] in want]
        missing = sorted(want - {e["episode_index"] for e in selected})
        if missing:
            raise LeRobotAdapterError(
                "episodes_not_found",
                f"episode indices not present in dataset: {missing}",
                missing=missing)

    ds_id = dataset_id or f"lerobot-v3:{root.name}"
    out_dir = Path(out_dir) if out_dir else None
    content_dir = out_dir / "content" if out_dir else None
    if content_dir:
        content_dir.mkdir(parents=True, exist_ok=True)

    # optional tasks.parquet (task names for the report only)
    tasks = {}
    tasks_path = root / "meta" / "tasks.parquet"
    if tasks_path.is_file():
        try:
            tt = pq.read_table(tasks_path).to_pylist()
            for r in tt:
                ti = r.get("task_index")
                name = r.get("__index_level_0__") or r.get("task") \
                    or r.get("tasks")
                if ti is not None and name is not None:
                    tasks[int(ti)] = str(name)
        except Exception:
            tasks = {}

    # declared video features
    features = info["features"]
    video_keys = sorted(k for k, f in features.items()
                        if isinstance(f, dict)
                        and f.get("dtype") == "video")

    profile_eps = []
    report_eps = []
    warnings = []
    shard_hash_cache = {}
    data_segments = _data_shard_segments(root, pq)
    t0 = time.time()
    rows_scanned = 0

    for ep in selected:
        scan, _probs = _scan_episode(pq, root, info, ep,
                                     segments=data_segments)
        rows_scanned += scan["n_rows"]
        eidx = ep["episode_index"]

        # ---- integrity -> eligibility verdict ----
        reasons = []
        integrity_bad = False
        for p in scan["problems"]:
            integrity_bad = True
            reasons.append(f"data_integrity:{p['code']}")
        if scan["action_feature"] is None:
            integrity_bad = True
            reasons.append("no_action_feature_declared")
        if not scan["verified_pair"] and not any(
                r.startswith("data_integrity") for r in reasons):
            reasons.append("verified_pair_not_established")
            integrity_bad = True
        verdict = "INADMISSIBLE" if integrity_bad else "ADMISSIBLE"

        # ---- content extract (actual scanned rows) ----
        content_rel = None
        content_sha = None
        n_written = 0
        if content_dir is not None:
            # re-scan bounded rows for the extract (same range,
            # across whichever shards contribute to it)
            wanted = {"episode_index", "frame_index", "timestamp",
                      "index"}
            tabular = {k: f for k, f in features.items()
                       if not (isinstance(f, dict)
                               and f.get("dtype") == "video")}
            wanted |= set(tabular)
            lines = []
            for _g, row in _iter_episode_rows(
                    pq, data_segments, ep["from_index"],
                    ep["to_index"], wanted):
                lines.append(json.dumps(row, sort_keys=True,
                                        separators=(",", ":")))
            n_written = len(lines)
            cp = _episode_content_path(eidx)
            (content_dir / Path(cp).name).write_text(
                "\n".join(lines) + ("\n" if lines else ""))
            content_rel = cp
            content_sha = _sha256_file(content_dir / Path(cp).name)

        # ---- source shard hashes (metadata coverage, not content) ----
        # every data shard contributing rows to this episode is hashed
        # with the exact global row sub-range it supplies
        prov_shards = []
        for ds in scan.get("data_shards", []):
            shard_abs = root / ds["path"]
            if shard_abs.is_file():
                if ds["path"] not in shard_hash_cache:
                    shard_hash_cache[ds["path"]] = _sha256_file(
                        shard_abs)
                prov_shards.append({
                    "role": "data",
                    "path": ds["path"],
                    "sha256": shard_hash_cache[ds["path"]],
                    "row_range": ds["row_range"],
                })
        video_entries = []
        for cam in video_keys:
            vm = ep["videos"].get(cam, {})
            vrel = None
            if "chunk_index" in vm and "file_index" in vm \
                    and info.get("video_path"):
                vrel = _fmt_path(info["video_path"],
                                 vm["chunk_index"], vm["file_index"],
                                 video_key=cam)
            exists = bool(vrel and (root / vrel).is_file())
            video_entries.append({
                "camera": cam,
                "path": vrel,
                "exists": exists,
                "from_timestamp": vm.get("from_timestamp"),
                "to_timestamp": vm.get("to_timestamp"),
                "declared_fps": (features[cam].get("video_info") or {})
                .get("video.fps")
                or features[cam].get("fps"),
                "hashed": False,
            })
            if vrel and not exists:
                warnings.append({
                    "code": "video_shard_missing",
                    "episode_index": eidx, "camera": cam,
                    "path": vrel})
        prov_shards.extend(
            {"role": "video", "path": v["path"], "exists": v["exists"],
             "hashed": False} for v in video_entries if v["path"])

        # ---- evidence record ----
        has_video = bool(video_keys)
        timestamps_state = ("PRESENT" if scan["timestamp_seen"]
                            and scan["timestamp_monotonic"]
                            else ("ABSENT" if not scan["timestamp_seen"]
                                  else "PRESENT"))
        if scan["timestamp_seen"] and not scan["timestamp_monotonic"]:
            timestamps_state = "PRESENT"  # present but defective;
            # defect already captured as INADMISSIBLE reason

        prov = {
            "verified_pair": scan["verified_pair"],
            "n_steps": scan["n_rows"],
            "dataset_record_id": f"{ds_id}/episode/{eidx}",
            "source_package": ds_id,
        }
        act = {
            "all_finite": bool(scan["action_all_finite"])
            if scan["action_feature"] else False,
            "dim": scan["action_dim"],
            "units": "UNKNOWN",
            "reference_frame": "UNKNOWN",
        }
        obs = {}
        if scan["state_all_finite"] is not None:
            obs["all_finite"] = bool(scan["state_all_finite"])
        tmp = {
            "camera_sync": "NOT_ASSESSED" if has_video else "ABSENT",
            "images_in_bc_pipeline": ("NOT_ASSESSED" if has_video
                                      else "ABSENT"),
            "rlds_timestamps": timestamps_state,
        }
        md = {"embodiment": _embodiment(info)}
        evidence = {
            "evidence_schema": "s2s.evidence_record.v1",
            "provenance": prov,
            "action_integrity": act,
            "observation_integrity": obs,
            "temporal": tmp,
            "metadata": md,
        }
        # extension keys -> profile_warnings (documented, never evidence)
        prov["source_shards"] = prov_shards

        source_ref = (
            f"lerobot-v3://{root}/episode/{eidx} "
            f"data={scan['data_shard']}"
            f"[rows {ep['from_index']}:{ep['to_index']}]"
            + "".join(f" video[{v['camera']}]={v['path']}"
                      for v in video_entries if v["path"]))

        profile_eps.append({
            "episode_index": eidx,
            "record_id": f"lerobot-v3:{ds_id}:ep{eidx}",
            "source_ref": source_ref,
            "n_steps": ep["length"],
            "evidence": evidence,
            "eligibility": {
                "verdict": verdict,
                "reasons": reasons,
                "restrictions": [],
            },
            "selection_preference": {
                "key": [eidx, 0.0, -scan["n_rows"], 0]},
        })
        if content_rel is not None:
            profile_eps[-1]["content_path"] = content_rel
            profile_eps[-1]["content_sha256"] = content_sha

        report_eps.append({
            "episode_index": eidx,
            "verdict": verdict,
            "reasons": reasons,
            "declared_length": ep["length"],
            "actual_rows": scan["n_rows"],
            "data_shard": scan["data_shard"],
            "data_shards": scan.get("data_shards", []),
            "row_range": [ep["from_index"], ep["to_index"]],
            "verified_pair": scan["verified_pair"],
            "action_dim": scan["action_dim"],
            "state_features": scan["state_features"],
            "timestamp_state": timestamps_state,
            "camera_sync": tmp["camera_sync"],
            "videos": video_entries,
            "integrity_problems": scan["problems"],
            "content_path": content_rel,
            "content_sha256": content_sha,
            "tasks": [tasks.get(t, str(t)) for t in ep["tasks"]],
        })

    # ---- dataset-level scope-column scan (row accounting,
    # structural consistency, sidecar verification) ----
    scope = _scan_scope_columns(pq, root)
    full_selection = (episodes is None)
    structural = _structural_consistency(
        info, all_eps, scope, report_eps, full_selection)

    fingerprint = dataset_fingerprint(info, all_eps)
    if episode_identity_anchor is not None:
        anchor = _load_episode_identity_anchor(
            episode_identity_anchor, fingerprint,
            {e["episode_index"] for e in all_eps})
        identity = _episode_identity_verify(anchor, scope, all_eps,
                                            info)
    else:
        identity = _no_anchor_identity()
        anchor = None
    if identity["status"] == "MISMATCH":
        warnings.append({
            "code": "episode_identity_mismatch",
            "mismatch_count": identity.get("rows_mismatched"),
            "detail": "independent sidecar evidence conflicts with "
                      "assigned episode identity (warning only; "
                      "admission verdicts unchanged)"})

    declared_rows = sum(e["length"] for e in all_eps)
    selected_rows = sum(e["length"] for e in selected)
    row_accounting = {
        "data_files": scope["data_files"],
        "total_rows_in_data_files": scope["total_rows"],
        "declared_episode_rows": declared_rows,
        "rows_in_selected_episode_ranges": rows_scanned,
        "rows_in_unselected_episode_ranges":
            declared_rows - selected_rows,
        "rows_with_valid_episode_index": sum(
            scope["episode_index_value_counts"].values()),
        "rows_null_episode_index": scope["episode_index_null"],
        "rows_invalid_episode_index": scope["episode_index_invalid"],
        "rows_unassigned_episode_index":
            scope["episode_index_null"] + scope["episode_index_invalid"],
        "unique_index_values_observed": len(scope["index_map"]),
        "rows_null_index": scope["index_null"],
        "rows_invalid_index": scope["index_invalid"],
        "rows_duplicate_index_extras": scope["index_duplicate_extras"],
        "episode_index_column_files":
            scope["columns_present_files"]["episode_index"],
        "index_column_files":
            scope["columns_present_files"]["index"],
        "selection": "full" if full_selection else "partial",
        "coverage": ("complete" if full_selection else "partial"),
        "note": "every row in data files is accounted for by column "
                "value; rows outside declared episode ranges are "
                "estimated as total_rows_in_data_files - "
                "declared_episode_rows and reported via structural "
                "consistency range-gap analysis",
    }

    robot_type = info.get("robot_type")
    profile = {
        "profile_version": "s2s.profile.v1",
        "dataset_id": ds_id,
        "adapter_version": ADAPTER_VERSION,
        "identity": {
            "source": f"lerobot-v3://{root}",
            "description": "LeRobot Dataset v3.0 local directory "
                           "converted by s2s.lerobot_v3_adapter.v1",
        },
        "action_contract": {
            "dim": (profile_eps[0]["evidence"]["action_integrity"]["dim"]
                    if profile_eps else None),
            "units": "UNKNOWN",
            "reference_frame": "UNKNOWN",
            "semantics": "LeRobot 'action' feature "
                         "(units/frame not declared by format)",
        },
        "observation_contract": {
            "primary": ",".join(
                report_eps[0]["state_features"]
                if report_eps and report_eps[0].get("state_features")
                else []) or "lerobot_state",
        },
        "modalities": {
            "camera": ("DECLARED_UNSYNCED" if video_keys else "ABSENT"),
            "state_action": "PRESENT",
        },
        "temporal": {
            "camera_sync": "NOT_ASSESSED" if video_keys else "ABSENT",
            "timestamps": ("PRESENT" if any(
                t["rlds_timestamps"] == "PRESENT"
                for t in (x["evidence"]["temporal"]
                          for x in profile_eps)) else "ABSENT"),
        },
        "metadata": {
            "embodiment": _embodiment(info),
            "lerobot": {
                "codebase_version": info.get("codebase_version"),
                "fps": info.get("fps"),
                "total_episodes": info.get("total_episodes"),
                "total_frames": info.get("total_frames"),
                "total_tasks": info.get("total_tasks"),
                "robot_type": robot_type,
                "chunks_size": info.get("chunks_size"),
                "data_path_template": info.get("data_path"),
                "video_path_template": info.get("video_path"),
                "root": str(root),
            },
        },
        "known_limitations": [
            "Camera synchronisation NOT_ASSESSED: LeRobot v3 metadata "
            "does not establish frame-level sync; equal FPS/frame "
            "counts are not treated as proof.",
            "Action units and reference frame UNKNOWN: the format "
            "does not declare physical units or coordinate frames.",
            "Video shards are existence-checked only; they are not "
            "decoded, scanned or hashed in this adapter version.",
            "Per-episode content_path covers an adapter-generated "
            "JSONL extract of the episode's actual Parquet rows; "
            "source shard SHA-256s are recorded as provenance "
            "metadata, not per-episode content hashes.",
            "LeRobot data-format validation only — says nothing about "
            "training outcome or physical robot success.",
        ],
        "episodes": profile_eps,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "profile.json").write_text(
            json.dumps(profile, indent=1) + "\n")

    report = {
        "adapter_version": ADAPTER_VERSION,
        "dataset_root": str(root),
        "dataset_id": ds_id,
        "codebase_version": info.get("codebase_version"),
        "fps": info.get("fps"),
        "robot_type": robot_type,
        "total_episodes_declared": info.get("total_episodes"),
        "episodes_selected": [e["episode_index"] for e in selected],
        "episodes": report_eps,
        "warnings": warnings,
        "structural_consistency": structural,
        "row_accounting": row_accounting,
        "episode_identity": identity,
        "dataset_fingerprint": fingerprint,
        "stats": {
            "rows_scanned": rows_scanned,
            "elapsed_seconds": round(time.time() - t0, 3),
        },
    }
    return profile, report


def _embodiment(info):
    rt = info.get("robot_type")
    if isinstance(rt, str) and rt.strip() \
            and rt.strip().lower() not in ("unknown", "none", "n/a"):
        return f"lerobot:{rt.strip()}"
    return "UNKNOWN"
