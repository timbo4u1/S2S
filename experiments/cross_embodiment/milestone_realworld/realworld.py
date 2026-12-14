"""RealWorld HAR 2016 source access for the 7A.3 pipeline.

Each CSV stream is (subject, activity-session, body-position).
Parsing is strict like milestone_3g.pamap2: every physical line
gets a source_row_index; malformed lines are dropped and counted,
never repaired. The header line occupies source_row_index 0.

Artifacts: the downloaded per-(subject,activity) zips are the
distribution container; the canonical hashed source artifact for
each stream is the extracted CSV (deterministic name
``s{NN}_{acc|gyr}_{activity}_{position}.csv``). Zip sha256 and
member name are recorded in the dataset manifest for full
provenance.
"""

from __future__ import annotations

import csv
import hashlib
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from experiments.cross_embodiment.milestone_realworld import spec_rw as spec


def resolve_dir() -> Path:
    return Path(spec.DATA_DIR).expanduser()


def extracted_dir() -> Path:
    return Path(spec.EXTRACTED_DIR).expanduser()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def zip_path(subject: int, activity: str, modality: str) -> Path:
    return (resolve_dir() /
            f"s{subject}_{modality}_{activity}.zip")


def csv_member_name(modality: str, activity: str, pos_csv: str) -> str:
    return pos_csv  # e.g. acc_walking_chest.csv /
    # Gyroscope_walking_chest.csv


def extracted_csv_name(subject: int, modality: str, activity: str,
                       position: str) -> str:
    return f"s{subject:02d}_{modality}_{activity}_{position}.csv"


def ensure_extracted(subject: int, activity: str,
                     modality: str, position: str) -> Path:
    """Extract the position CSV from its zip if not already done.
    Returns the canonical extracted CSV path."""
    out_dir = extracted_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / extracted_csv_name(subject, modality, activity,
                                       position)
    if dst.exists():
        return dst, _MEMBERS.get(str(dst), "")
    zp = zip_path(subject, activity, modality)
    if not zp.exists():
        raise FileNotFoundError(zp)
    prefix = "Gyroscope" if modality == "gyr" else "acc"
    member = None
    data = None
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():
            if n.lower().startswith(
                    f"{prefix}_{activity}_{position}.csv".lower()):
                member = n
                data = z.read(n)
                break
    if member is None:
        raise KeyError(f"{zp}: no member for {activity}/{position}")
    dst.write_bytes(data)
    _MEMBERS[str(dst)] = member
    return dst, member


_MEMBERS: Dict[str, str] = {}


@dataclass
class DroppedRow:
    source_row_index: int
    reason: str
    n_fields: int = 0


@dataclass
class StreamData:
    """One (subject, activity, position) CSV stream — the rw
    analogue of pamap2.SubjectData, but per-stream."""
    subject_id: str            # "s1"
    session: str               # activity slug, e.g. "walking"
    device: str                # position, e.g. "chest"
    modality: str              # "acc" | "gyr" — internal only
    path: str
    artifact: str
    sha256: str
    timestamps_s: np.ndarray
    values: np.ndarray         # (N,3) attr_x/y/z
    n_rows_valid: int = 0
    n_rows_dropped_malformed: int = 0
    n_source_rows: int = 0
    source_row_indices: Optional[np.ndarray] = None
    dropped_rows: List[DroppedRow] = field(default_factory=list)
    source_id: str = ""
    zip_artifact: str = ""
    zip_member: str = ""
    timestamp_audit: dict = field(default_factory=dict)
    accel: Optional[np.ndarray] = None   # merged streams only (N,3)
    gyro: Optional[np.ndarray] = None    # merged streams only (N,3)


def load_stream(subject: int, activity: str, modality: str,
                position: str) -> StreamData:
    """Parse one position CSV for one modality. Returns StreamData
    with accel-or-gyro values depending on modality."""
    subj = f"s{subject}"
    csv_path, member = ensure_extracted(subject, activity, modality,
                                        position)
    rows, source_idx, dropped = [], [], []
    n_source = 0
    header_seen = False
    with open(csv_path, "r", newline="") as f:
        for line in f:
            sri = n_source
            n_source += 1
            parts = line.strip().split(",")
            if not header_seen:
                header_seen = True
                continue  # header occupies source_row_index 0
            if not parts or parts == [""]:
                dropped.append(DroppedRow(sri, "blank_line", 0))
                continue
            if len(parts) != 5:
                dropped.append(DroppedRow(sri, "wrong_field_count",
                                           len(parts)))
                continue
            try:
                rid = int(parts[0])
                t_ms = float(parts[1])
                xyz = [float(parts[2]), float(parts[3]),
                       float(parts[4])]
            except ValueError:
                dropped.append(DroppedRow(sri, "non_numeric",
                                           len(parts)))
                continue
            rows.append((rid, t_ms, xyz))
            source_idx.append(sri)
    if not rows:
        raise ValueError(f"{csv_path}: no valid rows")
    # timestamps must be strictly increasing within the stream
    ts_ms = np.asarray([r[1] for r in rows], dtype=np.float64)
    vals = np.asarray([r[2] for r in rows], dtype=np.float64)
    ids = [r[0] for r in rows]
    if not np.all(np.diff(ts_ms) > 0):
        raise ValueError(f"{csv_path}: non-monotonic attr_time")

    sd = StreamData(
        subject_id=subj, session=activity, device=position,
        modality=modality, path=str(csv_path),
        artifact=csv_path.name, sha256=file_sha256(csv_path),
        timestamps_s=ts_ms / 1000.0, values=vals,
        n_rows_valid=len(rows),
        n_rows_dropped_malformed=len(dropped),
        n_source_rows=n_source,
        source_row_indices=np.asarray(source_idx, dtype=np.int64),
        dropped_rows=dropped,
        source_id=f"{spec.DATASET_ID}:{subj}",
        zip_artifact=zip_path(subject, activity, modality).name,
        # canonical member name (verified against zip at extract)
        zip_member=(("Gyroscope" if modality == "gyr" else "acc")
                    + f"_{activity}_{position}.csv"),
    )
    ts = sd.timestamps_s
    dts = np.diff(ts)
    med = float(np.median(dts)) if len(dts) else None
    sd.timestamp_audit = {
        "n": int(len(ts)),
        "monotonic_strictly_increasing": bool(np.all(dts > 0)),
        "n_duplicate_or_reversal": int(np.sum(dts <= 0)),
        "median_dt_s": med,
        "min_dt_s": float(dts.min()) if len(dts) else None,
        "max_dt_s": float(dts.max()) if len(dts) else None,
        "p01_dt_s": float(np.percentile(dts, 1)) if len(dts) else None,
        "p99_dt_s": float(np.percentile(dts, 99)) if len(dts) else None,
        "n_dt_gt_2x_median": int(np.sum(dts > 2 * med))
        if len(dts) and med else 0,
        "n_dt_gt_5x_median": int(np.sum(dts > 5 * med))
        if len(dts) and med else 0,
        "id_sequence_first_last": [ids[0], ids[-1]],
        "source_row_provenance": {
            "n_source_rows": n_source,
            "n_parsed_rows": len(rows),
            "n_dropped": len(dropped),
            "header_source_row_index": 0,
            "drop_reasons": {
                r: sum(1 for d in dropped if d.reason == r)
                for r in ("blank_line", "wrong_field_count",
                          "non_numeric")}},
    }
    return sd


MERGE_TOL_MS = 30.0   # max |acc_time - gyro_time| for a paired row


def merged_csv_name(subject: int, activity: str,
                    position: str) -> str:
    return f"s{subject:02d}_merged_{activity}_{position}.csv"


def build_merged_csv(subject: int, activity: str,
                     position: str) -> Path:
    """Deterministic acc+gyro merge -> canonical stream artifact.

    For each accelerometer row (canonical timeline) the nearest
    gyroscope row by attr_time is paired when |dt| <= MERGE_TOL_MS.
    Unpaired acc rows are dropped (recorded). Output CSV columns:
    id,t_ms,acc_x,acc_y,acc_z,gyr_x,gyr_y,gyr_z. This is the
    dataset's documented deterministic transformation (Modifiable
    capability); inputs are the two modality CSVs extracted from
    the distribution zips.
    """
    out_dir = extracted_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / merged_csv_name(subject, activity, position)
    if dst.exists():
        return dst
    acc = load_stream(subject, activity, "acc", position)
    gyr = load_stream(subject, activity, "gyr", position)
    g_ts = gyr.timestamps_s * 1000.0
    n_unpaired = 0
    lines = ["id,t_ms,acc_x,acc_y,acc_z,gyr_x,gyr_y,gyr_z"]
    out_id = 0
    import bisect
    for i in range(acc.n_rows_valid):
        t = float(acc.timestamps_s[i]) * 1000.0
        j = bisect.bisect_left(g_ts, t)
        best, best_dt = None, MERGE_TOL_MS + 1e-9
        for k in (j - 1, j):
            if 0 <= k < len(g_ts):
                dt = abs(g_ts[k] - t)
                if dt < best_dt:
                    best, best_dt = k, dt
        if best is None:
            n_unpaired += 1
            continue
        a = acc.values[i]
        g = gyr.values[best]
        lines.append(
            f"{out_id},{t:.3f},{a[0]},{a[1]},{a[2]},"
            f"{g[0]},{g[1]},{g[2]}")
        out_id += 1
    dst.write_text("\n".join(lines) + "\n")
    (out_dir / (dst.stem + ".merge_report.json")).write_text(
        __import__("json").dumps({
            "subject": subject, "activity": activity,
            "position": position,
            "merge_tol_ms": MERGE_TOL_MS,
            "acc_rows": int(acc.n_rows_valid),
            "gyr_rows": int(gyr.n_rows_valid),
            "merged_rows": out_id,
            "unpaired_acc_rows_dropped": n_unpaired,
            "acc_artifact": acc.artifact, "acc_sha256": acc.sha256,
            "gyr_artifact": gyr.artifact, "gyr_sha256": gyr.sha256,
            "acc_zip": acc.zip_artifact, "gyr_zip": gyr.zip_artifact,
        }, indent=1))
    return dst


def load_merged_stream(subject: int, activity: str,
                       position: str) -> StreamData:
    """Load the canonical merged acc+gyro CSV as a StreamData whose
    ``values`` are accel (first call) — full 6-channel data is kept
    in ``accel``/``gyro`` attributes set below."""
    subj = f"s{subject}"
    csv_path = build_merged_csv(subject, activity, position)
    rows, source_idx, dropped = [], [], []
    n_source = 0
    header_seen = False
    with open(csv_path, "r", newline="") as f:
        for line in f:
            sri = n_source
            n_source += 1
            parts = line.strip().split(",")
            if not header_seen:
                header_seen = True
                continue
            if not parts or parts == [""]:
                dropped.append(DroppedRow(sri, "blank_line", 0))
                continue
            if len(parts) != 8:
                dropped.append(DroppedRow(sri, "wrong_field_count",
                                           len(parts)))
                continue
            try:
                rid = int(parts[0])
                t_ms = float(parts[1])
                acc_xyz = [float(parts[2]), float(parts[3]),
                           float(parts[4])]
                gyr_xyz = [float(parts[5]), float(parts[6]),
                           float(parts[7])]
            except ValueError:
                dropped.append(DroppedRow(sri, "non_numeric",
                                           len(parts)))
                continue
            rows.append((rid, t_ms, acc_xyz, gyr_xyz))
            source_idx.append(sri)
    if not rows:
        raise ValueError(f"{csv_path}: no valid rows")
    ts_ms = np.asarray([r[1] for r in rows], dtype=np.float64)
    accv = np.asarray([r[2] for r in rows], dtype=np.float64)
    gyrv = np.asarray([r[3] for r in rows], dtype=np.float64)
    if not np.all(np.diff(ts_ms) > 0):
        raise ValueError(f"{csv_path}: non-monotonic t_ms")
    sd = StreamData(
        subject_id=subj, session=activity, device=position,
        modality="merged", path=str(csv_path),
        artifact=csv_path.name, sha256=file_sha256(csv_path),
        timestamps_s=ts_ms / 1000.0, values=accv,
        n_rows_valid=len(rows),
        n_rows_dropped_malformed=len(dropped),
        n_source_rows=n_source,
        source_row_indices=np.asarray(source_idx, dtype=np.int64),
        dropped_rows=dropped,
        source_id=f"{spec.DATASET_ID}:{subj}",
        zip_artifact=(f"s{subject}_acc_{activity}.zip+"
                      f"s{subject}_gyr_{activity}.zip"),
        zip_member=merged_csv_name(subject, activity, position),
    )
    sd.accel = accv
    sd.gyro = gyrv
    ts = sd.timestamps_s
    dts = np.diff(ts)
    med = float(np.median(dts)) if len(dts) else None
    sd.timestamp_audit = {
        "n": int(len(ts)),
        "monotonic_strictly_increasing": bool(np.all(dts > 0)),
        "n_duplicate_or_reversal": int(np.sum(dts <= 0)),
        "median_dt_s": med,
        "min_dt_s": float(dts.min()) if len(dts) else None,
        "max_dt_s": float(dts.max()) if len(dts) else None,
        "p01_dt_s": float(np.percentile(dts, 1)) if len(dts) else None,
        "p99_dt_s": float(np.percentile(dts, 99)) if len(dts) else None,
        "n_dt_gt_2x_median": int(np.sum(dts > 2 * med))
        if len(dts) and med else 0,
        "n_dt_gt_5x_median": int(np.sum(dts > 5 * med))
        if len(dts) and med else 0,
        "source_row_provenance": {
            "n_source_rows": n_source,
            "n_parsed_rows": len(rows),
            "n_dropped": len(dropped),
            "header_source_row_index": 0,
            "artifact_kind": "deterministic_merged_acc_gyr_csv",
            "merge_tol_ms": MERGE_TOL_MS,
            "drop_reasons": {
                r: sum(1 for d in dropped if d.reason == r)
                for r in ("blank_line", "wrong_field_count",
                          "non_numeric")}},
    }
    return sd


def iter_windows(n_rows: int, win: int = spec.WINDOW_SAMPLES):
    for s in range(0, n_rows - win + 1, win):
        yield s, s + win


def window_source_rows(sd: StreamData, s: int, e: int) -> dict:
    sri = sd.source_row_indices
    if sri is None:
        return {"basis": "unavailable"}
    first = int(sri[s])
    last = int(sri[e - 1])
    expected = last - first + 1
    actual = e - s
    dropped_inside = expected - actual
    return {
        "basis": "source_row_index",
        "source_row_start": first,
        "source_row_end_inclusive": last,
        "source_row_span": expected,
        "parsed_rows_in_window": actual,
        "dropped_rows_inside_span": int(dropped_inside),
        "consecutive_source_rows": bool(dropped_inside == 0),
    }


def subjects() -> List[int]:
    out = []
    for p in resolve_dir().glob("s*_acc_walking.zip"):
        try:
            out.append(int(p.name.split("_")[0][1:]))
        except ValueError:
            pass
    return sorted(out)


def session_activity_id(activity: str) -> int:
    return spec.ACTIVITIES.index(activity) + 1
