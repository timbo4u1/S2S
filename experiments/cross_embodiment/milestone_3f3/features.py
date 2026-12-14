"""Window construction and per-modality feature extraction for 3F.3A.1.

Leakage contract (plan section 4.2): ``Frame``, timestamps, video frame index,
sample ordinal, within-set position, and set boundary values are used ONLY for
window membership, split construction, and scoring — never as feature values.
Feature vectors contain sensor-derived statistics (IMU/mag/HR) and
RGB-derived statistics (video) exclusively.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from experiments.cross_embodiment.milestone_3f2b import mmfit_adapter
from experiments.cross_embodiment.milestone_3f3 import spec
from experiments.cross_embodiment.milestone_3f3.folds import LabelSet
from experiments.cross_embodiment.milestone_3f3.video_features import (
    descriptor_dim,
    decode_video_descriptors,
)

# Per-stream feature layout (fixed, pre-registered):
#   3 signal axes x [mean, std, rms, min, max, mean|diff|] = 18
#   + vector-magnitude [mean, std] = 2            -> 20 dims (acc/gyr/mag)
# HR (1 signal): [mean, std, min, max]            ->  4 dims (derived BPM)
AXES = ("mean", "std", "rms", "min", "max", "mean_abs_diff")
STREAM_DIM = 20
HR_DIM = 4


def _stream_features(signals: np.ndarray) -> np.ndarray:
    """signals: (N,3) -> 20-dim feature vector."""
    feats = []
    for ax in range(signals.shape[1]):
        x = signals[:, ax]
        d = np.abs(np.diff(x)) if x.size > 1 else np.zeros(1)
        feats.extend([x.mean(), x.std(), float(np.sqrt((x ** 2).mean())),
                      x.min(), x.max(), float(d.mean())])
    mag = np.linalg.norm(signals, axis=1) if signals.shape[1] == 3 \
        else np.abs(signals[:, 0])
    feats.extend([mag.mean(), mag.std()])
    return np.asarray(feats, dtype=np.float64)


def _hr_features(bpm: np.ndarray) -> np.ndarray:
    return np.array([bpm.mean(), bpm.std(), bpm.min(), bpm.max()],
                    dtype=np.float64)


def _select_range(frames: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Row indices with lo <= Frame <= hi (frames are monotonic)."""
    a = int(np.searchsorted(frames, lo, side="left"))
    b = int(np.searchsorted(frames, hi, side="right"))
    return np.arange(a, b)


@dataclass
class WindowRecord:
    window_id: str
    set_idx: int
    activity: str
    fold: int
    w_start: int
    w_end: int
    blocks: Dict[str, Optional[np.ndarray]] = field(default_factory=dict)
    missing_reasons: List[str] = field(default_factory=list)


def iter_window_ranges(s: LabelSet) -> List[Tuple[int, int]]:
    """Frame-index windows fully inside the set, fixed stride."""
    out = []
    a = s.start_frame
    while a + spec.WINDOW_FRAMES - 1 <= s.end_frame:
        out.append((a, a + spec.WINDOW_FRAMES - 1))
        a += spec.WINDOW_STRIDE
    return out


def _video_window_features(desc: np.ndarray, w_start: int,
                           w_end: int) -> np.ndarray:
    block = desc[w_start:w_end + 1]
    if block.shape[0] != spec.WINDOW_FRAMES:
        raise ValueError("video window incomplete")
    return np.concatenate([block.mean(axis=0), block.std(axis=0)])


def build_windows(
    sets: List[LabelSet],
    data_root: Optional[object] = None,
    video_desc: Optional[np.ndarray] = None,
    need_video: bool = True,
) -> Tuple[List[WindowRecord], dict]:
    """Build all windows and per-modality feature blocks.

    Returns (windows, audit) where audit counts exclusions by reason.
    """
    streams = mmfit_adapter.load_wearable_streams(data_root=data_root,
                                                 session=spec.SESSION_ID)
    if need_video and video_desc is None:
        video_desc, _ = decode_video_descriptors(data_root=data_root)

    # Pre-extract per-stream (frames, signals) once.
    prepared: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for fname, rec in streams.items():
        arr = rec["array"]
        frames = arr[:, 0].astype(np.int64)
        sig = arr[:, 2:] if rec["sensor_kind"] == "hr" else arr[:, 2:5]
        prepared[fname] = (frames, sig.astype(np.float64))

    # Map (device, kind) -> filename.
    def fname_for(dev: str, kind: str) -> str:
        for fn, rec in streams.items():
            if rec["device_key"] == dev and rec["sensor_kind"] == kind:
                return fn
        raise KeyError(f"no stream for {dev}/{kind}")

    audit = {"windows_total": 0, "excluded_sets": 0,
             "missing_stream_samples": 0, "missing_video_frames": 0,
             "missing_hr_samples": 0}
    windows: List[WindowRecord] = []

    eligible = [s for s in sets if s.fold is not None]
    audit["excluded_sets"] = sum(1 for s in sets if s.fold is None)

    for s in eligible:
        for (w0, w1) in iter_window_ranges(s):
            wid = f"set{s.idx}_w{w0}-{w1}"
            rec = WindowRecord(wid, s.idx, s.activity, s.fold, w0, w1)
            audit["windows_total"] += 1

            # --- IMU blocks: per device acc+gyr (never merged) ---
            imu_parts = []
            stream_ok = True
            for dev in spec.DEVICES:
                for kind in spec.IMU_KINDS:
                    frames, sig = prepared[fname_for(dev, kind)]
                    rows = _select_range(frames, w0, w1)
                    if rows.size < spec.MIN_STREAM_SAMPLES:
                        stream_ok = False
                        audit["missing_stream_samples"] += 1
                        rec.missing_reasons.append(
                            f"insufficient_samples:{dev}/{kind}")
                        break
                    imu_parts.append(_stream_features(sig[rows]))
                if not stream_ok:
                    break
            if stream_ok:
                rec.blocks["imu"] = np.concatenate(imu_parts)
            else:
                rec.blocks["imu"] = None

            # --- Sparse mag block (sp_r only; config D) ---
            mag_ok = True
            mag_parts = []
            for dev in spec.MAG_DEVICES:
                frames, sig = prepared[fname_for(dev, "mag")]
                rows = _select_range(frames, w0, w1)
                if rows.size < spec.MIN_STREAM_SAMPLES:
                    mag_ok = False
                    audit["missing_stream_samples"] += 1
                    rec.missing_reasons.append(
                        f"insufficient_samples:{dev}/mag")
                    break
                mag_parts.append(_stream_features(sig[rows]))
            rec.blocks["mag"] = (np.concatenate(mag_parts)
                                 if mag_ok else None)

            # --- Video block ---
            if need_video:
                try:
                    rec.blocks["video"] = _video_window_features(
                        video_desc, w0, w1)
                except Exception:
                    rec.blocks["video"] = None
                    audit["missing_video_frames"] += 1
                    rec.missing_reasons.append("missing_video_frames")

            # --- HR block (sw_l derived BPM; >=1 sample required) ---
            frames, sig = prepared[fname_for("sw_l", "hr")]
            rows = _select_range(frames, w0, w1)
            if rows.size >= 1:
                rec.blocks["hr"] = _hr_features(sig[rows, 0])
            else:
                rec.blocks["hr"] = None
                audit["missing_hr_samples"] += 1
                rec.missing_reasons.append("missing_hr_samples")

            windows.append(rec)

    return windows, audit


def config_block_names(cfg: str) -> List[str]:
    """Ordered feature-block names for a config."""
    c = spec.CONFIGS[cfg]
    names = []
    if c["imu"]:
        names.append("imu")
    if c["video"]:
        names.append("video")
    if c.get("mag"):
        names.append("mag")
    if c["hr"]:
        names.append("hr")
    return names


def assemble_matrix(windows: List[WindowRecord], cfg: str
                    ) -> Tuple[np.ndarray, List[str], dict]:
    """Assemble (n_windows, n_features) for config cfg.

    Returns (X, window_ids, accounting) where accounting records how many
    windows were usable vs excluded per missing block.
    """
    names = config_block_names(cfg)
    usable, ids, reasons = [], [], {}
    for w in windows:
        missing = [b for b in names if w.blocks.get(b) is None]
        if missing:
            for m in missing:
                reasons[m] = reasons.get(m, 0) + 1
            continue
        usable.append(w)
        ids.append(w.window_id)
    if not usable:
        raise ValueError(f"config {cfg}: no usable windows")
    X = np.stack([np.concatenate([w.blocks[b] for b in names])
                  for w in usable])
    accounting = {
        "config": cfg,
        "blocks": names,
        "n_windows_total": len(windows),
        "n_windows_usable": len(usable),
        "excluded_by_block": reasons,
        "window_ids": ids,
    }
    return X, ids, accounting


def comparable_window_ids(windows: List[WindowRecord], cfgs: List[str]
                          ) -> List[str]:
    """Window IDs usable by ALL listed configs (comparable subset)."""
    sets = []
    for cfg in cfgs:
        _, ids, _ = assemble_matrix(windows, cfg)
        sets.append(set(ids))
    common = set.intersection(*sets)
    order = [w.window_id for w in windows if w.window_id in common]
    return order
