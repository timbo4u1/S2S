"""Per-frame RGB video descriptors for MM-Fit w19, computed via ffmpeg.

Decodes ``video/w19_rgb.mp4`` once at reduced resolution and computes a fixed
descriptor per frame. Output is cached OUTSIDE the git repository (raw video
is never committed). Descriptors are RGB-derived features only — no frame
index, timestamp, or label metadata enters the descriptor.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from experiments.cross_embodiment.milestone_3f2b.mmfit_adapter import (
    resolve_data_root,
)

# Fixed descriptor geometry (pre-registered; do not tune).
DESC_WIDTH = 160
DESC_HEIGHT = 90
N_HIST_BINS = 4  # per RGB channel -> 64-dim histogram
FEATURE_DIM = N_HIST_BINS ** 3 + 6 + 3  # hist + channel mean/std + luma stats

CACHE_DIR = Path.home() / "S2S_data" / "mmfit_3f2" / "features"
CACHE_NAME = "w19_rgb_frame_desc.npy"
CACHE_META = "w19_rgb_frame_desc_meta.json"
EXPECTED_FRAMES = 52561
VIDEO_REL = "video/w19_rgb.mp4"


def descriptor_dim() -> int:
    return FEATURE_DIM


def _frame_descriptor(rgb: np.ndarray) -> np.ndarray:
    """rgb: (H,W,3) uint8 -> fixed-length float32 descriptor."""
    small = rgb.astype(np.float32) / 255.0
    # 4x4x4 RGB histogram (64 dims), normalized.
    q = (small * N_HIST_BINS).astype(np.int32)
    q = np.clip(q, 0, N_HIST_BINS - 1)
    idx = (q[:, :, 0] * N_HIST_BINS + q[:, :, 1]) * N_HIST_BINS + q[:, :, 2]
    hist = np.bincount(idx.ravel(), minlength=N_HIST_BINS ** 3).astype(np.float32)
    hist /= max(hist.sum(), 1.0)
    # Per-channel mean/std (6 dims).
    ch_stats = np.concatenate([small.reshape(-1, 3).mean(0),
                               small.reshape(-1, 3).std(0)])
    # Luma mean/std + mean gradient magnitude (3 dims).
    luma = small.mean(axis=2)
    gx = np.abs(np.diff(luma, axis=1)).mean()
    gy = np.abs(np.diff(luma, axis=0)).mean()
    luma_stats = np.array([luma.mean(), luma.std(), float(gx + gy)],
                          dtype=np.float32)
    return np.concatenate([hist, ch_stats, luma_stats]).astype(np.float32)


def decode_video_descriptors(
    data_root: Optional[object] = None,
    cache_dir: Optional[Path] = None,
    force: bool = False,
) -> Tuple[np.ndarray, dict]:
    """Return (n_frames, FEATURE_DIM) float32 descriptor matrix.

    Uses the cached array when present and consistent; otherwise decodes via
    ffmpeg rawvideo pipe at DESC_WIDTH x DESC_HEIGHT rgb24.
    """
    root = resolve_data_root(data_root)
    video = root / VIDEO_REL
    if not video.is_file():
        raise FileNotFoundError(f"w19 RGB video not found: {video}")
    cdir = Path(cache_dir) if cache_dir else CACHE_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    out_path = cdir / CACHE_NAME
    meta_path = cdir / CACHE_META

    if out_path.is_file() and meta_path.is_file() and not force:
        meta = json.loads(meta_path.read_text())
        arr = np.load(out_path)
        if arr.shape == (EXPECTED_FRAMES, FEATURE_DIM) and \
                meta.get("video_sha256") == _sha256_file(video):
            return arr, meta

    frame_bytes = DESC_WIDTH * DESC_HEIGHT * 3
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video),
        "-vf", f"scale={DESC_WIDTH}:{DESC_HEIGHT}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    frames: list[np.ndarray] = []
    assert proc.stdout is not None
    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(
            DESC_HEIGHT, DESC_WIDTH, 3)
        frames.append(_frame_descriptor(arr))
    proc.wait()
    if proc.returncode != 0:
        err = proc.stderr.read().decode() if proc.stderr else ""
        raise RuntimeError(f"ffmpeg decode failed: {err[:500]}")
    if len(frames) != EXPECTED_FRAMES:
        raise RuntimeError(
            f"expected {EXPECTED_FRAMES} frames, decoded {len(frames)}")

    desc = np.stack(frames).astype(np.float32)
    meta = {
        "video_path": str(video),
        "video_sha256": _sha256_file(video),
        "n_frames": int(desc.shape[0]),
        "desc_width": DESC_WIDTH,
        "desc_height": DESC_HEIGHT,
        "hist_bins_per_channel": N_HIST_BINS,
        "feature_dim": FEATURE_DIM,
        "feature_definition": (
            "64-dim normalized 4x4x4 RGB histogram + 3 channel means + "
            "3 channel stds + luma mean + luma std + mean |dx|+|dy| "
            "gradient magnitude, computed on 160x90 rgb24 decode"),
        "leakage_note": (
            "RGB-derived features only; no frame index, PTS, label, or "
            "temporal metadata enters the descriptor"),
    }
    np.save(out_path, desc)
    meta_path.write_text(json.dumps(meta, indent=2))
    return desc, meta


def _sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
