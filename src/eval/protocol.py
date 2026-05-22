"""Evaluation protocol: per-frame score arrays + frame-level GT loading."""
from __future__ import annotations

import os
import re
from typing import Dict

import numpy as np


SHANGHAI_FRAME_MASK_RE = re.compile(r"(\d{2})_(\d{3,4})\.npy$")


def load_shanghaitech_frame_masks(gt_dir: str) -> Dict[str, np.ndarray]:
    """Load all frame-level masks under ``gt_dir`` keyed by video id (``01_0014``).
    """
    out: Dict[str, np.ndarray] = {}
    if not os.path.isdir(gt_dir):
        return out
    for fn in os.listdir(gt_dir):
        if not fn.endswith(".npy"):
            continue
        video_id = fn[:-4]
        out[video_id] = np.load(os.path.join(gt_dir, fn)).astype(np.int32)
    return out


def load_ubnormal_tracks(gt_dir: str) -> Dict[str, np.ndarray]:
    """Read UBnormal `<scene>_tracks.txt` files into per-video frame masks.

    The track files store per-track temporal intervals (and bounding boxes).
    We reduce them to a per-frame binary anomaly mask keyed by ``<scene>``
    derived from the filename.
    """
    out: Dict[str, np.ndarray] = {}
    if not os.path.isdir(gt_dir):
        return out
    for fn in os.listdir(gt_dir):
        if not fn.endswith("_tracks.txt"):
            continue
        scene = fn[: -len("_tracks.txt")]
        path = os.path.join(gt_dir, fn)
        max_frame = -1
        intervals: list = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",") if "," in line else line.split()
                # Typical format: track_id, start_frame, end_frame, [bbox ...]
                try:
                    start = int(float(parts[1]))
                    end = int(float(parts[2]))
                except (IndexError, ValueError):
                    continue
                max_frame = max(max_frame, end)
                intervals.append((start, end))
        if max_frame < 0:
            continue
        mask = np.zeros(max_frame + 1, dtype=np.int32)
        for s, e in intervals:
            mask[max(0, s) : min(mask.size, e + 1)] = 1
        out[scene] = mask
    return out


__all__ = [
    "load_shanghaitech_frame_masks",
    "load_ubnormal_tracks",
]
