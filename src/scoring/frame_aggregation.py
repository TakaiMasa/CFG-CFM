"""Aggregate per-person scores into per-frame scores."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import numpy as np


def aggregate_frame_scores(
    records: Iterable[Tuple[str, int, int, float, bool]],
    default_score: float = 0.0,
) -> Dict[str, Dict[int, float]]:
    """Aggregate ``(video_id, track_id, frame_idx, score, valid)`` rows.

    For each ``(video_id, frame_idx)`` we take the max valid score, falling back
    to ``default_score`` when no valid person is present in the frame.
    """
    per_frame: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    for video_id, _track_id, frame_idx, score, valid in records:
        if not valid:
            continue
        per_frame[video_id][frame_idx].append(float(score))
    out: Dict[str, Dict[int, float]] = {}
    for video_id, frames in per_frame.items():
        out[video_id] = {f: float(np.max(vs)) for f, vs in frames.items()}
    return out


def fill_frame_scores(
    per_frame: Dict[int, float],
    num_frames: int,
    default_score: float = 0.0,
) -> np.ndarray:
    arr = np.full(num_frames, default_score, dtype=np.float64)
    for f, s in per_frame.items():
        if 0 <= f < num_frames:
            arr[f] = s
    return arr


__all__ = ["aggregate_frame_scores", "fill_frame_scores"]
