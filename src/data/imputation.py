"""Causal imputation of missing skeleton joints.

Defaults follow section 5.3 of the design document:
- forward-fill from the most recent valid value
- optional constant-velocity extrapolation from the last two valid values
- never use future frames
"""
from __future__ import annotations

import numpy as np

from .coco17 import NUM_JOINTS


def causal_forward_fill(
    xy: np.ndarray,
    conf: np.ndarray,
    q_min: float = 0.2,
    use_velocity: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward-fill invalid joints using only past frames.

    Args:
        xy: [T, J, 2] joint coordinates.
        conf: [T, J] keypoint confidences.
        q_min: confidence threshold below which joints are considered invalid.
        use_velocity: if True and at least two past valid samples are available,
            extrapolate using constant velocity instead of plain forward fill.

    Returns:
        xy_filled: [T, J, 2] with invalid entries replaced.
        mask: [T, J] bool array of *original* validity (1 == originally valid).
    """
    T, J = conf.shape
    assert xy.shape == (T, J, 2), f"xy shape mismatch: {xy.shape}"
    mask = conf >= q_min
    xy_filled = xy.copy()
    for j in range(J):
        last_idx = -1
        prev_idx = -1
        for t in range(T):
            if mask[t, j]:
                prev_idx = last_idx
                last_idx = t
                continue
            if last_idx < 0:
                # no past valid value yet - leave as raw value (will be filtered
                # downstream by sample-validity checks).
                continue
            if use_velocity and prev_idx >= 0:
                dt_total = (t - last_idx) + (last_idx - prev_idx)
                # constant velocity assumes uniform spacing; multiply by total
                # offset from prev_idx.
                if (last_idx - prev_idx) > 0:
                    velocity = (
                        xy_filled[last_idx, j] - xy_filled[prev_idx, j]
                    ) / float(last_idx - prev_idx)
                    xy_filled[t, j] = xy_filled[last_idx, j] + velocity * (t - last_idx)
                    continue
                # fall through to plain fill if spacing degenerate
                del dt_total
            xy_filled[t, j] = xy_filled[last_idx, j]
    return xy_filled, mask


def fill_full_track(
    xy: np.ndarray,
    conf: np.ndarray,
    frame_idx: np.ndarray,
    q_min: float = 0.2,
    use_velocity: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Densify a (possibly sparse) track onto a contiguous frame grid.

    Returns:
        dense_xy: [F, J, 2] dense xy where F = max_frame - min_frame + 1
        dense_conf: [F, J] dense conf (zeros for missing frames)
        dense_mask: [F, J] originally-valid mask (False for missing frames)
        dense_frames: [F] absolute frame ids
    """
    if frame_idx.size == 0:
        return (
            np.zeros((0, NUM_JOINTS, 2), dtype=np.float32),
            np.zeros((0, NUM_JOINTS), dtype=np.float32),
            np.zeros((0, NUM_JOINTS), dtype=bool),
            np.zeros((0,), dtype=np.int64),
        )
    start = int(frame_idx.min())
    end = int(frame_idx.max())
    F = end - start + 1
    J = xy.shape[1]
    dense_xy = np.zeros((F, J, 2), dtype=np.float32)
    dense_conf = np.zeros((F, J), dtype=np.float32)
    dense_mask = np.zeros((F, J), dtype=bool)
    dense_frames = np.arange(start, end + 1, dtype=np.int64)
    for i, f in enumerate(frame_idx):
        rel = int(f) - start
        dense_xy[rel] = xy[i]
        dense_conf[rel] = conf[i]
        dense_mask[rel] = conf[i] >= q_min
    # forward-fill xy across the dense grid using past values only
    filled = dense_xy.copy()
    for j in range(J):
        last_idx = -1
        prev_idx = -1
        for t in range(F):
            if dense_mask[t, j]:
                prev_idx = last_idx
                last_idx = t
                continue
            if last_idx < 0:
                continue
            if use_velocity and prev_idx >= 0 and (last_idx - prev_idx) > 0:
                velocity = (
                    filled[last_idx, j] - filled[prev_idx, j]
                ) / float(last_idx - prev_idx)
                filled[t, j] = filled[last_idx, j] + velocity * (t - last_idx)
            else:
                filled[t, j] = filled[last_idx, j]
    return filled, dense_conf, dense_mask, dense_frames


__all__ = ["causal_forward_fill", "fill_full_track"]
