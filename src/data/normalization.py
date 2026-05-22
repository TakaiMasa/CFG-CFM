"""Past-reference normalisation (section 4 of the design document).

Key property: for every target frame ``t`` we build the centre / scale only
from frames ``t-L .. t-1``. The current frame ``t`` is never used to estimate
the normalisation parameters; otherwise the anomaly signal in the current
frame would leak into the normalisation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .coco17 import LEFT_HIP, RIGHT_HIP, NUM_JOINTS, TORSO_JOINTS


@dataclass
class NormalizationConfig:
    q_min: float = 0.2
    a_min: float = 20.0
    eps: float = 1e-6
    center_window: int = 3  # median of rho over the last `center_window` frames


def _frame_center(xy: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
    """Per-frame body centre rho_tau following the priority in section 4.3.

    Args:
        xy: [J, 2]
        mask: [J] bool, True == valid joint
    """
    if mask[LEFT_HIP] and mask[RIGHT_HIP]:
        return 0.5 * (xy[LEFT_HIP] + xy[RIGHT_HIP])
    valid_torso = [j for j in TORSO_JOINTS if mask[j]]
    if len(valid_torso) >= 2:
        return xy[valid_torso].mean(axis=0)
    if mask.sum() >= 5:
        valid_pts = xy[mask]
        xmin, ymin = valid_pts.min(axis=0)
        xmax, ymax = valid_pts.max(axis=0)
        return np.array([0.5 * (xmin + xmax), 0.5 * (ymin + ymax)], dtype=np.float32)
    return None


def _frame_scale(xy: np.ndarray, mask: np.ndarray, a_min: float) -> Optional[float]:
    if mask.sum() < 2:
        return None
    valid_pts = xy[mask]
    xmin, ymin = valid_pts.min(axis=0)
    xmax, ymax = valid_pts.max(axis=0)
    a = float(max(xmax - xmin, ymax - ymin))
    a = max(a, a_min)
    return a


def per_frame_center_scale(
    xy: np.ndarray,
    mask: np.ndarray,
    config: NormalizationConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per-frame center / scale and their validity over a dense track.

    Args:
        xy: [T, J, 2]
        mask: [T, J] bool, original validity
        config: normalisation config.

    Returns:
        rho: [T, 2] per-frame centres (last-valid forward-filled)
        rho_valid: [T] bool, whether the centre at this frame was computed
            from this frame's own joints (used in median pooling)
        a: [T] per-frame scales (last-valid forward-filled, clamped to a_min)
        a_valid: [T]
    """
    T, J, _ = xy.shape
    rho = np.zeros((T, 2), dtype=np.float32)
    rho_valid = np.zeros((T,), dtype=bool)
    a = np.zeros((T,), dtype=np.float32)
    a_valid = np.zeros((T,), dtype=bool)

    last_rho: Optional[np.ndarray] = None
    last_a: Optional[float] = None

    for t in range(T):
        c = _frame_center(xy[t], mask[t])
        if c is not None:
            rho[t] = c
            rho_valid[t] = True
            last_rho = c
        elif last_rho is not None:
            rho[t] = last_rho
        else:
            rho[t] = 0.0  # will be filtered later by sample-validity checks
        s = _frame_scale(xy[t], mask[t], config.a_min)
        if s is not None:
            a[t] = s
            a_valid[t] = True
            last_a = s
        elif last_a is not None:
            a[t] = last_a
        else:
            a[t] = config.a_min
    return rho, rho_valid, a, a_valid


def target_reference(
    rho: np.ndarray,
    rho_valid: np.ndarray,
    a: np.ndarray,
    a_valid: np.ndarray,
    t: int,
    L: int,
    center_window: int,
) -> tuple[Optional[np.ndarray], Optional[float]]:
    """Compute (c_t, s_t) using only frames ``t-L .. t-1``.

    Centre: median over the last ``center_window`` valid centres.
    Scale: median over valid scales in ``[t-L, t-1]``.
    Returns ``(None, None)`` when the past window has no usable values.
    """
    if t < L:
        return None, None
    past_start = t - L
    past_end = t  # exclusive
    rho_window = rho[past_start:past_end]
    rho_v = rho_valid[past_start:past_end]
    a_window = a[past_start:past_end]
    a_v = a_valid[past_start:past_end]

    # centre: prefer the last `center_window` valid centres
    cw = max(1, center_window)
    valid_recent = rho_window[rho_v]
    if rho_v[-cw:].sum() > 0:
        recent = rho_window[max(0, L - cw) : L]
        recent_valid = rho_v[max(0, L - cw) : L]
        if recent_valid.sum() > 0:
            c_t = np.median(recent[recent_valid], axis=0)
        else:
            c_t = valid_recent[-1] if valid_recent.size > 0 else None
    else:
        c_t = valid_recent[-1] if valid_recent.size > 0 else None

    if c_t is None:
        return None, None

    if a_v.sum() == 0:
        return None, None
    s_t = float(np.median(a_window[a_v]))

    return np.asarray(c_t, dtype=np.float32), s_t


def normalize_window(
    xy: np.ndarray,
    c_t: np.ndarray,
    s_t: float,
    eps: float = 1e-6,
) -> np.ndarray:
    """Apply ``(xy - c_t) / (s_t + eps)`` across a sequence."""
    return (xy - c_t.reshape(1, 1, 2)) / (s_t + eps)


def normalize_window_torch(
    xy: torch.Tensor, c_t: torch.Tensor, s_t: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    return (xy - c_t.view(*([1] * (xy.dim() - 1)), 2)) / (s_t.view(*([1] * (xy.dim() - 1)), 1) + eps)


__all__ = [
    "NormalizationConfig",
    "per_frame_center_scale",
    "target_reference",
    "normalize_window",
    "normalize_window_torch",
]
