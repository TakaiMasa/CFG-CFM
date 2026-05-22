"""Mutating the target frame must not change (c_t, s_t)."""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data.coco17 import LEFT_HIP, NUM_JOINTS, RIGHT_HIP
from src.data.normalization import (
    NormalizationConfig,
    per_frame_center_scale,
    target_reference,
)


def _make_track(T: int = 30) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    xy = rng.normal(loc=100.0, scale=20.0, size=(T, NUM_JOINTS, 2)).astype(np.float32)
    # ensure left/right hips are valid
    conf = np.full((T, NUM_JOINTS), 0.9, dtype=np.float32)
    return xy, conf


def test_target_perturbation_does_not_change_reference() -> None:
    xy, conf = _make_track(T=30)
    config = NormalizationConfig(q_min=0.2, a_min=10.0, center_window=3)
    mask = conf >= 0.2

    t = 24  # target frame
    L = 24
    rho, rho_valid, a, a_valid = per_frame_center_scale(xy, mask, config)
    c0, s0 = target_reference(rho, rho_valid, a, a_valid, t=t, L=L, center_window=3)

    # Perturb only the target frame
    xy_perturbed = xy.copy()
    xy_perturbed[t] += 200.0
    rho2, rho2_valid, a2, a2_valid = per_frame_center_scale(xy_perturbed, mask, config)
    c1, s1 = target_reference(rho2, rho2_valid, a2, a2_valid, t=t, L=L, center_window=3)

    assert c0 is not None
    assert c1 is not None
    assert np.allclose(c0, c1, atol=1e-6), f"centre changed: {c0} -> {c1}"
    assert abs(s0 - s1) < 1e-6, f"scale changed: {s0} -> {s1}"


def test_future_does_not_change_reference() -> None:
    xy, conf = _make_track(T=40)
    config = NormalizationConfig(q_min=0.2, a_min=10.0, center_window=3)
    mask = conf >= 0.2
    rho, rho_valid, a, a_valid = per_frame_center_scale(xy, mask, config)
    c0, s0 = target_reference(rho, rho_valid, a, a_valid, t=24, L=24, center_window=3)
    # mutate future frames only
    xy_future = xy.copy()
    xy_future[25:] += 500.0
    rho2, rho2_valid, a2, a2_valid = per_frame_center_scale(xy_future, mask, config)
    c1, s1 = target_reference(rho2, rho2_valid, a2, a2_valid, t=24, L=24, center_window=3)
    assert np.allclose(c0, c1)
    assert abs(s0 - s1) < 1e-6


if __name__ == "__main__":
    test_target_perturbation_does_not_change_reference()
    test_future_does_not_change_reference()
    print("test_normalization_causal: OK")
