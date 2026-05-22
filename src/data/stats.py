"""Dataset-level standardisation statistics."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np


@dataclass
class StandardizationStats:
    pos_mean: np.ndarray  # [J, 2]
    pos_std: np.ndarray  # [J, 2]
    vel_mean: np.ndarray  # [J, 2]
    vel_std: np.ndarray  # [J, 2]
    joint_order: str = "COCO17"
    q_min: float = 0.2
    normalization: str = "past_reference"
    center: str = "median_t-3_to_t-1"
    scale: str = "median_bbox_t-L_to_t-1"
    sigma_floor: float = 1e-3

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "joint_order": self.joint_order,
            "q_min": self.q_min,
            "pos_mean": self.pos_mean.tolist(),
            "pos_std": self.pos_std.tolist(),
            "vel_mean": self.vel_mean.tolist(),
            "vel_std": self.vel_std.tolist(),
            "normalization": self.normalization,
            "center": self.center,
            "scale": self.scale,
            "sigma_floor": self.sigma_floor,
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "StandardizationStats":
        with open(path, "r") as f:
            payload = json.load(f)
        return cls(
            pos_mean=np.asarray(payload["pos_mean"], dtype=np.float32),
            pos_std=np.asarray(payload["pos_std"], dtype=np.float32),
            vel_mean=np.asarray(payload["vel_mean"], dtype=np.float32),
            vel_std=np.asarray(payload["vel_std"], dtype=np.float32),
            joint_order=payload.get("joint_order", "COCO17"),
            q_min=payload.get("q_min", 0.2),
            normalization=payload.get("normalization", "past_reference"),
            center=payload.get("center", "median_t-3_to_t-1"),
            scale=payload.get("scale", "median_bbox_t-L_to_t-1"),
            sigma_floor=payload.get("sigma_floor", 1e-3),
        )


class WelfordAccumulator:
    """Per-element streaming mean/variance for arrays of shape ``[J, 2]``."""

    def __init__(self, num_joints: int = 17) -> None:
        self.num_joints = num_joints
        self.n = 0.0
        self.mean = np.zeros((num_joints, 2), dtype=np.float64)
        self.M2 = np.zeros((num_joints, 2), dtype=np.float64)
        self.mask_sum = np.zeros((num_joints, 2), dtype=np.float64)
        self.weighted_mean = np.zeros((num_joints, 2), dtype=np.float64)
        self.weighted_M2 = np.zeros((num_joints, 2), dtype=np.float64)

    def update(self, x: np.ndarray, mask: Optional[np.ndarray] = None) -> None:
        """Add a batch of samples ``x`` shaped ``[B, J, 2]`` (or ``[J, 2]``)."""
        if x.ndim == 2:
            x = x[None, ...]
            if mask is not None:
                mask = mask[None, ...]
        B = x.shape[0]
        x = x.astype(np.float64, copy=False)
        if mask is None:
            for b in range(B):
                self.n += 1
                delta = x[b] - self.mean
                self.mean += delta / self.n
                delta2 = x[b] - self.mean
                self.M2 += delta * delta2
            return
        mask = mask.astype(bool)
        # broadcast mask to (B, J, 2)
        if mask.ndim == 2:
            mask = np.broadcast_to(mask[..., None], (B, self.num_joints, 2))
        for b in range(B):
            m = mask[b]
            if not m.any():
                continue
            # update per-element weighted mean using count incrementing by 1 only
            # where mask is True
            for j in range(self.num_joints):
                for c in range(2):
                    if not m[j, c]:
                        continue
                    self.mask_sum[j, c] += 1.0
                    delta = x[b, j, c] - self.weighted_mean[j, c]
                    self.weighted_mean[j, c] += delta / self.mask_sum[j, c]
                    delta2 = x[b, j, c] - self.weighted_mean[j, c]
                    self.weighted_M2[j, c] += delta * delta2

    def finalize(self, masked: bool = False) -> tuple[np.ndarray, np.ndarray]:
        if masked:
            count = np.maximum(self.mask_sum, 1.0)
            mean = self.weighted_mean
            var = self.weighted_M2 / np.maximum(self.mask_sum - 1.0, 1.0)
        else:
            if self.n < 2:
                raise RuntimeError("not enough samples to compute statistics")
            mean = self.mean
            var = self.M2 / (self.n - 1.0)
        std = np.sqrt(var)
        return mean.astype(np.float32), std.astype(np.float32)


__all__ = ["StandardizationStats", "WelfordAccumulator"]
