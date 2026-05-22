"""Flow Matching training loss for the current-frame skeleton graph.

Linear probability path:
    Y_lambda = (1 - lambda) * Z + lambda * Y_t,   Z ~ N(0, I)
Target velocity:
    u = Y_t - Z
Loss:
    E_lambda E_Y E_Z [ || v_theta(Y_lambda, lambda, h_t) - (Y_t - Z) ||^2 ]
"""
from __future__ import annotations

from typing import Optional

import torch


def linear_path_sample(
    y: torch.Tensor,
    z: Optional[torch.Tensor] = None,
    lam: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if z is None:
        z = torch.randn_like(y)
    if lam is None:
        lam = torch.rand(y.shape[0], device=y.device, dtype=y.dtype)
    lam_b = lam.view(-1, *([1] * (y.dim() - 1)))
    y_lambda = (1.0 - lam_b) * z + lam_b * y
    target_v = y - z
    return y_lambda, target_v, lam


def flow_matching_loss(
    pred_v: torch.Tensor,
    target_v: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    diff = (pred_v - target_v) ** 2  # [B, J, 2]
    per_joint = diff.sum(dim=-1)  # [B, J]
    if mask is None:
        return 0.5 * per_joint.mean()
    mask_f = mask.float()
    numer = (per_joint * mask_f).sum()
    denom = 2.0 * mask_f.sum().clamp_min(eps)
    return numer / denom


__all__ = ["linear_path_sample", "flow_matching_loss"]
