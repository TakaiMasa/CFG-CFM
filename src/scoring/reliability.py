"""Reliability gating utilities."""
from __future__ import annotations

import torch


def valid_joint_count(target_mask: torch.Tensor) -> torch.Tensor:
    """Return the number of originally-valid joints per sample."""
    return target_mask.float().sum(dim=-1)


def reliability_mask(target_mask: torch.Tensor, min_joints: int = 10) -> torch.Tensor:
    return valid_joint_count(target_mask) >= float(min_joints)


__all__ = ["valid_joint_count", "reliability_mask"]
