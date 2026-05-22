"""Skeleton graph construction utilities."""
from __future__ import annotations

import numpy as np
import torch

from .coco17 import NUM_JOINTS, edge_index_pairs


def build_adjacency(num_joints: int = NUM_JOINTS, add_self_loop: bool = True) -> torch.Tensor:
    """Anatomical COCO17 adjacency, symmetric, optionally with self-loop."""
    A = torch.zeros(num_joints, num_joints, dtype=torch.float32)
    for a, b in edge_index_pairs():
        A[a, b] = 1.0
        A[b, a] = 1.0
    if add_self_loop:
        A = A + torch.eye(num_joints, dtype=torch.float32)
    return A


def normalized_adjacency(A: torch.Tensor) -> torch.Tensor:
    """Symmetric normalisation D^{-1/2} A D^{-1/2}."""
    deg = A.sum(dim=-1).clamp(min=1e-8)
    d_inv_sqrt = deg.pow(-0.5)
    D_inv_sqrt = torch.diag(d_inv_sqrt)
    return D_inv_sqrt @ A @ D_inv_sqrt


def edge_index(num_joints: int = NUM_JOINTS, add_self_loop: bool = True) -> torch.Tensor:
    """Return edges as a long tensor [2, E] including both directions."""
    pairs = edge_index_pairs()
    src: list = []
    dst: list = []
    for a, b in pairs:
        src.append(a)
        dst.append(b)
        src.append(b)
        dst.append(a)
    if add_self_loop:
        for j in range(num_joints):
            src.append(j)
            dst.append(j)
    return torch.tensor([src, dst], dtype=torch.long)


__all__ = [
    "build_adjacency",
    "normalized_adjacency",
    "edge_index",
]
