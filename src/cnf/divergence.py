"""Exact and Hutchinson divergence estimators for CNF likelihood."""
from __future__ import annotations

from typing import Callable, Optional

import torch


def exact_divergence(
    v: torch.Tensor,
    y: torch.Tensor,
    create_graph: bool = False,
) -> torch.Tensor:
    """Compute ``sum_i d v_i / d y_i`` per sample.

    Args:
        v: [B, ...] velocity field output
        y: [B, ...] velocity field input (must have ``requires_grad``)
        create_graph: keep the graph (e.g. when likelihood is differentiated).
    Returns:
        div: [B]
    """
    if not y.requires_grad:
        raise RuntimeError("y must have requires_grad=True for divergence computation")
    B = y.shape[0]
    v_flat = v.reshape(B, -1)
    d = v_flat.shape[1]
    div = torch.zeros(B, device=y.device, dtype=y.dtype)
    for i in range(d):
        grad_i = torch.autograd.grad(
            v_flat[:, i].sum(),
            y,
            create_graph=create_graph,
            retain_graph=True,
            allow_unused=False,
        )[0]
        div = div + grad_i.reshape(B, -1)[:, i]
    return div


def hutchinson_divergence(
    v: torch.Tensor,
    y: torch.Tensor,
    num_samples: int = 1,
    create_graph: bool = False,
    rng: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Stochastic Hutchinson estimator for the divergence.

    div(v) ~ E_eps[ eps^T (dv/dy) eps ],  eps ~ Rademacher
    """
    if not y.requires_grad:
        raise RuntimeError("y must have requires_grad=True for divergence computation")
    B = y.shape[0]
    div = torch.zeros(B, device=y.device, dtype=y.dtype)
    for _ in range(num_samples):
        eps = torch.empty_like(y).uniform_(0, 1, generator=rng)
        eps = (eps > 0.5).to(y.dtype).mul(2).sub(1)  # Rademacher
        grad_eps_v = torch.autograd.grad(
            (v * eps).sum(),
            y,
            create_graph=create_graph,
            retain_graph=True,
        )[0]
        div = div + (grad_eps_v * eps).reshape(B, -1).sum(dim=-1)
    return div / num_samples


__all__ = ["exact_divergence", "hutchinson_divergence"]
