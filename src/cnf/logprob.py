"""High-level CNF log-probability evaluation for CFG-CFM."""
from __future__ import annotations

import math
from typing import Callable

import torch

from .divergence import exact_divergence, hutchinson_divergence
from .ode_solvers import get_solver


def standard_normal_logprob(z: torch.Tensor) -> torch.Tensor:
    """Log density of N(0, I) for an arbitrary trailing shape."""
    B = z.shape[0]
    z_flat = z.reshape(B, -1)
    d = z_flat.shape[1]
    return -0.5 * (z_flat.pow(2).sum(dim=-1) + d * math.log(2.0 * math.pi))


def cnf_log_prob(
    velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    y: torch.Tensor,
    solver: str = "rk4",
    num_steps: int = 8,
    divergence: str = "exact",
    hutchinson_samples: int = 1,
) -> torch.Tensor:
    """Compute ``log p_theta(y)`` by integrating the reverse ODE from lam=1 to lam=0.

    ``velocity_fn`` should be a closure that captures any conditioning ``h, g``
    so that the signature is ``(y, lam) -> v``.
    """
    if divergence == "exact":
        div_fn = lambda v, yy: exact_divergence(v, yy, create_graph=False)
    elif divergence == "hutchinson":
        def div_fn(v, yy):
            return hutchinson_divergence(v, yy, num_samples=hutchinson_samples)
    elif divergence == "none":
        def div_fn(v, yy):
            return torch.zeros(yy.shape[0], device=yy.device, dtype=yy.dtype)
    else:
        raise ValueError(f"unknown divergence: {divergence}")
    integrator = get_solver(solver)
    z0, delta = integrator(velocity_fn, div_fn, y, num_steps=num_steps)
    return standard_normal_logprob(z0) + delta


__all__ = ["standard_normal_logprob", "cnf_log_prob"]
