"""ODE solvers (Euler, Heun, RK4) that also accumulate the log-determinant.

Each solver takes a callable ``vel_fn(y, lam) -> v`` and a divergence callable
``div_fn(v, y) -> div_per_sample`` and integrates the joint system

    dy / d lambda = v(y, lambda)
    d log_det / d lambda = div(y, lambda)

from ``lambda = 1`` (data side) backwards to ``lambda = 0`` (base side). The
returned ``delta`` equals ``-int_0^1 div(v) d lambda`` so that

    log p(Y_t) = log p_0(Y_0) + delta.
"""
from __future__ import annotations

from typing import Callable, Tuple

import torch


VelFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
DivFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _ensure_grad(y: torch.Tensor) -> torch.Tensor:
    y = y.detach().clone().requires_grad_(True)
    return y


def _eval_with_div(vel_fn: VelFn, div_fn: DivFn, y: torch.Tensor, lam: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    y_for_grad = _ensure_grad(y)
    v = vel_fn(y_for_grad, lam)
    div = div_fn(v, y_for_grad)
    return v.detach(), div.detach()


def integrate_euler(
    vel_fn: VelFn,
    div_fn: DivFn,
    y1: torch.Tensor,
    num_steps: int,
    direction: str = "reverse",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Euler integration with divergence accumulation."""
    if direction != "reverse":
        raise NotImplementedError("only reverse integration is used for likelihood")
    y = y1
    delta = torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
    dt = -1.0 / num_steps
    for k in reversed(range(num_steps)):
        lam = torch.full((y.shape[0],), (k + 1) / num_steps, device=y.device, dtype=y.dtype)
        v, div = _eval_with_div(vel_fn, div_fn, y, lam)
        y = y + dt * v
        delta = delta + dt * div
    return y, delta


def integrate_heun(
    vel_fn: VelFn,
    div_fn: DivFn,
    y1: torch.Tensor,
    num_steps: int,
    direction: str = "reverse",
) -> Tuple[torch.Tensor, torch.Tensor]:
    if direction != "reverse":
        raise NotImplementedError("only reverse integration is used for likelihood")
    y = y1
    delta = torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
    dt = -1.0 / num_steps
    for k in reversed(range(num_steps)):
        lam1 = torch.full((y.shape[0],), (k + 1) / num_steps, device=y.device, dtype=y.dtype)
        lam2 = torch.full((y.shape[0],), k / num_steps, device=y.device, dtype=y.dtype)
        v1, div1 = _eval_with_div(vel_fn, div_fn, y, lam1)
        y_pred = y + dt * v1
        v2, div2 = _eval_with_div(vel_fn, div_fn, y_pred, lam2)
        y = y + 0.5 * dt * (v1 + v2)
        delta = delta + 0.5 * dt * (div1 + div2)
    return y, delta


def integrate_rk4(
    vel_fn: VelFn,
    div_fn: DivFn,
    y1: torch.Tensor,
    num_steps: int,
    direction: str = "reverse",
) -> Tuple[torch.Tensor, torch.Tensor]:
    if direction != "reverse":
        raise NotImplementedError("only reverse integration is used for likelihood")
    y = y1
    delta = torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
    dt = -1.0 / num_steps
    for k in reversed(range(num_steps)):
        lam0 = (k + 1) / num_steps
        lam_mid = (k + 0.5) / num_steps
        lam_end = k / num_steps
        device = y.device
        dtype = y.dtype
        B = y.shape[0]
        lam0_t = torch.full((B,), lam0, device=device, dtype=dtype)
        lam_mid_t = torch.full((B,), lam_mid, device=device, dtype=dtype)
        lam_end_t = torch.full((B,), lam_end, device=device, dtype=dtype)
        k1_v, k1_d = _eval_with_div(vel_fn, div_fn, y, lam0_t)
        k2_v, k2_d = _eval_with_div(vel_fn, div_fn, y + 0.5 * dt * k1_v, lam_mid_t)
        k3_v, k3_d = _eval_with_div(vel_fn, div_fn, y + 0.5 * dt * k2_v, lam_mid_t)
        k4_v, k4_d = _eval_with_div(vel_fn, div_fn, y + dt * k3_v, lam_end_t)
        y = y + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        delta = delta + (dt / 6.0) * (k1_d + 2.0 * k2_d + 2.0 * k3_d + k4_d)
    return y, delta


SOLVERS = {
    "euler": integrate_euler,
    "heun": integrate_heun,
    "rk4": integrate_rk4,
}


def get_solver(name: str):
    if name.lower() not in SOLVERS:
        raise ValueError(f"unknown solver: {name}. choices = {list(SOLVERS)}")
    return SOLVERS[name.lower()]


__all__ = ["integrate_euler", "integrate_heun", "integrate_rk4", "get_solver", "SOLVERS"]
