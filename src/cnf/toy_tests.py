"""Toy tests for divergence and CNF log-probability sign / scaling correctness."""
from __future__ import annotations

import math

import torch

from .divergence import exact_divergence
from .logprob import cnf_log_prob, standard_normal_logprob
from .ode_solvers import get_solver


def linear_divergence_test(dim: int = 6, device: str = "cpu") -> dict:
    """Check that exact_divergence matches trace(A) for v(y) = A y + b."""
    torch.manual_seed(0)
    A = torch.randn(dim, dim, device=device)
    b = torch.randn(dim, device=device)
    y = torch.randn(4, dim, device=device, requires_grad=True)
    v = y @ A.t() + b
    div = exact_divergence(v, y)
    expected = torch.full((4,), A.trace().item(), device=device)
    err = (div - expected).abs().max().item()
    return {"max_error": err, "trace_expected": A.trace().item()}


def scaling_flow_logprob_test(a: float = 0.5, dim: int = 6, batch: int = 4, num_steps: int = 32, solver: str = "rk4", device: str = "cpu") -> dict:
    """For dy/dlam = a y the closed-form log p(y1) is

        log p(y1) = log p0(exp(-a) y1) - a * d.
    """
    torch.manual_seed(1)
    y0 = torch.randn(batch, dim, device=device)
    y1 = math.exp(a) * y0
    def vel_fn(y, lam):
        return a * y
    logp = cnf_log_prob(vel_fn, y1, solver=solver, num_steps=num_steps, divergence="exact")
    expected = standard_normal_logprob(math.exp(-a) * y1) - a * dim
    err = (logp - expected).abs().max().item()
    return {"max_error": err, "logp": logp.detach().cpu().tolist(), "expected": expected.detach().cpu().tolist()}


def euler_rk4_consistency_test(a: float = 0.3, dim: int = 4, batch: int = 4, device: str = "cpu") -> dict:
    """Euler with many steps should agree with RK4 on the linear scaling flow."""
    torch.manual_seed(2)
    y1 = torch.randn(batch, dim, device=device)
    def vel_fn(y, lam):
        return a * y
    lp_euler = cnf_log_prob(vel_fn, y1, solver="euler", num_steps=512, divergence="exact")
    lp_rk4 = cnf_log_prob(vel_fn, y1, solver="rk4", num_steps=8, divergence="exact")
    err = (lp_euler - lp_rk4).abs().max().item()
    return {"max_error": err, "euler": lp_euler.detach().cpu().tolist(), "rk4": lp_rk4.detach().cpu().tolist()}


def run_all() -> dict:
    results = {
        "linear_divergence": linear_divergence_test(),
        "scaling_flow_logprob": scaling_flow_logprob_test(),
        "euler_rk4_consistency": euler_rk4_consistency_test(),
    }
    return results


if __name__ == "__main__":
    out = run_all()
    for k, v in out.items():
        print(f"{k}: {v}")
