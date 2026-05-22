"""Logprob sign / scaling test for the CNF integration."""
from __future__ import annotations

import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.cnf.logprob import cnf_log_prob, standard_normal_logprob


def test_scaling_flow_logprob() -> None:
    torch.manual_seed(11)
    a = 0.7
    d = 6
    B = 5
    y0 = torch.randn(B, d)
    y1 = math.exp(a) * y0
    def vel_fn(y, lam):
        return a * y
    logp = cnf_log_prob(vel_fn, y1, solver="rk4", num_steps=32, divergence="exact")
    expected = standard_normal_logprob(math.exp(-a) * y1) - a * d
    assert torch.allclose(logp, expected, atol=1e-3)


def test_zero_flow_logprob() -> None:
    torch.manual_seed(12)
    y = torch.randn(3, 4)
    def vel_fn(yy, lam):
        # zero velocity but graph-connected to yy so that divergence can flow
        return 0.0 * yy
    logp = cnf_log_prob(vel_fn, y, solver="euler", num_steps=4, divergence="exact")
    assert torch.allclose(logp, standard_normal_logprob(y), atol=1e-4)


if __name__ == "__main__":
    test_scaling_flow_logprob()
    test_zero_flow_logprob()
    print("test_ode_logprob_sign: OK")
