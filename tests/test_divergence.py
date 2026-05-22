"""Exact divergence equals trace(A) for the linear vector field v = A y + b."""
from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.cnf.divergence import exact_divergence, hutchinson_divergence


def test_exact_matches_trace() -> None:
    torch.manual_seed(7)
    d = 8
    A = torch.randn(d, d)
    b = torch.randn(d)
    y = torch.randn(4, d, requires_grad=True)
    v = y @ A.t() + b
    div = exact_divergence(v, y)
    expected = torch.full((4,), A.trace().item())
    assert torch.allclose(div, expected, atol=1e-4)


def test_hutchinson_unbiased() -> None:
    torch.manual_seed(8)
    d = 16
    A = torch.randn(d, d) * 0.1
    expected = A.trace().item()
    y = torch.randn(8, d, requires_grad=True)
    v = y @ A.t()
    estimates = []
    for _ in range(64):
        estimates.append(hutchinson_divergence(v, y, num_samples=1).detach())
    mean_est = torch.stack(estimates).mean().item()
    assert abs(mean_est - expected) < 0.2 * abs(expected) + 0.5


if __name__ == "__main__":
    test_exact_matches_trace()
    test_hutchinson_unbiased()
    print("test_divergence: OK")
