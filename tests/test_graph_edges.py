"""Verify the COCO17 anatomical adjacency."""
from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data.graph import build_adjacency, normalized_adjacency
from src.data.coco17 import NUM_JOINTS


def test_symmetric_and_self_loop() -> None:
    A = build_adjacency(num_joints=NUM_JOINTS, add_self_loop=True)
    assert torch.allclose(A, A.T)
    assert torch.diag(A).sum() == float(NUM_JOINTS)


def test_normalized() -> None:
    A = build_adjacency(num_joints=NUM_JOINTS, add_self_loop=True)
    A_hat = normalized_adjacency(A)
    assert torch.isfinite(A_hat).all()
    assert torch.allclose(A_hat, A_hat.T, atol=1e-6)


if __name__ == "__main__":
    test_symmetric_and_self_loop()
    test_normalized()
    print("test_graph_edges: OK")
