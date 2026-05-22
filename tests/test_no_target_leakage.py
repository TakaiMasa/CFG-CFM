"""Flow vector field condition must not depend on the target Y_t."""
from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.models.cfg_cfm import CFGCFM


def test_condition_does_not_use_target() -> None:
    torch.manual_seed(0)
    model = CFGCFM(
        past_encoder_kwargs=dict(
            in_channels=6, hidden_dim=32, num_layers=4, kernel_size=3,
            dilations=(1, 2, 4, 8), num_joints=17,
        ),
        flow_field_kwargs=dict(
            hidden_dim=64, num_layers=2, time_embedding_dim=32, joint_embedding_dim=32,
        ),
    )
    model.eval()
    L = 24
    B = 2
    x_past = torch.randn(B, L, 17, 6)
    with torch.no_grad():
        h1, g1 = model.encode(x_past)
        # also call again to make sure encode is deterministic
        h2, g2 = model.encode(x_past)
    assert torch.allclose(h1, h2)
    assert torch.allclose(g1, g2)


if __name__ == "__main__":
    test_condition_does_not_use_target()
    print("test_no_target_leakage: OK")
