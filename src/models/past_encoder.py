"""Causal spatio-temporal graph encoder.

Input:  [B, L, J, C_in]  (default C_in = 6: x, y, dx, dy, conf, valid_mask)
Output:
    h_t: [B, J, D]   per-joint context taken from the last temporal step
    g_t: [B, D]      global context via confidence-weighted pooling
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .stgcn_blocks import STGCNBlock


class PastEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 6,
        hidden_dim: int = 128,
        num_layers: int = 4,
        kernel_size: int = 3,
        dilations: Sequence[int] = (1, 2, 4, 8),
        num_joints: int = 17,
        norm: str = "layernorm",
        activation: str = "silu",
        confidence_channel: int = 4,
        valid_channel: int = 5,
    ) -> None:
        super().__init__()
        if len(dilations) != num_layers:
            raise ValueError("dilations length must equal num_layers")
        self.input_proj = nn.Linear(in_channels, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                STGCNBlock(
                    hidden_dim,
                    kernel_size=kernel_size,
                    dilation=d,
                    num_joints=num_joints,
                    norm=norm,
                    activation=activation,
                )
                for d in dilations
            ]
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.hidden_dim = hidden_dim
        self.confidence_channel = confidence_channel
        self.valid_channel = valid_channel

    def forward(self, x_past: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x_past: [B, L, J, C]
        weights = None
        if x_past.shape[-1] > self.confidence_channel:
            conf = x_past[..., self.confidence_channel]
            valid = x_past[..., self.valid_channel]
            weights = (conf.clamp(min=0.0) * valid).detach()
        h = self.input_proj(x_past)
        for block in self.blocks:
            h = block(h)
        h = self.output_norm(h)
        h_last = h[:, -1]  # [B, J, D]
        if weights is None:
            g = h.mean(dim=(1, 2))
        else:
            w = weights.unsqueeze(-1)  # [B, L, J, 1]
            denom = w.sum(dim=(1, 2)).clamp(min=1e-6)
            g = (h * w).sum(dim=(1, 2)) / denom
        return h_last, g


__all__ = ["PastEncoder"]
