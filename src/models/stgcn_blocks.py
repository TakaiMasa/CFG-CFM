"""Building blocks for the causal spatio-temporal graph encoder.

The temporal convolutions are strictly left-padded so that the hidden state at
frame ``t-1`` cannot see frame ``t`` or any future frame.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..data.graph import build_adjacency, normalized_adjacency


def _make_norm(name: str, dim: int) -> nn.Module:
    name = name.lower()
    if name == "layernorm":
        return nn.LayerNorm(dim)
    if name == "rmsnorm":
        return nn.RMSNorm(dim)
    if name in ("none", "identity"):
        return nn.Identity()
    raise ValueError(f"unsupported normalisation: {name}")


class GraphConv(nn.Module):
    """Single graph convolution using a fixed normalised adjacency."""

    def __init__(self, in_channels: int, out_channels: int, num_joints: int = 17):
        super().__init__()
        A = build_adjacency(num_joints)
        A_hat = normalized_adjacency(A)
        self.register_buffer("A_hat", A_hat, persistent=False)
        self.proj = nn.Linear(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, J, C]
        y = self.proj(x)
        y = torch.einsum("ij,btjc->btic", self.A_hat, y)
        return y


class CausalTemporalConv(nn.Module):
    """Depthwise causal temporal conv with left padding."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
            groups=channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, J, C]
        B, T, J, C = x.shape
        h = x.permute(0, 2, 3, 1).reshape(B * J, C, T)
        h = nn.functional.pad(h, (self.left_pad, 0))
        h = self.conv(h)
        h = h.reshape(B, J, C, T).permute(0, 3, 1, 2).contiguous()
        return h


class STGCNBlock(nn.Module):
    """Spatial graph conv + causal temporal conv + activation + LN + residual."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        num_joints: int = 17,
        norm: str = "layernorm",
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.spatial = GraphConv(channels, channels, num_joints=num_joints)
        self.temporal = CausalTemporalConv(channels, kernel_size=kernel_size, dilation=dilation)
        self.norm1 = _make_norm(norm, channels)
        self.norm2 = _make_norm(norm, channels)
        if activation.lower() == "silu":
            self.act = nn.SiLU()
        elif activation.lower() == "gelu":
            self.act = nn.GELU()
        else:
            self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, J, C]
        h = self.spatial(x)
        h = self.norm1(h)
        h = self.act(h)
        h = h + x
        residual = h
        h = self.temporal(h)
        h = self.norm2(h)
        h = self.act(h)
        return h + residual


__all__ = ["GraphConv", "CausalTemporalConv", "STGCNBlock"]
