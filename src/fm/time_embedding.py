"""Sinusoidal time embedding for the Flow Matching diffusion time lambda."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    """Embed ``lambda in [0, 1]`` into a vector of size ``dim``."""

    def __init__(self, dim: int = 64, max_period: float = 10000.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("time embedding dim must be even")
        self.dim = dim
        self.max_period = max_period

    def forward(self, lam: torch.Tensor) -> torch.Tensor:
        if lam.dim() == 0:
            lam = lam[None]
        # Treat lambda as a continuous time in [0, 1] and rescale to a typical
        # diffusion time range for numerical stability.
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, dtype=lam.dtype, device=lam.device)
            / half
        )
        # Scale lambda to span a wider range
        args = lam.unsqueeze(-1) * freqs * 1000.0
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return emb


__all__ = ["SinusoidalTimeEmbedding"]
