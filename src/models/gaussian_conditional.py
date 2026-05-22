"""Gaussian conditional baseline (Phase 2)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .past_encoder import PastEncoder


class GaussianConditional(nn.Module):
    def __init__(
        self,
        past_encoder_kwargs: dict,
        num_joints: int = 17,
        hidden_dim: int = 256,
        min_log_sigma: float = -5.0,
        max_log_sigma: float = 2.0,
    ) -> None:
        super().__init__()
        self.encoder = PastEncoder(**past_encoder_kwargs)
        D = self.encoder.hidden_dim
        self.head = nn.Sequential(
            nn.Linear(2 * D, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4),
        )
        self.num_joints = num_joints
        self.min_log_sigma = min_log_sigma
        self.max_log_sigma = max_log_sigma

    def forward(self, x_past: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, g = self.encoder(x_past)
        g_exp = g.unsqueeze(1).expand(-1, h.shape[1], -1)
        feats = torch.cat([h, g_exp], dim=-1)  # [B, J, 2D]
        params = self.head(feats)  # [B, J, 4]
        mu = params[..., :2]
        log_sigma = params[..., 2:].clamp(self.min_log_sigma, self.max_log_sigma)
        return mu, log_sigma

    def log_prob(self, x_past: torch.Tensor, y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        mu, log_sigma = self(x_past)
        var = (2.0 * log_sigma).exp()
        diff = y - mu
        logp = -0.5 * (diff**2 / var + 2.0 * log_sigma + math.log(2.0 * math.pi))
        logp = logp.sum(dim=-1)  # [B, J]
        if mask is not None:
            logp = logp * mask.float()
        return logp.sum(dim=-1)  # [B]


__all__ = ["GaussianConditional"]
