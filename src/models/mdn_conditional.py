"""Mixture-density network conditional baseline (Phase 3)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .past_encoder import PastEncoder


class MDNConditional(nn.Module):
    def __init__(
        self,
        past_encoder_kwargs: dict,
        num_components: int = 5,
        num_joints: int = 17,
        hidden_dim: int = 256,
        min_log_sigma: float = -5.0,
        max_log_sigma: float = 2.0,
    ) -> None:
        super().__init__()
        self.encoder = PastEncoder(**past_encoder_kwargs)
        D = self.encoder.hidden_dim
        self.K = num_components
        self.num_joints = num_joints
        self.head = nn.Sequential(
            nn.Linear(2 * D, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_components * 5),
        )
        self.min_log_sigma = min_log_sigma
        self.max_log_sigma = max_log_sigma

    def forward(self, x_past: torch.Tensor):
        h, g = self.encoder(x_past)
        g_exp = g.unsqueeze(1).expand(-1, h.shape[1], -1)
        feats = torch.cat([h, g_exp], dim=-1)
        out = self.head(feats)  # [B, J, K*5]
        out = out.reshape(*out.shape[:-1], self.K, 5)
        logits = out[..., 0]  # [B, J, K]
        mu = out[..., 1:3]  # [B, J, K, 2]
        log_sigma = out[..., 3:5].clamp(self.min_log_sigma, self.max_log_sigma)
        return logits, mu, log_sigma

    def log_prob(self, x_past: torch.Tensor, y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        logits, mu, log_sigma = self(x_past)
        log_mix = F.log_softmax(logits, dim=-1)  # [B, J, K]
        var = (2.0 * log_sigma).exp()  # [B, J, K, 2]
        y_expand = y.unsqueeze(-2)  # [B, J, 1, 2]
        diff = y_expand - mu
        comp_logp = -0.5 * ((diff**2 / var).sum(dim=-1) + 2.0 * log_sigma.sum(dim=-1) + 2.0 * math.log(2.0 * math.pi))
        # logsumexp over components
        joint_logp = torch.logsumexp(log_mix + comp_logp, dim=-1)  # [B, J]
        if mask is not None:
            joint_logp = joint_logp * mask.float()
        return joint_logp.sum(dim=-1)  # [B]


__all__ = ["MDNConditional"]
