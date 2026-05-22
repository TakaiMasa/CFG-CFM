"""End-to-end CFG-CFM model wiring PastEncoder + GraphVectorField."""
from __future__ import annotations

import torch
import torch.nn as nn

from .past_encoder import PastEncoder
from .graph_vector_field import GraphVectorField


class CFGCFM(nn.Module):
    def __init__(
        self,
        past_encoder_kwargs: dict,
        flow_field_kwargs: dict,
    ) -> None:
        super().__init__()
        self.encoder = PastEncoder(**past_encoder_kwargs)
        self.flow_field = GraphVectorField(
            past_dim=self.encoder.hidden_dim, **flow_field_kwargs
        )

    def encode(self, x_past: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x_past)

    def velocity(
        self,
        y_lambda: torch.Tensor,
        lam: torch.Tensor,
        h: torch.Tensor,
        g: torch.Tensor,
    ) -> torch.Tensor:
        return self.flow_field(y_lambda, lam, h, g)

    def forward(
        self,
        x_past: torch.Tensor,
        y_lambda: torch.Tensor,
        lam: torch.Tensor,
    ) -> torch.Tensor:
        h, g = self.encode(x_past)
        return self.flow_field(y_lambda, lam, h, g)


__all__ = ["CFGCFM"]
