"""Graph-conditioned vector field for the current-frame skeleton.

Input:
    Y_lambda: [B, J, 2]  current-frame noisy skeleton (Flow Matching variable)
    lam:      [B]        diffusion time in [0, 1]
    h_t:      [B, J, D]  per-joint past context (from PastEncoder)
    g_t:      [B, D]     global past context

Output:
    v_theta(Y_lambda, lam, h_t, g_t): [B, J, 2]

Design notes:
    - No BatchNorm / Dropout (CNF likelihood requires per-sample determinism).
    - Differences ``Y_lambda[i] - Y_lambda[j]`` are used in message passing so
      that gradients flow through Y_lambda for divergence computation.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..data.coco17 import edge_index_pairs
from ..fm.time_embedding import SinusoidalTimeEmbedding


class GraphMessageBlock(nn.Module):
    def __init__(self, hidden_dim: int, message_hidden: int | None = None, activation: str = "silu") -> None:
        super().__init__()
        mh = message_hidden or hidden_dim
        act = nn.SiLU() if activation.lower() == "silu" else nn.GELU()
        self.message_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + 2, mh),
            act,
            nn.Linear(mh, hidden_dim),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, mh),
            act,
            nn.Linear(mh, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        a: torch.Tensor,  # [B, J, H]
        y: torch.Tensor,  # [B, J, 2]
        edges_src: torch.Tensor,  # [E]
        edges_dst: torch.Tensor,  # [E]
        num_joints: int,
    ) -> torch.Tensor:
        # gather node features and coordinate differences along edges
        a_src = a[:, edges_src]  # [B, E, H]
        a_dst = a[:, edges_dst]
        y_src = y[:, edges_src]
        y_dst = y[:, edges_dst]
        delta = y_dst - y_src
        msg_input = torch.cat([a_dst, a_src, delta], dim=-1)
        m = self.message_mlp(msg_input)  # [B, E, H]
        # aggregate: sum into destination nodes (cast to match in case AMP keeps
        # ``a`` in fp32 while ``m`` comes back as fp16)
        out = torch.zeros_like(a)
        out.index_add_(1, edges_dst, m.to(out.dtype))
        # update
        upd = self.update_mlp(torch.cat([a, out], dim=-1))
        return self.norm(a + upd)


class GraphVectorField(nn.Module):
    def __init__(
        self,
        past_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 4,
        time_embedding_dim: int = 64,
        joint_embedding_dim: int = 64,
        num_joints: int = 17,
        activation: str = "silu",
        final_init_scale: float = 0.01,
    ) -> None:
        super().__init__()
        self.num_joints = num_joints
        self.hidden_dim = hidden_dim
        self.joint_embedding = nn.Embedding(num_joints, joint_embedding_dim)
        self.time_embedding = SinusoidalTimeEmbedding(time_embedding_dim)
        in_dim = 2 + joint_embedding_dim + time_embedding_dim + past_dim + past_dim
        act = nn.SiLU() if activation.lower() == "silu" else nn.GELU()
        self.input_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            act,
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [GraphMessageBlock(hidden_dim, activation=activation) for _ in range(num_layers)]
        )
        self.out = nn.Linear(hidden_dim, 2)
        # Small final-layer init helps Flow Matching stability
        nn.init.normal_(self.out.weight, std=final_init_scale)
        nn.init.zeros_(self.out.bias)
        # Edge index (with both directions, no self-loop since we have residuals)
        pairs = edge_index_pairs()
        src: list = []
        dst: list = []
        for a, b in pairs:
            src.append(a)
            dst.append(b)
            src.append(b)
            dst.append(a)
        self.register_buffer("edges_src", torch.tensor(src, dtype=torch.long), persistent=False)
        self.register_buffer("edges_dst", torch.tensor(dst, dtype=torch.long), persistent=False)

    def forward(
        self,
        y_lambda: torch.Tensor,  # [B, J, 2]
        lam: torch.Tensor,  # [B] or scalar
        h: torch.Tensor,  # [B, J, past_dim]
        g: torch.Tensor,  # [B, past_dim]
    ) -> torch.Tensor:
        B, J, _ = y_lambda.shape
        if lam.dim() == 0:
            lam = lam.expand(B)
        elif lam.dim() == 2:
            lam = lam.view(-1)
        lam_emb = self.time_embedding(lam)  # [B, T]
        joint_idx = torch.arange(J, device=y_lambda.device)
        joint_emb = self.joint_embedding(joint_idx)  # [J, Dj]
        joint_emb = joint_emb.unsqueeze(0).expand(B, -1, -1)
        lam_emb = lam_emb.unsqueeze(1).expand(-1, J, -1)
        g_exp = g.unsqueeze(1).expand(-1, J, -1)
        node_in = torch.cat([y_lambda, joint_emb, lam_emb, h, g_exp], dim=-1)
        a = self.input_mlp(node_in)
        for block in self.blocks:
            a = block(a, y_lambda, self.edges_src, self.edges_dst, num_joints=J)
        v = self.out(a)
        return v


__all__ = ["GraphVectorField"]
