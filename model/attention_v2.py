
"""Multi-head causal attention with RoPE."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import RotaryEmbedding


class CausalAttentionV2(nn.Module):

    def __init__(self, cfg):

        super().__init__()

        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.d_model = cfg.d_model
        self.dropout = cfg.dropout

        self.qkv = nn.Linear(
            cfg.d_model,
            3 * cfg.d_model,
            bias=False
        )

        self.out_proj = nn.Linear(
            cfg.d_model,
            cfg.d_model,
            bias=False
        )

        self.rope = RotaryEmbedding(
            cfg.head_dim,
            cfg.context_length,
            cfg.rope_theta
        )

    def forward(self, x):

        B, T, C = x.shape

        q, k, v = self.qkv(x).chunk(
            3,
            dim=-1
        )

        q = q.reshape(
            B, T, self.n_heads, self.head_dim
        ).transpose(1, 2)

        k = k.reshape(
            B, T, self.n_heads, self.head_dim
        ).transpose(1, 2)

        v = v.reshape(
            B, T, self.n_heads, self.head_dim
        ).transpose(1, 2)

        q = self.rope(q)
        k = self.rope(k)

        output = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=(
                self.dropout
                if self.training else 0.0
            ),
            is_causal=True
        )

        output = output.transpose(
            1, 2
        ).contiguous().reshape(B, T, C)

        return self.out_proj(output)
