
"""Rotary Positional Embeddings."""

import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_dim,
        max_seq_len=256,
        theta=10000.0
    ):

        super().__init__()

        assert head_dim % 2 == 0

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len

        inv_freq = 1.0 / (
            theta ** (
                torch.arange(
                    0, head_dim, 2
                ).float() / head_dim
            )
        )

        positions = torch.arange(
            max_seq_len
        ).float()

        angles = torch.outer(
            positions,
            inv_freq
        )

        self.register_buffer(
            "cos_cached",
            angles.cos(),
            persistent=False
        )

        self.register_buffer(
            "sin_cached",
            angles.sin(),
            persistent=False
        )

    def forward(self, x):

        seq_len = x.shape[-2]

        if seq_len > self.max_seq_len:
            raise ValueError("Context length exceeded")

        if x.shape[-1] != self.head_dim:
            raise ValueError("Incorrect head dimension")

        cos = self.cos_cached[:seq_len].to(x.dtype)
        sin = self.sin_cached[:seq_len].to(x.dtype)

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        rotated_even = x_even * cos - x_odd * sin
        rotated_odd = x_even * sin + x_odd * cos

        return torch.stack(
            [rotated_even, rotated_odd],
            dim=-1
        ).flatten(-2)
