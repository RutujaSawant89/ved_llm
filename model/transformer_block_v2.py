
import torch
import torch.nn as nn

from .rmsnorm import RMSNorm
from .attention_v2 import CausalAttentionV2
from .feed_forward import FeedForward


class TransformerBlockV2(nn.Module):

    def __init__(self, cfg):

        super().__init__()

        self.norm1 = RMSNorm(
            cfg.d_model,
            eps=cfg.rms_eps
        )

        self.attention = CausalAttentionV2(cfg)

        self.norm2 = RMSNorm(
            cfg.d_model,
            eps=cfg.rms_eps
        )

        self.feed_forward = FeedForward(
            embedding_dim=cfg.d_model,
            hidden_dim=cfg.d_ff,
            dropout=cfg.dropout,
            bias=False
        )

    def forward(self, x):

        x = x + self.attention(self.norm1(x))

        x = x + self.feed_forward(self.norm2(x))

        return x
