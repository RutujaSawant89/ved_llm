
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config_v2 import ModelConfigV2
from .transformer_block_v2 import TransformerBlockV2
from .rmsnorm import RMSNorm


class TrustLMV2(nn.Module):

    def __init__(self, cfg=None):

        super().__init__()

        self.cfg = cfg if cfg is not None else ModelConfigV2()
        cfg = self.cfg

        self.token_embedding = nn.Embedding(
            cfg.vocab_size,
            cfg.d_model
        )

        self.dropout = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlockV2(cfg)
            for _ in range(cfg.n_layers)
        ])

        self.final_norm = RMSNorm(
            cfg.d_model,
            eps=cfg.rms_eps
        )

        self.lm_head = nn.Linear(
            cfg.d_model,
            cfg.vocab_size,
            bias=False
        )

        self.apply(self._init_weights)

        if cfg.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

    def _init_weights(self, module):

        if isinstance(module, (nn.Linear, nn.Embedding)):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if isinstance(module, nn.Linear):
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, input_ids, targets=None):

        B, T = input_ids.shape

        if T > self.cfg.context_length:
            raise ValueError(
                "Maximum context length exceeded"
            )

        x = self.token_embedding(input_ids)

        x = self.dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        if targets is None:
            return logits

        loss = F.cross_entropy(
            logits.reshape(-1, self.cfg.vocab_size),
            targets.reshape(-1),
            ignore_index=-1
        )

        return logits, loss

    def get_num_params(self):

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )
