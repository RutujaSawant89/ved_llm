
"""Architecture configuration for Ved.Ai V2."""

from dataclasses import dataclass


@dataclass
class ModelConfigV2:

    vocab_size: int = 8000
    context_length: int = 256

    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4

    d_ff: int = 704

    dropout: float = 0.1
    rms_eps: float = 1e-5
    rope_theta: float = 10000.0

    tie_weights: bool = True

    pad_token_id: int = 0
    bos_token_id: int = 2
    eos_token_id: int = 3

    @property
    def head_dim(self):
        return self.d_model // self.n_heads

    def __post_init__(self):

        assert self.d_model % self.n_heads == 0
        assert self.head_dim % 2 == 0
        assert self.vocab_size > 0
        assert self.context_length > 0
        assert self.n_layers > 0
        assert self.d_ff > 0
        assert 0 <= self.dropout < 1
