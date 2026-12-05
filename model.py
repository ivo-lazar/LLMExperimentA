"""Explicit bidirectional Transformer, with optional internal tensor capture."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class Config:
    vocab_size: int = 83
    dim: int = 128
    layers: int = 4
    heads: int = 4
    ff_dim: int = 512
    context: int = 64
    dropout: float = 0.1

class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        if c.dim % c.heads:
            raise ValueError('Embedding dimension must be divisible by head count')
        self.heads, self.width = c.heads, c.dim // c.heads
        self.q = nn.Linear(c.dim, c.dim)
        self.k = nn.Linear(c.dim, c.dim)
        self.v = nn.Linear(c.dim, c.dim)
        self.out = nn.Linear(c.dim, c.dim)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, valid, trace=False, disabled=()):
        b, t, d = x.shape
        def split(z):
            return z.reshape(b, t, self.heads, self.width).transpose(1, 2)
        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.width)
        # Only padding keys are masked. Future tokens remain visible.
        scores = scores.masked_fill(~valid[:, None, None, :], float('-inf'))
        attention = scores.softmax(dim=-1)
        heads = self.dropout(attention) @ v
        if disabled:
            gate = torch.ones(self.heads, device=x.device, dtype=x.dtype)
            gate[list(disabled)] = 0
            heads = heads * gate[None, :, None, None]
        output = self.out(heads.transpose(1, 2).reshape(b, t, d))
        info = dict(q=q, k=k, v=v, attention=attention, head_outputs=heads,
                    attention_output=output) if trace else None
        return output, info

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attention = Attention(c)
        self.norm1, self.norm2 = nn.LayerNorm(c.dim), nn.LayerNorm(c.dim)
        self.ff_in, self.ff_out = nn.Linear(c.dim, c.ff_dim), nn.Linear(c.ff_dim, c.dim)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, valid, trace=False, disabled=(), skip_ffn=False):
        a, info = self.attention(self.norm1(x), valid, trace, disabled)
        mid = x + self.dropout(a)
        hidden = F.gelu(self.ff_in(self.norm2(mid)))
        ffn = self.ff_out(hidden)
        if skip_ffn:
            ffn = torch.zeros_like(ffn)
        result = mid + self.dropout(ffn)
        if trace:
            info.update(residual_input=x, residual_after_attention=mid,
                        ffn_hidden=hidden, ffn_output=ffn, residual_output=result)
        return result, info

class Transformer(nn.Module):
    def __init__(self, config, pad_id=0):
        super().__init__()
        self.config, self.pad_id = config, pad_id
        self.token_embedding = nn.Embedding(config.vocab_size, config.dim)
        self.position_embedding = nn.Embedding(config.context, config.dim)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.dim)
        self.dropout = nn.Dropout(config.dropout)
        self.output_bias = nn.Parameter(torch.zeros(config.vocab_size))
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, ids, trace=False, disabled_heads=None, disabled_ffns=()):
        valid = ids != self.pad_id
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.dropout(self.token_embedding(ids) + self.position_embedding(positions))
        info = {'embedding': x, 'layers': []} if trace else None
        for i, block in enumerate(self.blocks):
            x, layer_info = block(x, valid, trace,
                                  (disabled_heads or {}).get(i, ()), i in disabled_ffns)
            if trace:
                info['layers'].append(layer_info)
        x = self.norm(x)
        # Tie output projection to input embeddings.
        logits = F.linear(x, self.token_embedding.weight, self.output_bias)
        if trace:
            info['final_hidden'] = x
            return logits, info
        return logits
