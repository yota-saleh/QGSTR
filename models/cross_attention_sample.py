"""Minimal public sample of cross-attention blocks used by QGSTR.

The complete implementation used in the experiments is not public. This sample
only documents the high-level interface and tensor flow.
"""

from __future__ import annotations

import torch
from torch import nn


class CrossAttentionBlock(nn.Module):
    """Applies multi-head attention from query tokens to context tokens."""

    def __init__(self, hidden_size: int = 768, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(hidden_size)
        self.norm_kv = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size),
        )

    def forward(self, query_tokens: torch.Tensor, context_tokens: torch.Tensor):
        query = self.norm_q(query_tokens)
        context = self.norm_kv(context_tokens)
        attended, attention_weights = self.attn(query, context, context)
        hidden = query_tokens + attended
        hidden = hidden + self.ffn(hidden)
        return hidden, attention_weights
