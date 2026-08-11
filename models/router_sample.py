"""Minimal public sample of the question-guided sparse router.

This file is intentionally a compact illustration, not the full training code.
It shows the main idea: score temporal segment tokens using the question
embedding, keep the most relevant segments, and form a routed video summary.
"""

from __future__ import annotations

import torch
from torch import nn


class QuestionGuidedSparseRouter(nn.Module):
    """Selects a small set of video segments conditioned on the question."""

    def __init__(self, hidden_size: int = 768, top_k: int = 2, temperature: float = 0.7):
        super().__init__()
        self.top_k = top_k
        self.temperature = temperature
        self.scorer = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, segment_tokens: torch.Tensor, question_cls: torch.Tensor):
        """Return routed video token and routing weights.

        Args:
            segment_tokens: Tensor shaped [batch, segments, hidden_size].
            question_cls: Tensor shaped [batch, hidden_size].
        """
        segments = segment_tokens.shape[1]
        question = question_cls.unsqueeze(1).expand(-1, segments, -1)
        scores = self.scorer(torch.cat([segment_tokens, question], dim=-1)).squeeze(-1)
        dense_weights = torch.softmax(scores / self.temperature, dim=-1)

        top_values, top_indices = torch.topk(dense_weights, k=self.top_k, dim=-1)
        sparse_weights = torch.zeros_like(dense_weights).scatter(1, top_indices, top_values)
        sparse_weights = sparse_weights / sparse_weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        routed_token = torch.sum(segment_tokens * sparse_weights.unsqueeze(-1), dim=1)
        return routed_token, sparse_weights
