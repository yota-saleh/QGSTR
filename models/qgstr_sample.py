"""Compact public QGSTR model skeleton.

This sample shows how video, question, context, cross-attention, sparse routing,
and classification fit together. It is intentionally incomplete and omits the
private experiment-specific encoders, data loading, losses, and training logic.
"""

from __future__ import annotations

import torch
from torch import nn

from .cross_attention_sample import CrossAttentionBlock
from .router_sample import QuestionGuidedSparseRouter


class QGSTRSample(nn.Module):
    """Question-Guided Sparse Temporal Routing classifier skeleton."""

    def __init__(self, hidden_size: int = 768, num_answers: int = 1000, top_k: int = 2):
        super().__init__()
        self.question_to_video = CrossAttentionBlock(hidden_size)
        self.video_to_question = CrossAttentionBlock(hidden_size)
        self.router = QuestionGuidedSparseRouter(hidden_size, top_k=top_k)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, num_answers),
        )

    def forward(
        self,
        segment_tokens: torch.Tensor,
        question_tokens: torch.Tensor,
        context_tokens: torch.Tensor,
    ):
        """Return answer logits and sparse routing weights."""
        question_cls = question_tokens[:, 0]
        context_cls = context_tokens[:, 0]

        grounded_question, _ = self.question_to_video(question_tokens, segment_tokens)
        refined_segments, _ = self.video_to_question(segment_tokens, grounded_question)
        routed_video, routing_weights = self.router(refined_segments, question_cls)

        fused = torch.cat([routed_video, question_cls, context_cls], dim=-1)
        logits = self.classifier(fused)
        return logits, routing_weights
