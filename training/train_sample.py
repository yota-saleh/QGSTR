"""Short public training-loop sample.

This is not the full experiment code. It demonstrates the expected training
shape for QGSTR-style models without exposing private data or implementation
details.
"""

from __future__ import annotations

import torch
from torch import nn


def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0

    for batch in dataloader:
        segment_tokens = batch["segment_tokens"].to(device)
        question_tokens = batch["question_tokens"].to(device)
        context_tokens = batch["context_tokens"].to(device)
        labels = batch["answer_id"].to(device)

        logits, routing_weights = model(segment_tokens, question_tokens, context_tokens)
        loss = criterion(logits, labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(dataloader), 1)
