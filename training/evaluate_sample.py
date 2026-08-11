"""Short public evaluation sample for top-k video-QA accuracy."""

from __future__ import annotations

import torch


@torch.no_grad()
def evaluate_topk(model, dataloader, device, top_k=(1, 3)):
    model.eval()
    correct = {k: 0 for k in top_k}
    total = 0

    for batch in dataloader:
        logits, _ = model(
            batch["segment_tokens"].to(device),
            batch["question_tokens"].to(device),
            batch["context_tokens"].to(device),
        )
        labels = batch["answer_id"].to(device)
        predictions = logits.topk(max(top_k), dim=-1).indices

        for k in top_k:
            correct[k] += predictions[:, :k].eq(labels.unsqueeze(1)).any(dim=1).sum().item()
        total += labels.numel()

    return {f"top{k}": correct[k] / max(total, 1) for k in top_k}
