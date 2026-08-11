"""Short public inference sample."""

from __future__ import annotations

import torch


@torch.no_grad()
def predict_answer(model, encoded_sample, id_to_answer, device):
    model.eval()
    logits, routing_weights = model(
        encoded_sample["segment_tokens"].unsqueeze(0).to(device),
        encoded_sample["question_tokens"].unsqueeze(0).to(device),
        encoded_sample["context_tokens"].unsqueeze(0).to(device),
    )
    answer_id = int(logits.argmax(dim=-1).item())
    return {
        "answer": id_to_answer[answer_id],
        "routing_weights": routing_weights.squeeze(0).cpu().tolist(),
    }
