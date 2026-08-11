"""Short public sample for answer vocabulary construction."""

from __future__ import annotations

from collections import Counter


def build_answer_vocab(train_records, min_count=1, max_answers=None):
    counts = Counter(item["answer"].strip().lower() for item in train_records)
    answers = [answer for answer, count in counts.most_common() if count >= min_count]
    if max_answers is not None:
        answers = answers[:max_answers]

    answer_to_id = {answer: idx for idx, answer in enumerate(answers)}
    id_to_answer = {idx: answer for answer, idx in answer_to_id.items()}
    return answer_to_id, id_to_answer
