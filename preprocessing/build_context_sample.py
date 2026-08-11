"""Short public sample for building question context.

The private preprocessing code handles dataset-specific details. This example
only shows the idea used by the experiments: provide each question with a small
text context from other questions/descriptions of the same video.
"""

from __future__ import annotations


def build_video_context(records, max_questions=5, max_chars=400):
    by_video = {}
    for item in records:
        by_video.setdefault(item["video_id"], []).append(item)

    enriched = []
    for item in records:
        neighbors = [
            other["question"]
            for other in by_video[item["video_id"]]
            if other["question_id"] != item["question_id"]
        ]
        context = " ".join(neighbors[:max_questions])[:max_chars]
        enriched.append({**item, "context": context})

    return enriched
