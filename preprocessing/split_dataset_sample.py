"""Short public sample for deterministic dataset splitting."""

from __future__ import annotations

import random


def split_by_video(records, train_ratio=0.8, val_ratio=0.1, seed=42):
    video_ids = sorted({item["video_id"] for item in records})
    rng = random.Random(seed)
    rng.shuffle(video_ids)

    train_end = int(len(video_ids) * train_ratio)
    val_end = train_end + int(len(video_ids) * val_ratio)
    split_map = {
        **{video_id: "train" for video_id in video_ids[:train_end]},
        **{video_id: "val" for video_id in video_ids[train_end:val_end]},
        **{video_id: "test" for video_id in video_ids[val_end:]},
    }

    return [{**item, "split": split_map[item["video_id"]]} for item in records]
