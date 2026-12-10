"""Format-independent detection dataset. Format loaders only produce ``Record`` lists."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from cvlytics.datasets.transforms import Transform


@dataclass(frozen=True)
class Record:
    image_path: Path
    classes: np.ndarray  # (N,) int64
    boxes: np.ndarray  # (N, 4) float32, normalized xyxy


class DetectionDataset(Dataset):
    """Yields dicts with ``image`` (3, S, S) in [0, 1] and pixel xyxy ``boxes`` on that image."""

    def __init__(self, records: list[Record], transform: Transform) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        with Image.open(record.image_path) as handle:
            image = np.asarray(handle.convert("RGB"))
        h, w = image.shape[:2]
        boxes = record.boxes * np.array([w, h, w, h], dtype=np.float32)
        image, boxes, classes = self.transform(image, boxes, record.classes.copy())
        # copy: the buffer may be read-only (PIL) or negatively strided (flip)
        tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        return {
            "image": tensor,
            "boxes": torch.from_numpy(np.ascontiguousarray(boxes, dtype=np.float32)).reshape(-1, 4),
            "labels": torch.from_numpy(np.ascontiguousarray(classes, dtype=np.int64)),
            "image_id": index,
            "path": str(record.image_path),
        }


def collate_fn(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack images; flatten targets to (M, 6) rows of [batch_index, class, x1, y1, x2, y2]."""
    targets = []
    for i, sample in enumerate(samples):
        n = len(sample["labels"])
        rows = torch.zeros((n, 6), dtype=torch.float32)
        rows[:, 0] = i
        rows[:, 1] = sample["labels"].float()
        rows[:, 2:] = sample["boxes"]
        targets.append(rows)
    return {
        "images": torch.stack([s["image"] for s in samples]),
        "targets": torch.cat(targets) if targets else torch.zeros((0, 6)),
        "image_ids": [s["image_id"] for s in samples],
        "paths": [s["path"] for s in samples],
    }
