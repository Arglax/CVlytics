"""Format-independent detection dataset. Format loaders only produce ``Record`` lists."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from cvlytics.datasets.transforms import Sample, Transform, mixup, mosaic4


@dataclass(frozen=True)
class Record:
    image_path: Path
    classes: np.ndarray  # (N,) int64
    boxes: np.ndarray  # (N, 4) float32, normalized xyxy


class DetectionDataset(Dataset):
    """Yields dicts with ``image`` (3, S, S) in [0, 1] and pixel xyxy ``boxes`` on that image."""

    def __init__(
        self,
        records: list[Record],
        transform: Transform,
        mosaic: float = 0.0,
        mixup: float = 0.0,
        img_size: int = 640,
        seed: int | None = None,
    ) -> None:
        """``mosaic`` and ``mixup`` are probabilities; set them on training datasets only."""
        self.records = records
        self.transform = transform
        self.mosaic, self.mixup, self.img_size = mosaic, mixup, img_size
        self._configured = (mosaic, mixup)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def set_mosaic(self, enabled: bool) -> None:
        """Switch Mosaic and MixUp off (or back to their configured probabilities)."""
        self.mosaic, self.mixup = self._configured if enabled else (0.0, 0.0)

    def _load(self, index: int) -> Sample:
        record = self.records[index]
        with Image.open(record.image_path) as handle:
            image = np.asarray(handle.convert("RGB"))
        h, w = image.shape[:2]
        boxes = record.boxes * np.array([w, h, w, h], dtype=np.float32)
        return image, boxes, record.classes.copy()

    def _augmented(self, index: int) -> Sample:
        if self.mosaic > 0 and self.rng.random() < self.mosaic:
            others = self.rng.integers(0, len(self.records), size=3).tolist()
            tiles = [self._load(i) for i in [index, *others]]
            sample = mosaic4(tiles, self.img_size, self.rng)
        else:
            sample = self._load(index)
        return self.transform(*sample)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        image, boxes, classes = self._augmented(index)
        if self.mixup > 0 and self.rng.random() < self.mixup:
            other = int(self.rng.integers(0, len(self.records)))
            image, boxes, classes = mixup((image, boxes, classes), self._augmented(other),
                                          self.rng)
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
