"""Synthetic detection data: colored rectangles on a noise background."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from cvlytics.config import DataConfig

_COLORS = np.array(
    [[220, 40, 40], [40, 200, 60], [50, 80, 230], [230, 210, 40], [200, 60, 210], [40, 210, 210]],
    dtype=np.uint8,
)


def synthetic_sample(
    img_size: int, num_classes: int, rng: np.random.Generator, max_boxes: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (image HWC uint8, classes (N,), normalized xywh boxes (N, 4))."""
    if num_classes > len(_COLORS):
        raise ValueError(f"at most {len(_COLORS)} synthetic classes are supported")
    image = rng.integers(90, 130, size=(img_size, img_size, 3), dtype=np.uint8)
    classes, boxes = [], []
    for _ in range(int(rng.integers(1, max_boxes + 1))):
        w, h = rng.uniform(0.2, 0.5, size=2)
        cx, cy = rng.uniform(w / 2, 1 - w / 2), rng.uniform(h / 2, 1 - h / 2)
        x1, y1 = int((cx - w / 2) * img_size), int((cy - h / 2) * img_size)
        x2, y2 = int((cx + w / 2) * img_size), int((cy + h / 2) * img_size)
        cls = int(rng.integers(0, num_classes))
        image[y1:y2, x1:x2] = _COLORS[cls]
        classes.append(cls)
        boxes.append(
            [(x1 + x2) / 2 / img_size, (y1 + y2) / 2 / img_size, (x2 - x1) / img_size,
             (y2 - y1) / img_size]
        )
    return image, np.array(classes, dtype=np.int64), np.array(boxes, dtype=np.float32)


def make_synthetic_dataset(
    root: str | Path,
    num_train: int = 8,
    num_val: int = 4,
    img_size: int = 128,
    num_classes: int = 3,
    seed: int = 0,
    **config_overrides,
) -> DataConfig:
    """Write a small YOLO-format dataset to ``root`` and return its DataConfig."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    for split, count in (("train", num_train), ("val", num_val)):
        image_dir, label_dir = root / "images" / split, root / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            image, classes, boxes = synthetic_sample(img_size, num_classes, rng)
            Image.fromarray(image).save(image_dir / f"{i:05d}.png")
            lines = [f"{c} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}"
                     for c, b in zip(classes, boxes)]
            (label_dir / f"{i:05d}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    settings = {"img_size": img_size, "batch_size": 2, "workers": 0}
    settings.update(config_overrides)
    return DataConfig(root=root, names=[f"class{i}" for i in range(num_classes)], **settings)
