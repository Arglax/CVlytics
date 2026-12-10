"""YOLO-format loader: ``images/<split>/x.jpg`` pairs with ``labels/<split>/x.txt``.

Each label row is ``class cx cy w h`` with coordinates normalized to [0, 1].
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cvlytics.datasets.base import Record
from cvlytics.utils.boxes import xywhn_to_xyxyn

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"image directory not found: {directory}")
    return sorted(p for p in directory.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def label_path_for(image_path: Path) -> Path:
    """Swap the last ``images`` path component for ``labels`` and the suffix for ``.txt``."""
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    else:
        raise ValueError(f"no 'images' directory in path: {image_path}")
    return Path(*parts).with_suffix(".txt")


def parse_label_file(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Parse one label file without judging value ranges.

    Returns classes (N,), normalized xywh boxes (N, 4) and a list of problems for rows
    that could not be parsed at all.
    """
    classes: list[int] = []
    boxes: list[list[float]] = []
    problems: list[str] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            problems.append(f"line {line_no}: expected 5 values, found {len(fields)}")
            continue
        try:
            values = [float(v) for v in fields]
        except ValueError:
            problems.append(f"line {line_no}: non-numeric value")
            continue
        if not np.all(np.isfinite(values)) or values[0] != int(values[0]):
            problems.append(f"line {line_no}: class id must be a finite integer")
            continue
        classes.append(int(values[0]))
        boxes.append(values[1:])
    return (
        np.array(classes, dtype=np.int64),
        np.array(boxes, dtype=np.float32).reshape(-1, 4),
        problems,
    )


def load_yolo_records(root: Path, images_subdir: str, num_classes: int) -> list[Record]:
    """Build records, silently dropping invalid rows. Run ``check_dataset`` to see them."""
    records = []
    for image_path in list_images(Path(root) / images_subdir):
        label_path = label_path_for(image_path)
        if label_path.is_file():
            classes, xywh, _ = parse_label_file(label_path)
        else:
            classes, xywh = np.zeros(0, dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
        boxes = xywhn_to_xyxyn(xywh).clip(0.0, 1.0)
        valid = (
            (classes >= 0)
            & (classes < num_classes)
            & (boxes[:, 2] > boxes[:, 0])
            & (boxes[:, 3] > boxes[:, 1])
        )
        records.append(Record(image_path, classes[valid], boxes[valid]))
    return records
