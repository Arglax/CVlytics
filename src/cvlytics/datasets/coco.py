"""COCO-json loader. Category ids are remapped to contiguous indices in id order."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cvlytics.datasets.base import Record


def load_coco_records(annotation_file: Path, image_dir: Path) -> tuple[list[Record], list[str]]:
    """Return records and the class names in index order. Crowd annotations are skipped."""
    data = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
    categories = sorted(data["categories"], key=lambda c: c["id"])
    index_of = {c["id"]: i for i, c in enumerate(categories)}
    names = [c["name"] for c in categories]

    per_image: dict[int, list[tuple[int, list[float]]]] = {}
    for ann in data["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        entry = (index_of[ann["category_id"]], ann["bbox"])
        per_image.setdefault(ann["image_id"], []).append(entry)

    records = []
    for info in sorted(data["images"], key=lambda im: im["id"]):
        w, h = info["width"], info["height"]
        entries = per_image.get(info["id"], [])
        classes = np.array([c for c, _ in entries], dtype=np.int64)
        tlwh = np.array([b for _, b in entries], dtype=np.float32).reshape(-1, 4)
        boxes = np.concatenate([tlwh[:, :2], tlwh[:, :2] + tlwh[:, 2:]], axis=1)
        boxes = (boxes / np.array([w, h, w, h], dtype=np.float32)).clip(0.0, 1.0)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        records.append(Record(Path(image_dir) / info["file_name"], classes[valid], boxes[valid]))
    return records, names
