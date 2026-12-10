"""Dataset sanity check for YOLO-format data: finds label and image problems before training."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from cvlytics.config import DataConfig
from cvlytics.datasets.yolo import label_path_for, list_images, parse_label_file

COORD_TOLERANCE = 1e-3


@dataclass(frozen=True)
class Issue:
    severity: Literal["error", "warning"]
    kind: str
    path: Path
    detail: str = ""

    def __str__(self) -> str:
        suffix = f": {self.detail}" if self.detail else ""
        return f"[{self.severity}] {self.kind} {self.path}{suffix}"


@dataclass
class SanityReport:
    split: str
    num_images: int = 0
    num_label_files: int = 0
    num_boxes: int = 0
    class_counts: Counter = field(default_factory=Counter)
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def kinds(self) -> Counter:
        return Counter(i.kind for i in self.issues)

    def summary(self, names: list[str] | None = None, max_issues: int = 20) -> str:
        lines = [
            f"split '{self.split}': {self.num_images} images, {self.num_label_files} label files, "
            f"{self.num_boxes} boxes, {len(self.errors)} errors, {len(self.warnings)} warnings"
        ]
        for cls in sorted(self.class_counts):
            name = names[cls] if names and 0 <= cls < len(names) else "?"
            lines.append(f"  class {cls} ({name}): {self.class_counts[cls]} boxes")
        lines.extend(f"  {issue}" for issue in self.issues[:max_issues])
        if len(self.issues) > max_issues:
            lines.append(f"  ... {len(self.issues) - max_issues} more issues")
        return "\n".join(lines)


def _check_image(path: Path) -> str | None:
    try:
        with Image.open(path) as handle:
            handle.verify()
    except Exception as exc:  # PIL raises no common base exception
        return str(exc)
    return None


def check_dataset(
    cfg: DataConfig, split: Literal["train", "val"] = "train", verify_images: bool = True
) -> SanityReport:
    """Verify image readability, label syntax, class ids and box coordinates of one split."""
    if cfg.format != "yolo":
        raise ValueError("check_dataset supports YOLO-format datasets only")
    report = SanityReport(split=split)
    image_dir = cfg.root / (cfg.train if split == "train" else cfg.val)
    images = list_images(image_dir)
    report.num_images = len(images)

    def add(severity: Literal["error", "warning"], kind: str, path: Path, detail: str = "") -> None:
        report.issues.append(Issue(severity, kind, path, detail))

    expected_labels: set[Path] = set()
    for image_path in images:
        if verify_images and (reason := _check_image(image_path)):
            add("error", "unreadable_image", image_path, reason)
        label_path = label_path_for(image_path)
        expected_labels.add(label_path)
        if not label_path.is_file():
            add("warning", "missing_label", image_path, "treated as a background image")
            continue

        report.num_label_files += 1
        classes, boxes, problems = parse_label_file(label_path)
        for problem in problems:
            add("error", "malformed_row", label_path, problem)
        report.num_boxes += len(classes)
        report.class_counts.update(classes.tolist())

        for row, (cls, (cx, cy, w, h)) in enumerate(zip(classes.tolist(), boxes.tolist()), start=1):
            where = f"box {row}"
            if not 0 <= cls < cfg.num_classes:
                add("error", "class_out_of_range", label_path,
                    f"{where}: class {cls} not in [0, {cfg.num_classes})")
            if w <= 0 or h <= 0:
                add("error", "zero_area_box", label_path, f"{where}: w={w:g} h={h:g}")
                continue
            if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
                add("error", "coords_not_normalized", label_path,
                    f"{where}: values must be in [0, 1], got {cx:g} {cy:g} {w:g} {h:g}")
            elif (
                cx - w / 2 < -COORD_TOLERANCE
                or cy - h / 2 < -COORD_TOLERANCE
                or cx + w / 2 > 1 + COORD_TOLERANCE
                or cy + h / 2 > 1 + COORD_TOLERANCE
            ):
                add("warning", "box_exceeds_image", label_path, f"{where}: will be clipped")

        if len(classes) > 1:
            rows = np.concatenate([classes[:, None].astype(np.float32), boxes], axis=1)
            duplicates = len(rows) - len(np.unique(rows.round(6), axis=0))
            if duplicates:
                add("warning", "duplicate_boxes", label_path, f"{duplicates} duplicate rows")

    label_dir = label_path_for(image_dir / "_").parent
    if label_dir.is_dir():
        for label_path in sorted(label_dir.rglob("*.txt")):
            if label_path not in expected_labels:
                add("warning", "orphan_label", label_path, "no matching image")
    return report
