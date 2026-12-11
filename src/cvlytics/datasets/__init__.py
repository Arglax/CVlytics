from __future__ import annotations

from typing import Literal

from torch.utils.data import DataLoader

from cvlytics.config import DataConfig
from cvlytics.datasets.base import DetectionDataset, Record, collate_fn
from cvlytics.datasets.coco import load_coco_records
from cvlytics.datasets.sanity import Issue, SanityReport, check_dataset
from cvlytics.datasets.transforms import build_transforms, letterbox
from cvlytics.datasets.yolo import load_yolo_records, parse_label_file

Split = Literal["train", "val"]


def build_dataset(cfg: DataConfig, split: Split, seed: int | None = None) -> DetectionDataset:
    train = split == "train"
    images_subdir = cfg.train if train else cfg.val
    if cfg.format == "yolo":
        records = load_yolo_records(cfg.root, images_subdir, cfg.num_classes)
    else:
        annotations = cfg.train_annotations if train else cfg.val_annotations
        if annotations is None:
            raise ValueError(f"DataConfig.{split}_annotations is required for COCO format")
        records, _ = load_coco_records(cfg.root / annotations, cfg.root / images_subdir)
    if not records:
        raise ValueError(f"no images found for split '{split}' in {cfg.root / images_subdir}")
    transform = build_transforms(cfg, augment=train and cfg.augment, seed=seed)
    if not (train and cfg.augment):
        return DetectionDataset(records, transform)
    return DetectionDataset(
        records, transform, mosaic=cfg.mosaic, mixup=cfg.mixup, img_size=cfg.img_size,
        seed=None if seed is None else seed + 1,
    )


def build_loader(cfg: DataConfig, split: Split, seed: int | None = None) -> DataLoader:
    return DataLoader(
        build_dataset(cfg, split, seed),
        batch_size=cfg.batch_size,
        shuffle=split == "train",
        num_workers=cfg.workers,
        collate_fn=collate_fn,
        persistent_workers=cfg.workers > 0,
        # Forked workers inherit the other loader's live iterator and fail tearing it down.
        multiprocessing_context="spawn" if cfg.workers > 0 else None,
    )


__all__ = [
    "DetectionDataset",
    "Issue",
    "Record",
    "SanityReport",
    "build_dataset",
    "build_loader",
    "build_transforms",
    "check_dataset",
    "collate_fn",
    "letterbox",
    "load_coco_records",
    "load_yolo_records",
    "parse_label_file",
]
