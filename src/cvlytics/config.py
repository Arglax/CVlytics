"""Configuration models for data, model, training, inference and export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

STRIDES: tuple[int, int, int] = (8, 16, 32)
MAX_STRIDE = max(STRIDES)


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


def _check_img_size(size: int) -> int:
    if size % MAX_STRIDE != 0:
        raise ValueError(f"img_size must be a multiple of {MAX_STRIDE}, got {size}")
    return size


class DataConfig(_Config):
    """Where the data lives and how it is loaded and augmented."""

    root: Path
    names: list[str]
    format: Literal["yolo", "coco"] = "yolo"
    train: str = "images/train"
    val: str = "images/val"
    train_annotations: str | None = None  # COCO json, relative to root
    val_annotations: str | None = None

    img_size: int = Field(640, gt=0)
    batch_size: int = Field(16, gt=0)
    workers: int = Field(0, ge=0)

    augment: bool = True
    hflip: float = Field(0.5, ge=0, le=1)
    hsv: tuple[float, float, float] = (0.015, 0.7, 0.4)
    scale: tuple[float, float] = (0.5, 1.5)
    translate: float = Field(0.1, ge=0, le=0.5)
    # Probability of building a training sample as a 2x2 mosaic of four images.
    mosaic: float = Field(1.0, ge=0, le=1)
    # Probability of blending a training sample with a second one (MixUp).
    mixup: float = Field(0.0, ge=0, le=1)

    _img_size = field_validator("img_size")(_check_img_size)

    @property
    def num_classes(self) -> int:
        return len(self.names)

    @classmethod
    def from_file(cls, path: str | Path, **overrides: Any) -> DataConfig:
        """Load a JSON/YAML file. Understands the common YOLO ``data.yaml`` keys."""
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        raw: dict[str, Any] = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
        if "path" in raw:
            raw["root"] = raw.pop("path")
        raw.pop("nc", None)
        raw.pop("test", None)
        if isinstance(raw.get("names"), dict):
            raw["names"] = [raw["names"][k] for k in sorted(raw["names"], key=int)]
        root = Path(raw.get("root", "."))
        raw["root"] = root if root.is_absolute() else (path.parent / root).resolve()
        raw.update(overrides)
        return cls.model_validate(raw)


class ModelConfig(_Config):
    """Architecture of the reference detector."""

    num_classes: int = Field(gt=0)
    width: float = Field(0.25, gt=0)
    depth: float = Field(0.34, gt=0)

    @classmethod
    def preset(cls, name: str, num_classes: int) -> ModelConfig:
        if name not in MODEL_PRESETS:
            raise ValueError(f"unknown preset {name!r}; choose from {sorted(MODEL_PRESETS)}")
        width, depth = MODEL_PRESETS[name]
        return cls(num_classes=num_classes, width=width, depth=depth)


MODEL_PRESETS: dict[str, tuple[float, float]] = {
    "nano": (0.25, 0.34),
    "small": (0.50, 0.34),
    "medium": (0.75, 0.67),
    "large": (1.00, 1.00),
}


class LossConfig(_Config):
    # Defaults match TrainConfig.box_loss_weight / cls_loss_weight. CIoU loss sits near 0.15
    # late in training while BCE sits near 1.5, so the box term needs a large weight to
    # carry a fair share of the gradient.
    box_weight: float = Field(7.5, ge=0)
    cls_weight: float = Field(0.5, ge=0)
    topk: int = Field(10, gt=0)
    alpha: float = 0.5  # exponent of the class score in the alignment metric
    beta: float = 6.0  # exponent of the IoU in the alignment metric


class PredictConfig(_Config):
    conf_threshold: float = Field(0.25, ge=0, le=1)
    iou_threshold: float = Field(0.6, ge=0, le=1)
    max_detections: int = Field(300, gt=0)
    pre_nms_topk: int = Field(1000, gt=0)
    # Keep every (anchor, class) pair above the threshold instead of only the top class, so
    # an anchor inside a nested object can report both classes.
    multi_label: bool = False


class TrainConfig(_Config):
    epochs: int = Field(100, gt=0)
    device: str = "auto"  # "auto", "cpu", "cuda", "cuda:0", ...
    amp: bool = True  # only takes effect on CUDA
    seed: int = 0

    optimizer: Literal["sgd", "adamw"] = "sgd"
    lr: float = Field(0.01, gt=0)
    final_lr_ratio: float = Field(0.01, gt=0, le=1)
    momentum: float = 0.9
    weight_decay: float = 5e-4
    warmup_steps: int = Field(500, ge=0)
    grad_clip: float = Field(10.0, gt=0)

    # Validation, best.pt and last.pt use the EMA weights. ``ema`` is accepted as an alias.
    use_ema: bool = Field(True, validation_alias=AliasChoices("use_ema", "ema"))
    ema_decay: float = Field(0.9999, gt=0, lt=1)

    # Loss weights, used when no explicit LossConfig is passed to the trainer.
    box_loss_weight: float = Field(7.5, ge=0)
    cls_loss_weight: float = Field(0.5, ge=0)

    # Mosaic and MixUp are switched off for this many final epochs.
    close_mosaic_epochs: int = Field(10, ge=0)

    @property
    def ema(self) -> bool:
        """Backward-compatible name for ``use_ema``."""
        return self.use_ema

    val_interval: int = Field(1, gt=0)
    log_interval: int = Field(20, gt=0)
    out_dir: Path = Path("runs/train")
    resume: Path | None = None  # a last.pt written by a previous run of the same config


class ExportConfig(_Config):
    format: Literal["onnx", "openvino"] = "onnx"
    img_size: int = Field(640, gt=0)
    batch_size: int = Field(1, gt=0)
    dynamic_batch: bool = False
    opset: int = 17
    verify: bool = True  # compare ONNX Runtime output against PyTorch
    openvino_fp16: bool = False

    _img_size = field_validator("img_size")(_check_img_size)
