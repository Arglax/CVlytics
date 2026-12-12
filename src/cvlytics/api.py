"""High-level API: ``Model.train()``, ``.val()``, ``.predict()``, ``.export()``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cvlytics.config import (
    DataConfig,
    ExportConfig,
    LossConfig,
    ModelConfig,
    PredictConfig,
    TrainConfig,
)
from cvlytics.datasets import build_loader, letterbox
from cvlytics.engine.checkpoint import load_checkpoint, read_checkpoint, save_checkpoint
from cvlytics.engine.trainer import Trainer
from cvlytics.engine.validator import validate
from cvlytics.models.detector import Detector
from cvlytics.models.postprocess import flatten_outputs, postprocess
from cvlytics.utils.seed import resolve_device, seed_everything

ImageSource = str | Path | Image.Image | np.ndarray


@dataclass(frozen=True)
class Detections:
    """Detections for one image. Boxes are xyxy in the original image's pixel coordinates."""

    boxes: np.ndarray  # (K, 4) float32
    scores: np.ndarray  # (K,) float32
    labels: np.ndarray  # (K,) int64
    names: list[str]

    def __len__(self) -> int:
        return len(self.scores)

    def class_names(self) -> list[str]:
        return [self.names[i] for i in self.labels.tolist()]


def _load_image(source: ImageSource) -> np.ndarray:
    if isinstance(source, (str, Path)):
        with Image.open(source) as handle:
            return np.asarray(handle.convert("RGB"))
    if isinstance(source, Image.Image):
        return np.asarray(source.convert("RGB"))
    image = np.asarray(source)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("array images must be uint8 RGB with shape (H, W, 3)")
    return image


class Model:
    """A detector together with its class names."""

    def __init__(self, cfg: ModelConfig, names: Sequence[str]) -> None:
        if len(names) != cfg.num_classes:
            raise ValueError(f"{len(names)} names given for {cfg.num_classes} classes")
        self.cfg = cfg
        self.names = list(names)
        self.detector = Detector(cfg)

    @classmethod
    def from_preset(cls, preset: str, names: Sequence[str]) -> Model:
        return cls(ModelConfig.preset(preset, num_classes=len(names)), names)

    @classmethod
    def load(cls, path: str | Path) -> Model:
        detector, names, _ = load_checkpoint(path)
        model = cls.__new__(cls)
        model.cfg, model.names, model.detector = detector.cfg, names, detector
        return model

    @classmethod
    def from_pretrained(cls, path: str | Path, names: Sequence[str]) -> Model:
        """Load weights from a checkpoint into a model with new class ``names``.

        Every layer whose shape matches (backbone, neck, box head, and cls head stems) is
        transferred; layers whose shape differs (the final class projection when the class
        count changes) keep their prior initialization for fine-tuning.
        """
        checkpoint = read_checkpoint(path)
        base_cfg = ModelConfig.model_validate(checkpoint["model_cfg"])
        model = cls(base_cfg.model_copy(update={"num_classes": len(names)}), names)
        target = model.detector.state_dict()
        matched = {
            k: v for k, v in checkpoint["state_dict"].items()
            if k in target and v.shape == target[k].shape
        }
        model.detector.load_state_dict(matched, strict=False)
        return model

    def save(self, path: str | Path) -> Path:
        return save_checkpoint(path, self.detector, self.names)

    def _check_data(self, data: DataConfig) -> None:
        if data.num_classes != self.cfg.num_classes:
            raise ValueError(
                f"dataset has {data.num_classes} classes but the model has {self.cfg.num_classes}"
            )

    def train(
        self,
        data: DataConfig,
        cfg: TrainConfig | None = None,
        loss_cfg: LossConfig | None = None,
        predict_cfg: PredictConfig | None = None,
    ) -> list[dict[str, float]]:
        """Train on ``data`` and keep the final (EMA) weights. Returns the per-epoch history."""
        cfg = cfg or TrainConfig()
        self._check_data(data)
        seed_everything(cfg.seed)
        trainer = Trainer(
            self.detector,
            build_loader(data, "train", seed=cfg.seed),
            build_loader(data, "val"),
            cfg,
            names=self.names,
            loss_cfg=loss_cfg,
            predict_cfg=predict_cfg,
        )
        history = trainer.fit()
        self.detector.load_state_dict(trainer.eval_model.state_dict())
        return history

    def val(
        self,
        data: DataConfig,
        predict_cfg: PredictConfig | None = None,
        device: str = "auto",
        per_class: bool = False,
    ) -> dict[str, float]:
        """COCO mAP on the validation split: ``{"map50_95": ..., "map50": ...}``.

        With ``per_class``, also ``ap50/<k>`` and ``ap50_95/<k>`` per class index; print them
        with ``cvlytics.engine.per_class_table(metrics, model.names)``.
        """
        self._check_data(data)
        target = resolve_device(device)
        return validate(
            self.detector.to(target), build_loader(data, "val"), target, self.cfg.num_classes,
            predict_cfg, per_class=per_class,
        )

    @torch.no_grad()
    def predict(
        self,
        source: ImageSource | Sequence[ImageSource],
        img_size: int = 640,
        cfg: PredictConfig | None = None,
        device: str = "auto",
    ) -> list[Detections]:
        """Detect objects in one image or a sequence of images (paths, PIL images or arrays)."""
        sources = [source] if isinstance(source, (str, Path, Image.Image, np.ndarray)) else source
        target = resolve_device(device)
        detector = self.detector.to(target).eval()

        results = []
        for item in sources:
            image = _load_image(item)
            height, width = image.shape[:2]
            padded, ratio, (dx, dy) = letterbox(image, img_size)
            tensor = torch.from_numpy(padded).permute(2, 0, 1).float().div(255.0)[None].to(target)
            det = postprocess(flatten_outputs(detector(tensor)), cfg)[0]
            boxes = det["boxes"].cpu().numpy()
            boxes = (boxes - np.array([dx, dy, dx, dy], dtype=np.float32)) / ratio
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
            results.append(
                Detections(
                    boxes.astype(np.float32),
                    det["scores"].cpu().numpy(),
                    det["labels"].cpu().numpy(),
                    self.names,
                )
            )
        return results

    def export(self, cfg: ExportConfig | None = None, path: str | Path = "model.onnx") -> Path:
        """Export to ONNX or OpenVINO IR. Returns the path of the ``.onnx`` or ``.xml`` file."""
        from cvlytics.export import export_onnx, export_openvino

        cfg = cfg or ExportConfig()
        exporter = export_openvino if cfg.format == "openvino" else export_onnx
        return exporter(self.detector, path, cfg)
