"""OpenVINO IR export and runner for Intel CPUs and integrated GPUs."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cvlytics.config import ExportConfig
from cvlytics.export.onnx import export_onnx
from cvlytics.models.detector import Detector


def _import_openvino():
    try:
        import openvino
    except ImportError as exc:
        raise ImportError(
            'OpenVINO is not installed. Install it with: pip install "cvlytics[export]"'
        ) from exc
    return openvino


def export_openvino(model: Detector, path: str | Path, cfg: ExportConfig | None = None) -> Path:
    """Export to ONNX, then convert to OpenVINO IR. Returns the path of the ``.xml`` file.

    Pass the IR path you want, e.g. ``out_dir / "model.xml"``. Only the stem matters: the
    intermediate ``model.onnx`` and the ``model.xml`` / ``model.bin`` pair share it, so a
    ``.onnx`` path also works and yields the ``.xml`` next to it.
    """
    ov = _import_openvino()
    cfg = cfg or ExportConfig(format="openvino")
    onnx_path = export_onnx(model, path, cfg)
    xml_path = onnx_path.with_suffix(".xml")
    ir_model = ov.convert_model(str(onnx_path))
    ov.save_model(ir_model, str(xml_path), compress_to_fp16=cfg.openvino_fp16)
    return xml_path


class OpenVINORunner:
    """Run an IR (``.xml``) or ONNX model. ``device`` is "CPU", "GPU" (iGPU) or "AUTO"."""

    def __init__(self, path: str | Path, device: str = "AUTO") -> None:
        ov = _import_openvino()
        self.core = ov.Core()
        self.compiled = self.core.compile_model(str(path), device)
        self.output = self.compiled.output(0)

    @property
    def available_devices(self) -> list[str]:
        return list(self.core.available_devices)

    def __call__(self, images: np.ndarray) -> np.ndarray:
        return self.compiled(np.ascontiguousarray(images, dtype=np.float32))[self.output]
