"""ONNX export and an ONNX Runtime runner.

Exported graphs take ``images`` (B, 3, S, S) in [0, 1] and return ``predictions``
(B, N, 4 + C): decoded xyxy boxes followed by class probabilities. NMS is not part of the
graph; apply ``cvlytics.models.postprocess`` to the output.
"""

from __future__ import annotations

import copy
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cvlytics.config import ExportConfig
from cvlytics.models.detector import Detector
from cvlytics.models.postprocess import flatten_outputs

INPUT_NAME, OUTPUT_NAME = "images", "predictions"


class ExportWrapper(nn.Module):
    """Gives the detector a single-tensor output suitable for inference runtimes."""

    def __init__(self, model: Detector) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return flatten_outputs(self.model(images))


class OnnxRunner:
    """Run an exported model with ONNX Runtime on CPU."""

    def __init__(self, path: str | Path, providers: list[str] | None = None) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(
            str(path), providers=providers or ["CPUExecutionProvider"]
        )

    def __call__(self, images: np.ndarray) -> np.ndarray:
        feed = {INPUT_NAME: np.ascontiguousarray(images, dtype=np.float32)}
        return self.session.run([OUTPUT_NAME], feed)[0]


def export_onnx(model: Detector, path: str | Path, cfg: ExportConfig | None = None) -> Path:
    """Export ``model`` to ``path``, validate the graph and optionally check output parity."""
    import onnx

    cfg = cfg or ExportConfig()
    path = Path(path).with_suffix(".onnx")
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = ExportWrapper(copy.deepcopy(model).cpu().float()).eval()
    dummy = torch.zeros(cfg.batch_size, 3, cfg.img_size, cfg.img_size)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(path),
            input_names=[INPUT_NAME],
            output_names=[OUTPUT_NAME],
            opset_version=cfg.opset,
            dynamic_axes=(
                {INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}} if cfg.dynamic_batch else None
            ),
            dynamo=False,
        )
    onnx.checker.check_model(onnx.load(str(path)))
    if cfg.verify:
        verify_onnx(wrapper, path, cfg)
    return path


def verify_onnx(
    wrapper: nn.Module, path: Path, cfg: ExportConfig, rtol: float = 1e-3, atol: float = 1e-2
) -> float:
    """Compare ONNX Runtime with PyTorch on random input. Returns the largest absolute error."""
    runner = OnnxRunner(path)
    batch_sizes = {cfg.batch_size, cfg.batch_size + 1} if cfg.dynamic_batch else {cfg.batch_size}
    worst = 0.0
    generator = torch.Generator().manual_seed(0)
    for batch_size in sorted(batch_sizes):
        images = torch.rand(batch_size, 3, cfg.img_size, cfg.img_size, generator=generator)
        with torch.no_grad():
            expected = wrapper(images).numpy()
        actual = runner(images.numpy())
        if actual.shape != expected.shape:
            raise RuntimeError(f"ONNX output shape {actual.shape} != PyTorch {expected.shape}")
        if not np.allclose(actual, expected, rtol=rtol, atol=atol):
            raise RuntimeError(
                f"ONNX output differs from PyTorch by up to {np.abs(actual - expected).max():.4g}"
            )
        worst = max(worst, float(np.abs(actual - expected).max()))
    return worst
