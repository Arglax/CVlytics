"""Compare PyTorch, ONNX Runtime and OpenVINO outputs and measure CPU latency.

All runtimes receive the same letterboxed batch and are compared on the raw (B, N, 4 + C)
prediction tensor, before NMS, so the deltas isolate numerical differences of the runtimes.
"""

from __future__ import annotations

import copy
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from cvlytics.config import ExportConfig
from cvlytics.models.detector import Detector

Runner = Callable[[np.ndarray], np.ndarray]
RUNTIMES = ("onnx", "openvino")


def load_batch(sources: Sequence[str | Path], img_size: int) -> np.ndarray:
    """Letterbox image files into a (B, 3, S, S) float32 batch in [0, 1]."""
    from PIL import Image

    from cvlytics.datasets.transforms import letterbox

    images = []
    for source in sources:
        with Image.open(source) as handle:
            padded, _, _ = letterbox(np.asarray(handle.convert("RGB")), img_size)
        images.append(padded.transpose(2, 0, 1))
    return np.stack(images).astype(np.float32) / 255.0


def random_batch(num_images: int, img_size: int, seed: int = 0) -> np.ndarray:
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(num_images, 3, img_size, img_size, generator=generator).numpy()


def _time_runner(
    runner: Runner, images: np.ndarray, runs: int, warmup: int
) -> tuple[np.ndarray, float]:
    """Run every image one at a time. Returns the outputs and the mean ms per image."""
    outputs = [runner(images[i : i + 1]) for i in range(len(images))]
    for _ in range(warmup):
        runner(images[:1])
    started = time.perf_counter()
    for r in range(runs):
        runner(images[r % len(images) : r % len(images) + 1])
    return np.concatenate(outputs), (time.perf_counter() - started) * 1000 / max(1, runs)


def verify_export_parity(
    detector: Detector,
    images: np.ndarray | None = None,
    onnx_path: str | Path | None = None,
    openvino_path: str | Path | None = None,
    runtimes: Sequence[str] = RUNTIMES,
    img_size: int = 640,
    runs: int = 20,
    warmup: int = 3,
    threads: int | None = None,
) -> dict[str, dict[str, float]]:
    """Compare exported runtimes against PyTorch on ``images`` and time each one on CPU.

    Args:
        detector: the PyTorch model (``Model.detector``).
        images: (B, 3, S, S) float32 batch; four random images when omitted.
        onnx_path / openvino_path: existing ``.onnx`` / ``.xml`` files. Missing files are
            exported to a temporary directory.
        runtimes: subset of ``("onnx", "openvino")`` to check.
        threads: CPU threads for PyTorch (``torch.set_num_threads``); None leaves it alone.

    Returns:
        ``{runtime: {"latency_ms", "fps", "max_box_delta", "max_score_delta"}}`` with
        ``"pytorch"`` as the reference (its deltas are zero).
    """
    unknown = set(runtimes) - set(RUNTIMES)
    if unknown:
        raise ValueError(f"unknown runtimes {sorted(unknown)}; choose from {RUNTIMES}")
    if images is None:
        images = random_batch(4, img_size)
    img_size = images.shape[-1]
    if threads is not None:
        torch.set_num_threads(threads)

    model = copy.deepcopy(detector).cpu().float().eval()
    from cvlytics.export.onnx import ExportWrapper

    wrapper = ExportWrapper(model).eval()

    def torch_runner(batch: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return wrapper(torch.from_numpy(batch)).numpy()

    results: dict[str, dict[str, float]] = {}
    reference, ms = _time_runner(torch_runner, images, runs, warmup)
    results["pytorch"] = _summary(reference, reference, ms)

    with tempfile.TemporaryDirectory() as workdir:
        cfg = ExportConfig(img_size=img_size, batch_size=1, verify=False)
        if onnx_path is None and runtimes:
            from cvlytics.export.onnx import export_onnx

            onnx_path = export_onnx(model, Path(workdir) / "model.onnx", cfg)
        if "onnx" in runtimes:
            from cvlytics.export.onnx import OnnxRunner

            output, ms = _time_runner(OnnxRunner(onnx_path), images, runs, warmup)
            results["onnx"] = _summary(output, reference, ms)
        if "openvino" in runtimes:
            from cvlytics.export.openvino import OpenVINORunner, _import_openvino

            if openvino_path is None:
                ov = _import_openvino()
                openvino_path = Path(workdir) / "model.xml"
                ov.save_model(ov.convert_model(str(onnx_path)), str(openvino_path),
                              compress_to_fp16=False)
            output, ms = _time_runner(OpenVINORunner(openvino_path, device="CPU"), images,
                                      runs, warmup)
            results["openvino"] = _summary(output, reference, ms)
    return results


def _summary(output: np.ndarray, reference: np.ndarray, latency_ms: float) -> dict[str, float]:
    if output.shape != reference.shape:
        raise RuntimeError(f"output shape {output.shape} != PyTorch {reference.shape}")
    delta = np.abs(output - reference)
    return {
        "latency_ms": float(latency_ms),
        "fps": float(1000.0 / latency_ms) if latency_ms > 0 else float("inf"),
        "max_box_delta": float(delta[..., :4].max()),
        "max_score_delta": float(delta[..., 4:].max()),
    }


def parity_table(results: dict[str, dict[str, float]]) -> str:
    """Format ``verify_export_parity`` results as a text table."""
    lines = [f"{'runtime':<9}  {'ms/img':>8}  {'FPS':>7}  {'max box d':>10}  {'max score d':>11}"]
    for name, row in results.items():
        lines.append(
            f"{name:<9}  {row['latency_ms']:8.2f}  {row['fps']:7.1f}  "
            f"{row['max_box_delta']:10.4g}  {row['max_score_delta']:11.4g}"
        )
    return "\n".join(lines)
