from __future__ import annotations

import numpy as np
import pytest
import torch

from conftest import IMG_SIZE, NUM_CLASSES
from cvlytics import ExportConfig, Model
from cvlytics.models import flatten_outputs

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from cvlytics.export import OnnxRunner, export_onnx  # noqa: E402

NUM_POINTS = sum((IMG_SIZE // s) ** 2 for s in (8, 16, 32))


def test_onnx_export_matches_pytorch(detector, tmp_path):
    detector.eval()
    path = export_onnx(detector, tmp_path / "model.onnx", ExportConfig(img_size=IMG_SIZE))
    assert path.is_file()
    onnx.checker.check_model(onnx.load(str(path)))

    images = torch.rand(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        expected = flatten_outputs(detector(images)).numpy()
    actual = OnnxRunner(path)(images.numpy())
    assert actual.shape == (1, NUM_POINTS, 4 + NUM_CLASSES)
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-2)


def test_onnx_dynamic_batch(detector, tmp_path):
    cfg = ExportConfig(img_size=IMG_SIZE, dynamic_batch=True)
    runner = OnnxRunner(export_onnx(detector, tmp_path / "dynamic.onnx", cfg))
    for batch_size in (1, 3):
        out = runner(np.random.rand(batch_size, 3, IMG_SIZE, IMG_SIZE).astype(np.float32))
        assert out.shape == (batch_size, NUM_POINTS, 4 + NUM_CLASSES)


def test_model_export_api(tmp_path):
    model = Model.from_preset("nano", [f"c{i}" for i in range(NUM_CLASSES)])
    path = model.export(ExportConfig(img_size=IMG_SIZE), tmp_path / "api_model")
    assert path.suffix == ".onnx" and path.is_file()


def test_openvino_export_and_inference(detector, tmp_path):
    pytest.importorskip("openvino")
    from cvlytics.export import OpenVINORunner, export_openvino

    detector.eval()
    cfg = ExportConfig(format="openvino", img_size=IMG_SIZE)
    xml_path = export_openvino(detector, tmp_path / "model.onnx", cfg)
    assert xml_path.suffix == ".xml" and xml_path.with_suffix(".bin").is_file()

    images = torch.rand(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        expected = flatten_outputs(detector(images)).numpy()
    actual = OpenVINORunner(xml_path, device="CPU")(images.numpy())
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-2)


def test_export_config_rejects_bad_size():
    with pytest.raises(ValueError):
        ExportConfig(img_size=100)
