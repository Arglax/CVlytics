"""Per-class AP and export parity diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import NUM_CLASSES
from cvlytics.engine import CocoEvaluator, per_class_table

NAMES = ["person", "dog", "cat"]


def test_per_class_ap_is_reported_for_classes_with_ground_truth():
    evaluator = CocoEvaluator(NUM_CLASSES)
    gt = np.array([[10, 10, 60, 60], [70, 20, 120, 90]], dtype=np.float32)
    labels = np.array([0, 2])
    # Class 0 is found exactly, class 2 is predicted with a poorly placed box.
    det = np.array([[10, 10, 60, 60], [95, 55, 128, 128]], dtype=np.float32)
    for image_id in range(3):
        evaluator.add_image(image_id, 128, 128, gt, labels, det, np.array([0.9, 0.8]), labels)
    metrics = evaluator.compute(per_class=True)
    assert metrics["ap50/0"] == pytest.approx(1.0) and metrics["ap50_95/0"] == pytest.approx(1.0)
    assert metrics["ap50/2"] == pytest.approx(0.0)
    assert "ap50/1" not in metrics
    assert metrics["map50"] == pytest.approx(0.5)
    assert set(evaluator.compute()) == {"map50_95", "map50"}

    table = per_class_table(metrics, NAMES)
    assert "person" in table and "1.0000" in table
    assert table.splitlines()[2].split()[1] == "-"  # dog has no ground truth
    assert table.splitlines()[-1].startswith("all")


def test_export_parity_and_latency(detector):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from cvlytics.export import parity_table, verify_export_parity
    from cvlytics.export.parity import random_batch

    runtimes = ["onnx"]
    try:
        import openvino  # noqa: F401

        runtimes.append("openvino")
    except ImportError:
        pass
    results = verify_export_parity(detector, random_batch(2, 64), runtimes=runtimes, runs=2,
                                   warmup=1)
    assert set(results) == {"pytorch", *runtimes}
    assert results["pytorch"]["max_score_delta"] == 0.0
    for name in runtimes:
        assert results[name]["max_box_delta"] < 1e-1
        assert results[name]["max_score_delta"] < 1e-2
        assert results[name]["latency_ms"] > 0 and results[name]["fps"] > 0
    assert "onnx" in parity_table(results)
    with pytest.raises(ValueError):
        verify_export_parity(detector, random_batch(1, 64), runtimes=["tensorrt"])
