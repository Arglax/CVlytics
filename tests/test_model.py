from __future__ import annotations

import pytest
import torch

from conftest import IMG_SIZE, NUM_CLASSES
from cvlytics import ModelConfig, PredictConfig
from cvlytics.models import (
    DetectionLoss,
    flatten_outputs,
    postprocess,
    task_aligned_assign,
)

NUM_POINTS = sum((IMG_SIZE // s) ** 2 for s in (8, 16, 32))


def test_forward_shapes(detector):
    outputs = detector(torch.rand(2, 3, IMG_SIZE, IMG_SIZE))
    assert outputs["cls_logits"].shape == (2, NUM_POINTS, NUM_CLASSES)
    assert outputs["boxes"].shape == (2, NUM_POINTS, 4)
    assert outputs["points"].shape == (NUM_POINTS, 2)
    assert outputs["strides"].shape == (NUM_POINTS,)
    boxes = outputs["boxes"]
    assert (boxes[..., 2] > boxes[..., 0]).all() and (boxes[..., 3] > boxes[..., 1]).all()
    assert flatten_outputs(outputs).shape == (2, NUM_POINTS, 4 + NUM_CLASSES)


def test_nano_is_small(detector):
    assert detector.num_parameters() < 4_000_000


def test_presets_and_validation():
    assert ModelConfig.preset("small", 2).width == 0.5
    with pytest.raises(ValueError):
        ModelConfig.preset("huge", 2)


def test_assigner_picks_anchors_inside_ground_truth(detector):
    outputs = detector(torch.rand(1, 3, IMG_SIZE, IMG_SIZE))
    gt_boxes = torch.tensor([[16.0, 16.0, 80.0, 80.0], [70.0, 70.0, 120.0, 120.0]])
    gt_labels = torch.tensor([0, 2])
    positive, gt_index, quality = task_aligned_assign(
        outputs["cls_logits"][0].sigmoid(), outputs["boxes"][0], outputs["points"],
        gt_boxes, gt_labels, topk=10,
    )
    assert 0 < positive.sum() <= 20
    assert set(gt_index[positive].tolist()) == {0, 1}
    points, assigned = outputs["points"][positive], gt_boxes[gt_index[positive]]
    assert ((points > assigned[:, :2]) & (points < assigned[:, 2:])).all()
    assert (quality[positive] > 0).all() and (quality <= 1).all()
    assert (quality[~positive] == 0).all()


def test_loss_is_finite_and_differentiable(detector):
    outputs = detector(torch.rand(2, 3, IMG_SIZE, IMG_SIZE))
    targets = torch.tensor([[0, 1, 20.0, 20.0, 90.0, 100.0], [1, 0, 40.0, 30.0, 110.0, 90.0]])
    loss, parts = DetectionLoss(NUM_CLASSES)(outputs, targets)
    assert torch.isfinite(loss) and loss > 0
    assert set(parts) == {"loss", "box_loss", "cls_loss"} and parts["box_loss"] > 0
    loss.backward()
    grads = [p.grad for p in detector.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_loss_handles_images_without_objects(detector):
    outputs = detector(torch.rand(2, 3, IMG_SIZE, IMG_SIZE))
    loss, parts = DetectionLoss(NUM_CLASSES)(outputs, torch.zeros((0, 6)))
    assert torch.isfinite(loss) and parts["box_loss"] == 0.0
    loss.backward()


def test_postprocess_suppresses_duplicates():
    prediction = torch.zeros(1, 4, 4 + NUM_CLASSES)
    prediction[0, :, :4] = torch.tensor(
        [[10, 10, 50, 50], [11, 11, 51, 51], [80, 80, 120, 120], [0, 0, 5, 5]]
    )
    prediction[0, 0, 4] = 0.9
    prediction[0, 1, 4] = 0.8  # suppressed by box 0
    prediction[0, 2, 5] = 0.7
    prediction[0, 3, 6] = 0.1
    result = postprocess(prediction, PredictConfig(conf_threshold=0.25, iou_threshold=0.5))[0]
    assert result["labels"].tolist() == [0, 1]
    assert result["scores"].tolist() == pytest.approx([0.9, 0.7])
