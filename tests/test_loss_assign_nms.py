"""Loss weighting, nested-box assignment and class-aware NMS."""

from __future__ import annotations

import pytest
import torch

from conftest import IMG_SIZE, NUM_CLASSES
from cvlytics import LossConfig, PredictConfig, TrainConfig
from cvlytics.datasets import build_loader
from cvlytics.engine import Trainer
from cvlytics.models import DetectionLoss, postprocess, task_aligned_assign

PERSON, DOG = 0, 1
PERSON_BOX = [4.0, 4.0, 124.0, 124.0]
DOG_BOX = [40.0, 40.0, 88.0, 88.0]


def _grad_norm(detector, loss: torch.Tensor) -> float:
    detector.zero_grad(set_to_none=True)
    loss.backward()
    return float(torch.cat([p.grad.flatten() for p in detector.parameters()
                            if p.grad is not None]).norm())


def test_default_loss_weights_favor_box_regression(data_cfg, detector, tmp_path):
    cfg = TrainConfig(device="cpu", out_dir=tmp_path)
    assert (cfg.box_loss_weight, cfg.cls_loss_weight) == (7.5, 0.5)
    assert LossConfig().box_weight == 7.5 and LossConfig().cls_weight == 0.5
    trainer = Trainer(detector, build_loader(data_cfg, "train", seed=0), None,
                      cfg.model_copy(update={"box_loss_weight": 5.0, "cls_loss_weight": 1.0}),
                      names=data_cfg.names)
    assert (trainer.criterion.cfg.box_weight, trainer.criterion.cfg.cls_weight) == (5.0, 1.0)


def test_box_gradient_share_grows_with_box_weight(detector):
    """Gradient-norm sanity check on a synthetic batch: weights scale each term linearly."""
    torch.manual_seed(0)
    images = torch.rand(2, 3, IMG_SIZE, IMG_SIZE)
    targets = torch.tensor([[0, 1, 20.0, 20.0, 90.0, 100.0], [1, 0, 40.0, 30.0, 110.0, 90.0]])

    def norm(box: float, cls: float) -> tuple[float, dict[str, float]]:
        loss, parts = DetectionLoss(NUM_CLASSES, LossConfig(box_weight=box, cls_weight=cls))(
            detector(images), targets)
        return _grad_norm(detector, loss), parts

    box_norm, parts = norm(1.0, 0.0)
    cls_norm, _ = norm(0.0, 1.0)
    assert box_norm > 0 and cls_norm > 0
    old_share = 2.0 * box_norm / (2.0 * box_norm + 1.0 * cls_norm)
    new_share = 7.5 * box_norm / (7.5 * box_norm + 0.5 * cls_norm)
    assert new_share > old_share

    # Logged parts stay raw: the box/cls values do not depend on the weights.
    _, weighted = norm(7.5, 0.5)
    assert weighted["box_loss"] == pytest.approx(parts["box_loss"])
    assert weighted["loss"] == pytest.approx(7.5 * parts["box_loss"] + 0.5 * parts["cls_loss"])


def _grid_points() -> torch.Tensor:
    points = []
    for stride in (8, 16, 32):
        n = IMG_SIZE // stride
        ys, xs = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        points.append(torch.stack([xs, ys], dim=-1).reshape(-1, 2).float().add(0.5) * stride)
    return torch.cat(points)


def _assign(pred_box: list[float]):
    points = _grid_points()
    gt_boxes = torch.tensor([PERSON_BOX, DOG_BOX])
    gt_labels = torch.tensor([PERSON, DOG])
    scores = torch.full((len(points), NUM_CLASSES), 0.5)
    boxes = torch.tensor(pred_box).expand(len(points), 4)
    positive, gt_index, quality = task_aligned_assign(scores, boxes, points, gt_boxes, gt_labels)
    return points, gt_boxes, positive, gt_index, quality


def test_nested_ground_truth_keeps_positives_when_predictions_match_the_outer_box():
    # Every prediction copies the person box, so IoU alone hands every anchor to the person.
    points, gt_boxes, positive, gt_index, quality = _assign(PERSON_BOX)
    dog_anchors = positive & (gt_index == DOG)
    assert dog_anchors.any(), "the nested dog box lost all its anchors"
    assert (positive & (gt_index == PERSON)).any()
    inside = (points > gt_boxes[DOG, :2]) & (points < gt_boxes[DOG, 2:])
    assert inside[dog_anchors].all()
    assert (quality[positive] > 0).all()


def test_nested_ties_go_to_the_smaller_ground_truth():
    # Predictions far away overlap neither box: every claim is a tie.
    points, gt_boxes, positive, gt_index, _ = _assign([0.0, 0.0, 1.0, 1.0])
    inside_dog = ((points > gt_boxes[DOG, :2]) & (points < gt_boxes[DOG, 2:])).all(dim=1)
    assert (gt_index[positive & inside_dog] == DOG).all()
    assert (gt_index[positive & ~inside_dog] == PERSON).all()
    assert set(gt_index[positive].tolist()) == {PERSON, DOG}


def test_class_aware_nms_keeps_a_nested_box_of_another_class():
    prediction = torch.zeros(1, 3, 4 + NUM_CLASSES)
    prediction[0, :, :4] = torch.tensor(
        [PERSON_BOX, [10.0, 10.0, 118.0, 118.0], [12.0, 12.0, 120.0, 120.0]]
    )
    prediction[0, 0, 4 + PERSON] = 0.84
    prediction[0, 1, 4 + DOG] = 0.40  # IoU 0.81 with the person box, different class
    prediction[0, 2, 4 + PERSON] = 0.30  # same class, suppressed
    result = postprocess(prediction, PredictConfig(conf_threshold=0.1, iou_threshold=0.6))[0]
    assert sorted(result["labels"].tolist()) == [PERSON, DOG]


def test_multi_label_reports_both_classes_of_one_anchor():
    prediction = torch.zeros(1, 1, 4 + NUM_CLASSES)
    prediction[0, 0, :4] = torch.tensor(DOG_BOX)
    prediction[0, 0, 4 + PERSON], prediction[0, 0, 4 + DOG] = 0.6, 0.3
    single = postprocess(prediction, PredictConfig(conf_threshold=0.1))[0]
    multi = postprocess(prediction, PredictConfig(conf_threshold=0.1, multi_label=True))[0]
    assert single["labels"].tolist() == [PERSON]
    assert multi["labels"].tolist() == [PERSON, DOG]
    assert multi["scores"].tolist() == pytest.approx([0.6, 0.3])
