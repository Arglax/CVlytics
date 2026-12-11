from __future__ import annotations

from collections import defaultdict

import torch
from torch import nn
from torch.utils.data import DataLoader

from cvlytics.config import PredictConfig
from cvlytics.engine.evaluator import CocoEvaluator
from cvlytics.models.loss import DetectionLoss
from cvlytics.models.postprocess import flatten_outputs, postprocess

# mAP integrates over all confidences, so validation keeps low-score detections.
VAL_CONF_THRESHOLD = 0.001


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    predict_cfg: PredictConfig | None = None,
    criterion: DetectionLoss | None = None,
    amp: bool = False,
    per_class: bool = False,
) -> dict[str, float]:
    """Run one pass over ``loader`` and return COCO mAP plus mean losses if a criterion is given.

    ``per_class`` adds ``ap50/<k>`` and ``ap50_95/<k>`` entries; training leaves it off.
    Boxes are evaluated in letterboxed input coordinates, where ground truth already lives.
    """
    predict_cfg = (predict_cfg or PredictConfig()).model_copy(
        update={"conf_threshold": VAL_CONF_THRESHOLD}
    )
    was_training = model.training
    model.eval()
    evaluator = CocoEvaluator(num_classes)
    loss_sums: dict[str, float] = defaultdict(float)
    num_batches = 0

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        targets = batch["targets"].to(device)
        with torch.autocast(device.type, enabled=amp):
            outputs = model(images)
        if criterion is not None:
            _, parts = criterion(outputs, targets)
            for key, value in parts.items():
                loss_sums[f"val_{key}"] += value
        num_batches += 1

        height, width = images.shape[2:]
        detections = postprocess(flatten_outputs(outputs), predict_cfg)
        for i, (image_id, det) in enumerate(zip(batch["image_ids"], detections)):
            rows = targets[targets[:, 0] == i].cpu().numpy()
            evaluator.add_image(
                image_id, height, width,
                gt_boxes=rows[:, 2:], gt_labels=rows[:, 1],
                det_boxes=det["boxes"].cpu().numpy(),
                det_scores=det["scores"].cpu().numpy(),
                det_labels=det["labels"].cpu().numpy(),
            )

    model.train(was_training)
    metrics = {key: value / max(1, num_batches) for key, value in loss_sums.items()}
    metrics.update(evaluator.compute(per_class=per_class))
    return metrics
