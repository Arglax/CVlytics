from __future__ import annotations

import torch
from torchvision.ops import batched_nms

from cvlytics.config import PredictConfig


def flatten_outputs(outputs: dict[str, torch.Tensor]) -> torch.Tensor:
    """Detector output dict -> (B, N, 4 + C) of xyxy boxes followed by class probabilities.

    This is also the layout of exported ONNX/OpenVINO graphs.
    """
    return torch.cat([outputs["boxes"], outputs["cls_logits"].sigmoid()], dim=-1)


@torch.no_grad()
def postprocess(
    predictions: torch.Tensor, cfg: PredictConfig | None = None
) -> list[dict[str, torch.Tensor]]:
    """Confidence filter + class-aware NMS on (B, N, 4 + C) predictions.

    ``batched_nms`` only suppresses boxes that share a label, so a large box of one class
    never removes a smaller box of another class nested inside it.

    Returns one dict per image with ``boxes`` (K, 4), ``scores`` (K,) and ``labels`` (K,).
    """
    cfg = cfg or PredictConfig()
    results = []
    for prediction in predictions.float():
        if cfg.multi_label:
            index, labels = (prediction[:, 4:] > cfg.conf_threshold).nonzero(as_tuple=True)
            boxes, scores = prediction[index, :4], prediction[index, 4 + labels]
        else:
            scores, labels = prediction[:, 4:].max(dim=-1)
            keep = scores > cfg.conf_threshold
            boxes, scores, labels = prediction[keep, :4], scores[keep], labels[keep]
        if scores.numel() > cfg.pre_nms_topk:
            scores, order = scores.topk(cfg.pre_nms_topk)
            boxes, labels = boxes[order], labels[order]
        keep = batched_nms(boxes, scores, labels, cfg.iou_threshold)[: cfg.max_detections]
        results.append({"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]})
    return results
