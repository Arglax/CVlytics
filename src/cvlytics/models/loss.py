"""Task-aligned label assignment (TOOD, Feng et al. 2021) with CIoU and BCE losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import box_iou, complete_box_iou_loss

from cvlytics.config import LossConfig

EPS = 1e-9


@torch.no_grad()
def task_aligned_assign(
    scores: torch.Tensor,
    boxes: torch.Tensor,
    points: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    topk: int = 10,
    alpha: float = 0.5,
    beta: float = 6.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign ground-truth boxes to the anchor points of one image.

    Args:
        scores: (N, C) predicted class probabilities.
        boxes: (N, 4) predicted xyxy boxes.
        points: (N, 2) anchor point centers.
        gt_boxes: (M, 4) xyxy, gt_labels: (M,) int64.

    Returns:
        positive: (N,) bool mask of anchors that received a ground truth.
        gt_index: (N,) index of the assigned ground truth (valid where positive).
        quality: (N,) soft classification target in [0, 1] (zero where not positive).

    A ground truth so small that no anchor center falls inside it gets no positives.
    """
    num_points = points.shape[0]
    if gt_boxes.shape[0] == 0:
        zeros = scores.new_zeros(num_points)
        return zeros.bool(), zeros.long(), zeros

    left_top = points[None] - gt_boxes[:, None, :2]
    right_bottom = gt_boxes[:, None, 2:] - points[None]
    inside = torch.cat([left_top, right_bottom], dim=-1).amin(dim=-1) > 0  # (M, N)

    iou = box_iou(gt_boxes, boxes).clamp(min=0)  # (M, N)
    cls_score = scores[:, gt_labels].T  # (M, N)
    # EPS keeps inside anchors ahead of outside ones when the metric underflows early on.
    metric = (cls_score.pow(alpha) * iou.pow(beta) + EPS) * inside

    top_index = metric.topk(min(topk, num_points), dim=1).indices
    candidate = torch.zeros_like(inside).scatter_(1, top_index, True) & inside

    # An anchor claimed by several ground truths goes to the one it overlaps most. Exact ties
    # (common early on, when predicted boxes overlap nothing) go to the smaller ground truth,
    # because the larger one still owns the anchors outside the smaller box.
    area = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
    claim = iou.masked_fill(~candidate, -1.0)
    tied = candidate & (claim == claim.amax(dim=0, keepdim=True))
    gt_index = area[:, None].expand_as(iou).masked_fill(~tied, float("inf")).argmin(dim=0)
    positive = candidate.any(dim=0)

    # A ground truth nested inside a larger one can lose every candidate anchor to it. Give
    # such a ground truth back its best candidate; smaller boxes are handled last and win.
    owned = torch.bincount(gt_index[positive], minlength=gt_boxes.shape[0])
    starved = (candidate.any(dim=1) & (owned == 0)).nonzero().flatten()
    for g in starved[area[starved].argsort(descending=True)].tolist():
        gt_index[metric[g].masked_fill(~candidate[g], -1.0).argmax()] = g

    # Rescale each ground truth's metric so its best anchor gets that anchor set's best IoU.
    metric = metric * candidate
    best_iou = (iou * candidate).amax(dim=1, keepdim=True)
    normalized = metric * best_iou / (metric.amax(dim=1, keepdim=True) + EPS)
    quality = normalized.gather(0, gt_index[None]).squeeze(0) * positive
    return positive, gt_index, quality


class DetectionLoss(nn.Module):
    """total = box_weight * CIoU + cls_weight * BCE, both normalized by the target score sum.

    The returned ``box_loss`` and ``cls_loss`` parts are the raw, unweighted terms, so logs
    stay comparable across weight settings; ``loss`` is the weighted total.
    """

    def __init__(self, num_classes: int, cfg: LossConfig | None = None) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.cfg = cfg or LossConfig()

    def forward(
        self, outputs: dict[str, torch.Tensor], targets: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """``targets`` is (M, 6): [batch_index, class, x1, y1, x2, y2] in input pixels."""
        # float32 regardless of autocast
        cls_logits = outputs["cls_logits"].float()
        boxes = outputs["boxes"].float()
        points = outputs["points"].float()
        batch_size, num_points, _ = cls_logits.shape

        target_scores = torch.zeros_like(cls_logits)
        target_boxes = torch.zeros_like(boxes)
        positive = torch.zeros((batch_size, num_points), dtype=torch.bool, device=boxes.device)
        scores = cls_logits.detach().sigmoid()

        for i in range(batch_size):
            rows = targets[targets[:, 0] == i]
            gt_labels, gt_boxes = rows[:, 1].long(), rows[:, 2:].float()
            pos, gt_index, quality = task_aligned_assign(
                scores[i], boxes[i].detach(), points, gt_boxes, gt_labels,
                self.cfg.topk, self.cfg.alpha, self.cfg.beta,
            )
            if pos.any():
                positive[i] = pos
                target_boxes[i, pos] = gt_boxes[gt_index[pos]]
                target_scores[i, pos, gt_labels[gt_index[pos]]] = quality[pos]

        normalizer = target_scores.sum().clamp(min=1.0)
        cls_loss = F.binary_cross_entropy_with_logits(
            cls_logits, target_scores, reduction="sum"
        ) / normalizer

        if positive.any():
            weight = target_scores[positive].sum(dim=-1)
            ciou = complete_box_iou_loss(boxes[positive], target_boxes[positive], reduction="none")
            box_loss = (ciou * weight).sum() / normalizer
        else:
            box_loss = boxes.sum() * 0.0

        total = self.cfg.box_weight * box_loss + self.cfg.cls_weight * cls_loss
        return total, {
            "loss": float(total.detach()),
            "box_loss": float(box_loss.detach()),
            "cls_loss": float(cls_loss.detach()),
        }
