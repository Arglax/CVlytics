"""COCO mAP on in-memory ground truth and detections, via pycocotools."""

from __future__ import annotations

import contextlib
import io

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from cvlytics.utils.boxes import xyxy_to_tlwh

EMPTY_METRICS = {"map50_95": 0.0, "map50": 0.0}


class CocoEvaluator:
    """Accumulate per-image results with ``add_image`` and call ``compute`` once at the end."""

    def __init__(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self.images: list[dict] = []
        self.ground_truths: list[dict] = []
        self.detections: list[dict] = []

    def add_image(
        self,
        image_id: int,
        height: int,
        width: int,
        gt_boxes: np.ndarray,
        gt_labels: np.ndarray,
        det_boxes: np.ndarray,
        det_scores: np.ndarray,
        det_labels: np.ndarray,
    ) -> None:
        """All boxes are xyxy in the same pixel coordinate system."""
        self.images.append({"id": int(image_id), "height": int(height), "width": int(width)})
        for box, label in zip(xyxy_to_tlwh(gt_boxes).tolist(), np.asarray(gt_labels).tolist()):
            self.ground_truths.append(
                {
                    "id": len(self.ground_truths) + 1,
                    "image_id": int(image_id),
                    "category_id": int(label),
                    "bbox": box,
                    "area": box[2] * box[3],
                    "iscrowd": 0,
                }
            )
        for box, score, label in zip(
            xyxy_to_tlwh(det_boxes).tolist(),
            np.asarray(det_scores).tolist(),
            np.asarray(det_labels).tolist(),
        ):
            self.detections.append(
                {
                    "image_id": int(image_id),
                    "category_id": int(label),
                    "bbox": box,
                    "score": float(score),
                }
            )

    def compute(self) -> dict[str, float]:
        if not self.ground_truths or not self.detections:
            return dict(EMPTY_METRICS)
        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO()
            gt.dataset = {
                "info": {},
                "licenses": [],
                "images": self.images,
                "annotations": self.ground_truths,
                "categories": [{"id": i, "name": str(i)} for i in range(self.num_classes)],
            }
            gt.createIndex()
            evaluation = COCOeval(gt, gt.loadRes(self.detections), "bbox")
            evaluation.evaluate()
            evaluation.accumulate()
            evaluation.summarize()
        return {
            "map50_95": max(0.0, float(evaluation.stats[0])),
            "map50": max(0.0, float(evaluation.stats[1])),
        }
