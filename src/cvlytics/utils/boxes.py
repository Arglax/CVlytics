"""Box format helpers (numpy). Formats: xywh = center + size, xyxy = corners, tlwh = COCO."""

from __future__ import annotations

import numpy as np


def xywhn_to_xyxyn(boxes: np.ndarray) -> np.ndarray:
    """Normalized center boxes (N, 4) -> normalized corner boxes (N, 4)."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    half = boxes[:, 2:] / 2
    return np.concatenate([boxes[:, :2] - half, boxes[:, :2] + half], axis=1)


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    """Corner boxes (N, 4) -> center boxes (N, 4)."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    size = boxes[:, 2:] - boxes[:, :2]
    return np.concatenate([boxes[:, :2] + size / 2, size], axis=1)


def xyxy_to_tlwh(boxes: np.ndarray) -> np.ndarray:
    """Corner boxes (N, 4) -> COCO top-left + size boxes (N, 4)."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], axis=1)
