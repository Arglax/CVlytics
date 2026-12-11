"""Detection transforms on (image HWC uint8 RGB, boxes (N, 4) pixel xyxy, classes (N,))."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from PIL import Image

from cvlytics.config import DataConfig

Sample = tuple[np.ndarray, np.ndarray, np.ndarray]
Transform = Callable[[np.ndarray, np.ndarray, np.ndarray], Sample]

PAD_VALUE = 114


def _resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    if (image.shape[1], image.shape[0]) == (width, height):
        return image
    return np.asarray(Image.fromarray(image).resize((width, height), Image.Resampling.BILINEAR))


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to ``size`` x ``size``.

    Returns the padded image, the resize ratio and the (x, y) padding offset, so that
    ``new_xy = old_xy * ratio + offset``.
    """
    h, w = image.shape[:2]
    ratio = min(size / h, size / w)
    new_w, new_h = max(1, round(w * ratio)), max(1, round(h * ratio))
    dx, dy = (size - new_w) // 2, (size - new_h) // 2
    out = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    out[dy : dy + new_h, dx : dx + new_w] = _resize(image, new_w, new_h)
    return out, ratio, (dx, dy)


def _clip_and_filter(
    boxes: np.ndarray, classes: np.ndarray, size: int, min_side: float = 2.0,
    min_visible: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip boxes to the canvas and drop the ones that are mostly outside or tiny."""
    if len(boxes) == 0:
        return boxes, classes
    area_before = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    clipped = boxes.clip(0, size)
    w, h = clipped[:, 2] - clipped[:, 0], clipped[:, 3] - clipped[:, 1]
    keep = (w >= min_side) & (h >= min_side) & (w * h >= min_visible * area_before)
    return clipped[keep], classes[keep]


class Letterbox:
    def __init__(self, size: int) -> None:
        self.size = size

    def __call__(self, image: np.ndarray, boxes: np.ndarray, classes: np.ndarray) -> Sample:
        image, ratio, (dx, dy) = letterbox(image, self.size)
        boxes = boxes * ratio + np.array([dx, dy, dx, dy], dtype=np.float32)
        boxes, classes = _clip_and_filter(boxes, classes, self.size, min_side=1.0, min_visible=0.0)
        return image, boxes, classes


class RandomScaleTranslate:
    """Letterbox with a random extra scale and a random shift (an affine without rotation)."""

    def __init__(
        self, size: int, scale: tuple[float, float], translate: float, rng: np.random.Generator
    ) -> None:
        self.size, self.scale, self.translate, self.rng = size, scale, translate, rng

    def __call__(self, image: np.ndarray, boxes: np.ndarray, classes: np.ndarray) -> Sample:
        size = self.size
        h, w = image.shape[:2]
        ratio = min(size / h, size / w) * self.rng.uniform(*self.scale)
        new_w, new_h = max(1, round(w * ratio)), max(1, round(h * ratio))
        dx = round((size - new_w) / 2 + self.rng.uniform(-self.translate, self.translate) * size)
        dy = round((size - new_h) / 2 + self.rng.uniform(-self.translate, self.translate) * size)

        resized = _resize(image, new_w, new_h)
        out = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
        src_x, src_y = max(0, -dx), max(0, -dy)
        dst_x, dst_y = max(0, dx), max(0, dy)
        copy_w, copy_h = min(new_w - src_x, size - dst_x), min(new_h - src_y, size - dst_y)
        if copy_w > 0 and copy_h > 0:
            out[dst_y : dst_y + copy_h, dst_x : dst_x + copy_w] = resized[
                src_y : src_y + copy_h, src_x : src_x + copy_w
            ]

        boxes = boxes * ratio + np.array([dx, dy, dx, dy], dtype=np.float32)
        boxes, classes = _clip_and_filter(boxes, classes, size)
        return out, boxes, classes


class RandomHFlip:
    def __init__(self, p: float, rng: np.random.Generator) -> None:
        self.p, self.rng = p, rng

    def __call__(self, image: np.ndarray, boxes: np.ndarray, classes: np.ndarray) -> Sample:
        if self.rng.random() >= self.p:
            return image, boxes, classes
        width = image.shape[1]
        boxes = boxes.copy()
        boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
        return image[:, ::-1], boxes, classes


class HSVJitter:
    """Random hue shift and saturation/value gains, each given as a maximum fraction."""

    def __init__(self, h: float, s: float, v: float, rng: np.random.Generator) -> None:
        self.h, self.s, self.v, self.rng = h, s, v, rng

    def __call__(self, image: np.ndarray, boxes: np.ndarray, classes: np.ndarray) -> Sample:
        hue_shift = self.rng.uniform(-self.h, self.h) * 255
        sat_gain = 1 + self.rng.uniform(-self.s, self.s)
        val_gain = 1 + self.rng.uniform(-self.v, self.v)
        levels = np.arange(256, dtype=np.float32)
        tables = (
            (levels + hue_shift) % 256,
            np.clip(levels * sat_gain, 0, 255),
            np.clip(levels * val_gain, 0, 255),
        )
        # Per-channel lookup tables keep the whole jitter in 8-bit C code.
        bands = Image.fromarray(np.ascontiguousarray(image)).convert("HSV").split()
        bands = [band.point(table.astype(np.uint8).tolist()) for band, table in zip(bands, tables)]
        image = np.asarray(Image.merge("HSV", bands).convert("RGB"))
        return image, boxes, classes


class Compose:
    def __init__(self, transforms: Sequence[Transform]) -> None:
        self.transforms = list(transforms)

    def __call__(self, image: np.ndarray, boxes: np.ndarray, classes: np.ndarray) -> Sample:
        for transform in self.transforms:
            image, boxes, classes = transform(image, boxes, classes)
        return image, boxes, classes


def mosaic4(tiles: Sequence[Sample], size: int, rng: np.random.Generator) -> Sample:
    """Place four samples around a random center on a ``2 * size`` square canvas.

    Each tile is resized so its longer side is ``size``. Boxes are clipped to the visible
    part of their tile. Pass the result through the usual training transforms, whose random
    scale brings the canvas back to ``size``.
    """
    if len(tiles) != 4:
        raise ValueError(f"mosaic needs 4 tiles, got {len(tiles)}")
    canvas_size = 2 * size
    canvas = np.full((canvas_size, canvas_size, 3), PAD_VALUE, dtype=np.uint8)
    xc = int(rng.uniform(0.5 * size, 1.5 * size))
    yc = int(rng.uniform(0.5 * size, 1.5 * size))
    all_boxes, all_classes = [], []
    for corner, (image, boxes, classes) in enumerate(tiles):
        h, w = image.shape[:2]
        ratio = size / max(h, w)
        nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
        tile = _resize(image, nw, nh)
        left, top = corner % 2 == 0, corner < 2  # top-left, top-right, bottom-left, bottom-right
        x1, x2 = (max(xc - nw, 0), xc) if left else (xc, min(xc + nw, canvas_size))
        y1, y2 = (max(yc - nh, 0), yc) if top else (yc, min(yc + nh, canvas_size))
        sx = nw - (x2 - x1) if left else 0
        sy = nh - (y2 - y1) if top else 0
        canvas[y1:y2, x1:x2] = tile[sy : sy + (y2 - y1), sx : sx + (x2 - x1)]

        if len(boxes):
            shifted = boxes * ratio + np.array([x1 - sx, y1 - sy] * 2, dtype=np.float32)
            area_before = (shifted[:, 2] - shifted[:, 0]) * (shifted[:, 3] - shifted[:, 1])
            clipped = shifted.copy()
            clipped[:, [0, 2]] = clipped[:, [0, 2]].clip(x1, x2)
            clipped[:, [1, 3]] = clipped[:, [1, 3]].clip(y1, y2)
            bw, bh = clipped[:, 2] - clipped[:, 0], clipped[:, 3] - clipped[:, 1]
            keep = (bw >= 2) & (bh >= 2) & (bw * bh >= 0.2 * area_before)
            all_boxes.append(clipped[keep])
            all_classes.append(classes[keep])
    boxes = np.concatenate(all_boxes) if all_boxes else np.zeros((0, 4), dtype=np.float32)
    classes = np.concatenate(all_classes) if all_classes else np.zeros(0, dtype=np.int64)
    return canvas, boxes.astype(np.float32), classes.astype(np.int64)


def mixup(first: Sample, second: Sample, rng: np.random.Generator) -> Sample:
    """Blend two same-size samples with a Beta(32, 32) ratio and keep the boxes of both."""
    ratio = rng.beta(32.0, 32.0)
    image = (first[0].astype(np.float32) * ratio + second[0].astype(np.float32) * (1 - ratio))
    return (
        image.round().astype(np.uint8),
        np.concatenate([first[1], second[1]]).astype(np.float32),
        np.concatenate([first[2], second[2]]).astype(np.int64),
    )


def build_transforms(cfg: DataConfig, augment: bool, seed: int | None = None) -> Compose:
    """Training pipeline when ``augment`` is true, otherwise a plain letterbox."""
    if not augment:
        return Compose([Letterbox(cfg.img_size)])
    rng = np.random.default_rng(seed)
    return Compose(
        [
            RandomScaleTranslate(cfg.img_size, cfg.scale, cfg.translate, rng),
            RandomHFlip(cfg.hflip, rng),
            HSVJitter(*cfg.hsv, rng),
        ]
    )
