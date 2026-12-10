from __future__ import annotations

import numpy as np
import torch

from cvlytics.datasets import build_dataset, build_loader
from cvlytics.datasets.transforms import Letterbox, RandomHFlip, RandomScaleTranslate, letterbox


def test_dataset_sample_shapes(data_cfg):
    dataset = build_dataset(data_cfg, "val")
    assert len(dataset) == 4
    sample = dataset[0]
    size = data_cfg.img_size
    assert sample["image"].shape == (3, size, size)
    assert sample["image"].dtype == torch.float32
    assert 0.0 <= sample["image"].min() and sample["image"].max() <= 1.0
    assert sample["boxes"].shape[1] == 4 and len(sample["boxes"]) == len(sample["labels"]) > 0
    assert sample["labels"].dtype == torch.int64


def test_augmented_boxes_stay_valid(data_cfg):
    dataset = build_dataset(data_cfg, "train", seed=0)
    size = data_cfg.img_size
    for i in range(len(dataset)):
        for _ in range(3):
            boxes = dataset[i]["boxes"]
            assert (boxes >= 0).all() and (boxes <= size).all()
            assert (boxes[:, 2] > boxes[:, 0]).all() and (boxes[:, 3] > boxes[:, 1]).all()


def test_loader_collates_targets(data_cfg):
    batch = next(iter(build_loader(data_cfg, "val")))
    size = data_cfg.img_size
    assert batch["images"].shape == (data_cfg.batch_size, 3, size, size)
    targets = batch["targets"]
    assert targets.shape[1] == 6
    assert set(targets[:, 0].tolist()) <= set(range(data_cfg.batch_size))
    assert targets[:, 1].max() < data_cfg.num_classes
    assert len(batch["image_ids"]) == len(batch["paths"]) == data_cfg.batch_size


def test_letterbox_maps_boxes():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    padded, ratio, (dx, dy) = letterbox(image, 64)
    assert padded.shape == (64, 64, 3)
    assert ratio == 0.64 and (dx, dy) == (0, 16)
    boxes = np.array([[10, 10, 60, 40]], dtype=np.float32)
    _, out, _ = Letterbox(64)(image, boxes, np.array([0]))
    np.testing.assert_allclose(out, [[6.4, 22.4, 38.4, 41.6]], rtol=1e-5)


def test_hflip_mirrors_boxes():
    image = np.arange(4 * 10 * 3, dtype=np.uint8).reshape(4, 10, 3)
    boxes = np.array([[1, 0, 4, 2]], dtype=np.float32)
    flipped, out, _ = RandomHFlip(1.0, np.random.default_rng(0))(image, boxes, np.array([0]))
    np.testing.assert_array_equal(flipped, image[:, ::-1])
    np.testing.assert_allclose(out, [[6, 0, 9, 2]])


def test_scale_translate_drops_boxes_pushed_outside():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    boxes = np.array([[0, 0, 64, 64], [0, 0, 3, 3]], dtype=np.float32)
    transform = RandomScaleTranslate(64, (0.25, 0.25), 0.0, np.random.default_rng(0))
    out_image, out_boxes, out_classes = transform(image, boxes, np.array([0, 1]))
    assert out_image.shape == (64, 64, 3)
    assert out_classes.tolist() == [0]
    np.testing.assert_allclose(out_boxes, [[24, 24, 40, 40]])
