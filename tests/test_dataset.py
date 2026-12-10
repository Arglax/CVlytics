from __future__ import annotations

import json

import numpy as np
import torch
from PIL import Image

from cvlytics.datasets import build_dataset, build_loader, load_coco_records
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


def test_coco_loader_matches_yolo_loader(data_cfg, tmp_path):
    category_ids = [1, 5, 9]
    images, annotations = [], []
    for image_id, record in enumerate(build_dataset(data_cfg, "val").records, start=10):
        with Image.open(record.image_path) as handle:
            width, height = handle.size
        images.append({"id": image_id, "file_name": record.image_path.name,
                       "width": width, "height": height})
        for cls, (x1, y1, x2, y2) in zip(record.classes.tolist(), record.boxes.tolist()):
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id, "iscrowd": 0,
                "category_id": category_ids[cls],
                "bbox": [x1 * width, y1 * height, (x2 - x1) * width, (y2 - y1) * height],
            })
    annotations.append({"id": 999, "image_id": 10, "iscrowd": 1, "category_id": 1,
                        "bbox": [0, 0, 10, 10]})
    categories = [{"id": cid, "name": name} for cid, name in zip(category_ids, data_cfg.names)]
    annotation_file = tmp_path / "val.json"
    annotation_file.write_text(json.dumps(
        {"images": images, "annotations": annotations, "categories": categories}
    ))

    records, names = load_coco_records(annotation_file, data_cfg.root / "images" / "val")
    assert names == data_cfg.names

    coco_cfg = data_cfg.model_copy(
        update={"format": "coco", "val_annotations": str(annotation_file)}
    )
    for yolo, coco in zip(build_dataset(data_cfg, "val"), build_dataset(coco_cfg, "val")):
        assert torch.equal(yolo["image"], coco["image"])
        assert torch.equal(yolo["labels"], coco["labels"])
        torch.testing.assert_close(yolo["boxes"], coco["boxes"], atol=1e-3, rtol=0)
