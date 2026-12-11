"""Model EMA, checkpoint round trips, Mosaic/MixUp and the close-mosaic switch."""

from __future__ import annotations

import numpy as np
import torch

from conftest import IMG_SIZE
from cvlytics import Model, TrainConfig
from cvlytics.datasets import build_dataset, build_loader
from cvlytics.datasets.transforms import mixup, mosaic4
from cvlytics.engine import ModelEMA, Trainer
from cvlytics.engine.checkpoint import read_checkpoint


def test_train_config_ema_alias():
    assert TrainConfig().use_ema and TrainConfig().ema
    assert not TrainConfig(ema=False).use_ema
    assert not TrainConfig(use_ema=False).ema


def test_ema_moves_toward_the_model_with_decay_warmup():
    model = torch.nn.Linear(3, 1)
    ema = ModelEMA(model, decay=0.9999, ramp_steps=10)
    start = ema.model.weight.detach().clone()
    with torch.no_grad():
        model.weight.add_(1.0)
    ema.update(model)
    first = ema.model.weight.detach().clone()
    # Early in the ramp the effective decay is small, so EMA follows the model closely.
    assert torch.all(first > start + 0.8)
    assert ema.updates == 1
    with torch.no_grad():
        model.weight.add_(1.0)
    ema.update(model)
    assert torch.all(ema.model.weight > first)
    assert torch.all(ema.model.weight < model.weight)
    assert not any(p.requires_grad for p in ema.model.parameters())


def test_checkpoints_hold_ema_weights_and_resume_restores_them(data_cfg, tmp_path):
    cfg = TrainConfig(epochs=2, device="cpu", warmup_steps=1, out_dir=tmp_path,
                      close_mosaic_epochs=0)
    model = Model.from_preset("nano", data_cfg.names)
    trainer = Trainer(model.detector, build_loader(data_cfg, "train", seed=0),
                      build_loader(data_cfg, "val"), cfg.model_copy(update={"epochs": 1}),
                      names=data_cfg.names)
    trainer.fit()

    last = read_checkpoint(tmp_path / "last.pt")
    ema_state = trainer.ema.model.state_dict()
    for key, value in last["state_dict"].items():
        assert torch.equal(value, ema_state[key])
    raw = trainer.model.state_dict()
    assert any(not torch.equal(last["state_dict"][k], raw[k].cpu())
               for k in raw if raw[k].dtype.is_floating_point)
    for key, value in read_checkpoint(tmp_path / "best.pt")["state_dict"].items():
        assert torch.equal(value, ema_state[key])

    resumed = Trainer(Model.load(tmp_path / "last.pt").detector,
                      build_loader(data_cfg, "train", seed=0), build_loader(data_cfg, "val"),
                      cfg.model_copy(update={"resume": tmp_path / "last.pt"}),
                      names=data_cfg.names)
    assert resumed.ema.updates == trainer.ema.updates
    for key, value in resumed.ema.model.state_dict().items():
        assert torch.equal(value, ema_state[key])
    for key, value in resumed.model.state_dict().items():
        assert torch.equal(value, raw[key])


def test_mosaic4_builds_a_double_size_canvas_with_valid_boxes():
    rng = np.random.default_rng(0)
    tiles = []
    for i in range(4):
        image = np.full((60, 80, 3), 40 * i, dtype=np.uint8)
        tiles.append((image, np.array([[20.0, 15.0, 60.0, 45.0]], dtype=np.float32),
                      np.array([i], dtype=np.int64)))
    canvas, boxes, classes = mosaic4(tiles, 64, rng)
    assert canvas.shape == (128, 128, 3) and canvas.dtype == np.uint8
    assert len(boxes) == len(classes) >= 1
    assert (boxes >= 0).all() and (boxes <= 128).all()
    assert (boxes[:, 2] > boxes[:, 0]).all() and (boxes[:, 3] > boxes[:, 1]).all()


def test_mixup_keeps_boxes_of_both_samples():
    rng = np.random.default_rng(0)
    a = (np.zeros((8, 8, 3), np.uint8), np.ones((1, 4), np.float32), np.array([0]))
    b = (np.full((8, 8, 3), 200, np.uint8), np.ones((2, 4), np.float32), np.array([1, 2]))
    image, boxes, classes = mixup(a, b, rng)
    assert image.shape == (8, 8, 3) and 50 < image.mean() < 150
    assert boxes.shape == (3, 4) and classes.tolist() == [0, 1, 2]


def test_mosaic_dataset_samples_have_input_size(data_cfg):
    dataset = build_dataset(data_cfg.model_copy(update={"mosaic": 1.0, "mixup": 1.0}), "train",
                            seed=0)
    assert dataset.mosaic == 1.0 and dataset.mixup == 1.0
    for i in range(3):
        sample = dataset[i]
        assert sample["image"].shape == (3, IMG_SIZE, IMG_SIZE)
        boxes = sample["boxes"]
        assert len(boxes) == len(sample["labels"])
        if len(boxes):
            assert boxes.min() >= 0 and boxes.max() <= IMG_SIZE
    assert build_dataset(data_cfg, "val").mosaic == 0.0


def test_close_mosaic_switches_off_for_the_final_epochs(data_cfg, detector, tmp_path):
    cfg = TrainConfig(epochs=5, device="cpu", out_dir=tmp_path, close_mosaic_epochs=2)
    loader = build_loader(data_cfg.model_copy(update={"mosaic": 1.0, "mixup": 0.5}), "train")
    trainer = Trainer(detector, loader, None, cfg, names=data_cfg.names)
    dataset = trainer.train_loader.dataset
    assert [trainer.close_mosaic(e) for e in range(3)] == [False] * 3
    assert dataset.mosaic == 1.0 and dataset.mixup == 0.5
    assert trainer.close_mosaic(3) is True
    assert dataset.mosaic == 0.0 and dataset.mixup == 0.0
    assert trainer.close_mosaic(4) is False
    dataset.set_mosaic(True)
    assert dataset.mosaic == 1.0 and dataset.mixup == 0.5

    never = Trainer(detector, loader, None, cfg.model_copy(update={"close_mosaic_epochs": 0}),
                    names=data_cfg.names)
    assert not any(never.close_mosaic(e) for e in range(5))
