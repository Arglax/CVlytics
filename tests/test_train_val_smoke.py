from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from conftest import IMG_SIZE, NUM_CLASSES
from cvlytics import Model, PredictConfig, TrainConfig
from cvlytics.datasets import build_loader
from cvlytics.engine import CocoEvaluator, Trainer, validate
from cvlytics.engine.trainer import lr_factor


def test_one_train_step_and_one_val_step(data_cfg, detector, tmp_path):
    cfg = TrainConfig(epochs=1, device="cpu", amp=True, warmup_steps=2, out_dir=tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        trainer = Trainer(detector, build_loader(data_cfg, "train", seed=0),
                          build_loader(data_cfg, "val"), cfg, names=data_cfg.names)
        assert trainer.device.type == "cpu" and trainer.amp is False
        assert not trainer.scaler.is_enabled()

        before = [p.detach().clone() for p in detector.parameters()]
        parts = trainer.train_step(next(iter(trainer.train_loader)))

    assert all(np.isfinite(v) for v in parts.values()) and parts["loss"] > 0
    assert trainer.global_step == 1
    assert any(not torch.equal(b, p) for b, p in zip(before, detector.parameters()))

    metrics = trainer.validate()
    assert {"map50_95", "map50", "val_loss", "val_box_loss", "val_cls_loss"} <= set(metrics)
    assert np.isfinite(metrics["val_loss"])
    assert 0.0 <= metrics["map50_95"] <= metrics["map50"] <= 1.0
    assert detector.training


def test_api_train_val_predict_roundtrip(data_cfg, tmp_path):
    model = Model.from_preset("nano", data_cfg.names)
    history = model.train(
        data_cfg, TrainConfig(epochs=1, device="cpu", warmup_steps=1, out_dir=tmp_path / "run")
    )
    assert len(history) == 1 and np.isfinite(history[0]["train_loss"])
    for name in ("last.pt", "best.pt", "results.csv"):
        assert (tmp_path / "run" / name).is_file()
    header = (tmp_path / "run" / "results.csv").read_text().splitlines()[0]
    assert "train_loss" in header and "map50_95" in header

    loaded = Model.load(tmp_path / "run" / "last.pt")
    assert loaded.names == data_cfg.names and loaded.cfg == model.cfg
    for a, b in zip(loaded.detector.state_dict().values(), model.detector.state_dict().values()):
        assert torch.equal(a, b)

    metrics = loaded.val(data_cfg, device="cpu")
    assert 0.0 <= metrics["map50_95"] <= 1.0

    image_path = sorted((data_cfg.root / "images" / "val").glob("*.png"))[0]
    array = np.zeros((90, 160, 3), dtype=np.uint8)
    results = loaded.predict([image_path, array], img_size=IMG_SIZE,
                             cfg=PredictConfig(conf_threshold=0.001), device="cpu")
    assert len(results) == 2
    for result, (height, width) in zip(results, [(IMG_SIZE, IMG_SIZE), (90, 160)]):
        assert result.boxes.shape == (len(result), 4)
        assert len(result.class_names()) == len(result)
        if len(result):
            assert result.boxes.min() >= 0
            assert result.boxes[:, [0, 2]].max() <= width
            assert result.boxes[:, [1, 3]].max() <= height


def test_model_rejects_mismatched_dataset(data_cfg):
    with pytest.raises(ValueError):
        Model.from_preset("nano", ["only_one"]).val(data_cfg, device="cpu")


def test_from_pretrained_transfers_matching_weights_to_new_class_count(tmp_path):
    source = Model.from_preset("nano", ["a", "b", "c", "d", "e"])
    ckpt = source.save(tmp_path / "coco.pt")
    ft = Model.from_pretrained(ckpt, ["person", "dog"])
    assert ft.cfg.num_classes == 2 and ft.names == ["person", "dog"]
    src_state, dst_state = source.detector.state_dict(), ft.detector.state_dict()
    for key, tensor in dst_state.items():
        if key in src_state and src_state[key].shape == tensor.shape:
            assert torch.equal(tensor, src_state[key])
        else:
            assert "cls_branches" in key


def test_evaluator_scores_perfect_predictions():
    evaluator = CocoEvaluator(NUM_CLASSES)
    boxes = np.array([[10, 10, 60, 60], [70, 20, 120, 90]], dtype=np.float32)
    labels = np.array([0, 2])
    for image_id in range(3):
        evaluator.add_image(image_id, 128, 128, boxes, labels, boxes, np.array([0.9, 0.8]), labels)
    metrics = evaluator.compute()
    assert metrics["map50_95"] == pytest.approx(1.0) and metrics["map50"] == pytest.approx(1.0)
    assert CocoEvaluator(NUM_CLASSES).compute() == {"map50_95": 0.0, "map50": 0.0}


def test_validate_without_criterion(data_cfg, detector):
    metrics = validate(detector, build_loader(data_cfg, "val"), torch.device("cpu"), NUM_CLASSES)
    assert set(metrics) == {"map50_95", "map50"}


def test_lr_schedule_warms_up_then_decays():
    factors = [lr_factor(s, total_steps=100, warmup_steps=10, final_ratio=0.01) for s in range(100)]
    assert factors[0] == pytest.approx(0.1) and factors[9] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(factors[10:], factors[11:]))
    assert factors[-1] == pytest.approx(0.01, abs=1e-3)


def test_resume_continues_an_interrupted_run(data_cfg, tmp_path):
    class Interrupted(Exception):
        pass

    cfg = TrainConfig(epochs=2, device="cpu", warmup_steps=2, out_dir=tmp_path)
    model = Model.from_preset("nano", data_cfg.names)
    trainer = Trainer(model.detector, build_loader(data_cfg, "train", seed=0),
                      build_loader(data_cfg, "val"), cfg, names=data_cfg.names)
    run_epoch = trainer.train_one_epoch

    def stop_before_second_epoch(epoch):
        if epoch == 1:
            raise Interrupted
        return run_epoch(epoch)

    trainer.train_one_epoch = stop_before_second_epoch
    with pytest.raises(Interrupted):
        trainer.fit()
    steps_per_epoch = len(trainer.train_loader)
    lr_at_interrupt = trainer.optimizer.param_groups[0]["lr"]

    last = tmp_path / "last.pt"
    resumed = Trainer(Model.load(last).detector, build_loader(data_cfg, "train", seed=0),
                      build_loader(data_cfg, "val"), cfg.model_copy(update={"resume": last}),
                      names=data_cfg.names)
    assert resumed.start_epoch == 1 and resumed.global_step == steps_per_epoch
    assert resumed.optimizer.param_groups[0]["lr"] == pytest.approx(lr_at_interrupt)
    assert resumed.ema.updates == steps_per_epoch
    for a, b in zip(resumed.model.state_dict().values(), trainer.model.state_dict().values()):
        assert torch.equal(a, b)

    history = resumed.fit()
    assert [row["epoch"] for row in history] == [2]
    assert resumed.global_step == 2 * steps_per_epoch
    rows = (tmp_path / "results.csv").read_text().splitlines()
    assert len(rows) == 3 and rows[1].startswith("1,") and rows[2].startswith("2,")

    with pytest.raises(ValueError):
        Trainer(Model.load(last).detector, build_loader(data_cfg, "train"), None,
                cfg.model_copy(update={"resume": last}), names=data_cfg.names)
    with pytest.raises(ValueError):
        Trainer(Model.load(tmp_path / "best.pt").detector, build_loader(data_cfg, "train"), None,
                cfg.model_copy(update={"resume": tmp_path / "best.pt"}), names=data_cfg.names)
