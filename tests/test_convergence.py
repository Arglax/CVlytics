from __future__ import annotations

import pytest

from cvlytics import Model, TrainConfig
from cvlytics.utils.synthetic import make_synthetic_dataset

MIN_MAP50 = 0.6  # a reference run reaches about 0.9


@pytest.mark.slow
def test_nano_learns_synthetic_data(tmp_path):
    data = make_synthetic_dataset(tmp_path / "data", num_train=64, num_val=16, img_size=128,
                                  num_classes=3, seed=0, batch_size=8)
    model = Model.from_preset("nano", data.names)
    history = model.train(
        data,
        TrainConfig(epochs=40, device="cpu", optimizer="adamw", lr=2e-3, warmup_steps=20,
                    val_interval=5, log_interval=1000, out_dir=tmp_path / "run"),
    )
    assert history[-1]["train_loss"] < 0.5 * history[0]["train_loss"]
    assert history[-1]["map50"] > MIN_MAP50

    rows = (tmp_path / "run" / "results.csv").read_text().splitlines()
    assert len(rows) == 41
    assert rows[0].split(",")[7:9] == ["map50_95", "map50"]
    assert rows[1].split(",")[7] == "" and rows[5].split(",")[7] != ""
