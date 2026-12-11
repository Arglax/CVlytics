from __future__ import annotations

import json

from cvlytics import DataConfig
from cvlytics.cli import main


def _write_data_yaml(data_cfg, tmp_path):
    path = tmp_path / "data.yaml"
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(data_cfg.names))
    path.write_text(
        f"path: {data_cfg.root.as_posix()}\ntrain: images/train\nval: images/val\n"
        f"nc: {data_cfg.num_classes}\nnames:\n{names}\n"
    )
    return path


def test_data_config_from_yolo_yaml_and_json(data_cfg, tmp_path):
    loaded = DataConfig.from_file(_write_data_yaml(data_cfg, tmp_path), img_size=128)
    assert loaded.root == data_cfg.root and loaded.names == data_cfg.names
    assert loaded.img_size == 128

    json_path = tmp_path / "data.json"
    json_path.write_text(json.dumps({"root": str(data_cfg.root), "names": data_cfg.names}))
    assert DataConfig.from_file(json_path).num_classes == data_cfg.num_classes


def test_cli_check_train_val_predict_export(data_cfg, tmp_path, capsys):
    data = str(_write_data_yaml(data_cfg, tmp_path))
    out = tmp_path / "run"
    common = ["--data", data, "--img-size", "128", "--batch-size", "2"]

    assert main(["check", *common]) == 0
    assert "dataset OK" in capsys.readouterr().out

    assert main(["train", *common, "--epochs", "1", "--device", "cpu", "--out", str(out)]) == 0
    weights = str(out / "best.pt")

    assert main(["val", *common, "--weights", weights, "--device", "cpu"]) == 0
    assert "mAP50-95" in capsys.readouterr().out

    assert main(["val", *common, "--weights", weights, "--device", "cpu", "--per-class"]) == 0
    printed = capsys.readouterr().out
    assert "AP50-95" in printed and data_cfg.names[0] in printed

    assert main(["benchmark", "--weights", weights, "--img-size", "64", "--num-images", "1",
                 "--runtimes", "onnx", "--runs", "1"]) == 0
    assert "ms/img" in capsys.readouterr().out

    source = str(data_cfg.root / "images" / "val")
    assert main(["predict", "--weights", weights, "--source", source, "--img-size", "128",
                 "--conf", "0.01", "--device", "cpu"]) == 0
    assert "detections" in capsys.readouterr().out

    assert main(["export", "--weights", weights, "--img-size", "128"]) == 0
    assert (out / "best.onnx").is_file()
