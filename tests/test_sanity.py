from __future__ import annotations

from cvlytics.datasets import check_dataset
from cvlytics.utils.synthetic import make_synthetic_dataset


def test_clean_dataset_passes(data_cfg):
    for split in ("train", "val"):
        report = check_dataset(data_cfg, split)
        assert report.ok and not report.issues
        assert report.num_images == report.num_label_files > 0
        assert report.num_boxes == sum(report.class_counts.values()) > 0
    assert "0 errors" in check_dataset(data_cfg, "train").summary(data_cfg.names)


def test_problems_are_reported(tmp_path):
    cfg = make_synthetic_dataset(tmp_path, num_train=6, num_val=1, img_size=64, num_classes=3)
    labels, images = tmp_path / "labels" / "train", tmp_path / "images" / "train"

    (labels / "00000.txt").write_text("7 0.5 0.5 0.2 0.2\n")
    (labels / "00001.txt").write_text("0 1.5 0.5 0.2 0.2\n")
    (labels / "00002.txt").write_text("0 0.5 0.5 0.2\n1 a b c d\n1.5 0.5 0.5 0.1 0.1\n")
    (labels / "00003.txt").write_text(
        "0 0.5 0.5 0.0 0.2\n1 0.95 0.5 0.2 0.2\n2 0.3 0.3 0.1 0.1\n2 0.3 0.3 0.1 0.1\n"
    )
    (labels / "00004.txt").unlink()
    (labels / "ghost.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    (images / "00005.png").write_bytes(b"not an image")

    report = check_dataset(cfg, "train")
    kinds = report.kinds()
    assert not report.ok
    assert kinds["class_out_of_range"] == 1
    assert kinds["coords_not_normalized"] == 1
    assert kinds["malformed_row"] == 3
    assert kinds["zero_area_box"] == 1
    assert kinds["box_exceeds_image"] == 1
    assert kinds["duplicate_boxes"] == 1
    assert kinds["missing_label"] == 1
    assert kinds["orphan_label"] == 1
    assert kinds["unreadable_image"] == 1
    assert {i.kind for i in report.warnings} == {
        "box_exceeds_image", "duplicate_boxes", "missing_label", "orphan_label"
    }
