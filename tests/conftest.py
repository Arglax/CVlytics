from __future__ import annotations

import pytest
import torch

from cvlytics import DataConfig, ModelConfig
from cvlytics.models import Detector
from cvlytics.utils.synthetic import make_synthetic_dataset

IMG_SIZE = 128
NUM_CLASSES = 3


@pytest.fixture(scope="session")
def data_cfg(tmp_path_factory) -> DataConfig:
    """A tiny synthetic YOLO dataset: 8 train and 4 val images at 128x128."""
    root = tmp_path_factory.mktemp("synthetic")
    return make_synthetic_dataset(root, num_train=8, num_val=4, img_size=IMG_SIZE,
                                  num_classes=NUM_CLASSES, seed=0)


@pytest.fixture()
def detector() -> Detector:
    torch.manual_seed(0)
    return Detector(ModelConfig.preset("nano", num_classes=NUM_CLASSES))
