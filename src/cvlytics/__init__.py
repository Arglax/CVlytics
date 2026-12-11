"""CVlytics: a clean, modular, MIT-licensed object detection framework."""

from cvlytics.api import Detections, Model
from cvlytics.config import (
    DataConfig,
    ExportConfig,
    LossConfig,
    ModelConfig,
    PredictConfig,
    TrainConfig,
)

__version__ = "0.2.0"

__all__ = [
    "DataConfig",
    "Detections",
    "ExportConfig",
    "LossConfig",
    "Model",
    "ModelConfig",
    "PredictConfig",
    "TrainConfig",
    "__version__",
]
