from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from cvlytics.config import ModelConfig
from cvlytics.models.detector import Detector

CHECKPOINT_FORMAT = "cvlytics"


def save_checkpoint(
    path: str | Path, model: Detector, names: list[str], **extra: Any
) -> Path:
    """Save weights with everything needed to rebuild the model. Only plain types are stored."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "model_cfg": model.cfg.model_dump(),
            "names": list(names),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            **extra,
        },
        path,
    )
    return path


def read_checkpoint(path: str | Path) -> dict[str, Any]:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a CVlytics checkpoint")
    return checkpoint


def load_checkpoint(path: str | Path) -> tuple[Detector, list[str], dict[str, Any]]:
    """Return the rebuilt model (on CPU, eval mode), class names and the raw checkpoint dict."""
    checkpoint = read_checkpoint(path)
    model = Detector(ModelConfig.model_validate(checkpoint["model_cfg"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint["names"], checkpoint
