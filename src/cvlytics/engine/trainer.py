from __future__ import annotations

import copy
import math
import time
from collections import defaultdict
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler

from cvlytics.config import LossConfig, PredictConfig, TrainConfig
from cvlytics.engine.checkpoint import read_checkpoint, save_checkpoint
from cvlytics.engine.logging import CSVLogger, get_logger
from cvlytics.engine.validator import validate
from cvlytics.models.detector import Detector
from cvlytics.models.loss import DetectionLoss
from cvlytics.utils.seed import resolve_device

RESULT_FIELDS = (
    "epoch", "train_loss", "train_box_loss", "train_cls_loss",
    "val_loss", "val_box_loss", "val_cls_loss", "map50_95", "map50", "lr", "seconds",
)


class ModelEMA:
    """Exponential moving average of the weights, with a decay warmup."""

    def __init__(self, model: nn.Module, decay: float, ramp_steps: int = 2000) -> None:
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay, self.ramp_steps, self.updates = decay, ramp_steps, 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        decay = self.decay * (1 - math.exp(-self.updates / self.ramp_steps))
        source = model.state_dict()
        for name, value in self.model.state_dict().items():
            if value.dtype.is_floating_point:
                value.mul_(decay).add_(source[name].detach(), alpha=1 - decay)
            else:
                value.copy_(source[name])


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """Weight decay applies to conv/linear weights only, not to biases or normalization."""
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim <= 1]
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.momentum, 0.999))
    return torch.optim.SGD(groups, lr=cfg.lr, momentum=cfg.momentum, nesterov=True)


def lr_factor(step: int, total_steps: int, warmup_steps: int, final_ratio: float) -> float:
    """Linear warmup, then cosine decay from 1 to ``final_ratio``."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return final_ratio + (1 - final_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


class Trainer:
    """Single-device training loop with mixed precision, EMA, LR scheduling and checkpoints."""

    def __init__(
        self,
        model: Detector,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        cfg: TrainConfig,
        names: list[str],
        loss_cfg: LossConfig | None = None,
        predict_cfg: PredictConfig | None = None,
    ) -> None:
        self.cfg = cfg
        self.names = names
        self.predict_cfg = predict_cfg or PredictConfig()
        self.train_loader, self.val_loader = train_loader, val_loader

        self.device = resolve_device(cfg.device)
        self.amp = cfg.amp and self.device.type == "cuda"

        self.model = model.to(self.device)
        if loss_cfg is None:
            loss_cfg = LossConfig(box_weight=cfg.box_loss_weight, cls_weight=cfg.cls_loss_weight)
        self.criterion = DetectionLoss(model.cfg.num_classes, loss_cfg)
        self.optimizer = build_optimizer(self.model, cfg)
        self.total_steps = cfg.epochs * len(train_loader)
        warmup = min(cfg.warmup_steps, self.total_steps // 2)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lambda step: lr_factor(step, self.total_steps, warmup, cfg.final_lr_ratio),
        )
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp)
        self.ema = ModelEMA(self.model, cfg.ema_decay) if cfg.use_ema else None

        self.logger = get_logger()
        self.csv = CSVLogger(
            cfg.out_dir / "results.csv", RESULT_FIELDS, append=cfg.resume is not None
        )
        self.global_step = 0
        self.start_epoch = 0
        self.best_map = -1.0
        self.history: list[dict[str, float]] = []
        if cfg.resume is not None:
            self.load_state(read_checkpoint(cfg.resume))

    @property
    def eval_model(self) -> Detector:
        """The weights used for validation and checkpoints: EMA if enabled."""
        return self.ema.model if self.ema else self.model

    def state(self, epoch: int) -> dict[str, Any]:
        """Everything needed to continue training after ``epoch`` completed epochs."""
        return {
            "epoch": epoch,
            "global_step": self.global_step,
            "best_map": self.best_map,
            "model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "ema_updates": self.ema.updates if self.ema else 0,
        }

    def load_state(self, checkpoint: dict[str, Any]) -> None:
        """Restore a run from a ``last.pt`` checkpoint dict."""
        state = checkpoint.get("trainer")
        if state is None:
            raise ValueError("checkpoint has no trainer state; resume needs a last.pt file")
        if state["epoch"] >= self.cfg.epochs:
            raise ValueError(f"run already finished {state['epoch']} of {self.cfg.epochs} epochs")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        if self.ema:
            self.ema.model.load_state_dict(checkpoint["state_dict"])
            self.ema.updates = state["ema_updates"]
        self.start_epoch = state["epoch"]
        self.global_step = state["global_step"]
        self.best_map = state["best_map"]

    def train_step(self, batch: dict[str, Any]) -> dict[str, float]:
        """One optimizer update. Returns the loss components as floats."""
        self.model.train()
        images = batch["images"].to(self.device, non_blocking=True)
        targets = batch["targets"].to(self.device)

        with torch.autocast(self.device.type, enabled=self.amp):
            outputs = self.model(images)
        loss, parts = self.criterion(outputs, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {self.global_step}: {parts}")

        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        # GradScaler skips the optimizer step, and lowers its scale, on non-finite gradients.
        if self.scaler.get_scale() >= scale:
            self.scheduler.step()
        if self.ema:
            self.ema.update(self.model)
        self.global_step += 1
        return parts

    def train_one_epoch(self, epoch: int) -> dict[str, float]:
        sums: dict[str, float] = defaultdict(float)
        for i, batch in enumerate(self.train_loader, start=1):
            parts = self.train_step(batch)
            for key, value in parts.items():
                sums[key] += value
            if i % self.cfg.log_interval == 0 or i == len(self.train_loader):
                self.logger.info(
                    f"epoch {epoch + 1}/{self.cfg.epochs} step {i}/{len(self.train_loader)} "
                    f"loss {sums['loss'] / i:.4f} box {sums['box_loss'] / i:.4f} "
                    f"cls {sums['cls_loss'] / i:.4f} lr {self.optimizer.param_groups[0]['lr']:.5f}"
                )
        return {f"train_{key}": value / len(self.train_loader) for key, value in sums.items()}

    def validate(self) -> dict[str, float]:
        if self.val_loader is None:
            return {}
        return validate(
            self.eval_model, self.val_loader, self.device, self.model.cfg.num_classes,
            self.predict_cfg, self.criterion, self.amp,
        )

    def close_mosaic(self, epoch: int) -> bool:
        """Switch off Mosaic/MixUp for the last ``close_mosaic_epochs`` epochs.

        Returns True when this call switched them off. Persistent workers hold their own copy
        of the dataset, so the loader is rebuilt to pick up the change.
        """
        dataset = self.train_loader.dataset
        closing = self.cfg.close_mosaic_epochs > 0 and (
            epoch >= self.cfg.epochs - self.cfg.close_mosaic_epochs
        )
        active = getattr(dataset, "mosaic", 0.0) > 0 or getattr(dataset, "mixup", 0.0) > 0
        if not (closing and active and hasattr(dataset, "set_mosaic")):
            return False
        dataset.set_mosaic(False)
        loader = self.train_loader
        if loader.num_workers > 0:
            self.train_loader = DataLoader(
                dataset,
                batch_size=loader.batch_size,
                shuffle=isinstance(loader.sampler, RandomSampler),
                num_workers=loader.num_workers,
                collate_fn=loader.collate_fn,
                pin_memory=loader.pin_memory,
                drop_last=loader.drop_last,
                persistent_workers=loader.persistent_workers,
                multiprocessing_context=loader.multiprocessing_context,
            )
            del loader
        self.logger.info(f"epoch {epoch + 1}: mosaic and mixup closed for the final epochs")
        return True

    def fit(self) -> list[dict[str, float]]:
        """Train up to ``cfg.epochs`` epochs. Writes results.csv, last.pt and best.pt."""
        self.logger.info(
            f"training on {self.device} (amp={'on' if self.amp else 'off'}), "
            f"{self.model.num_parameters() / 1e6:.2f}M parameters, {self.total_steps} steps"
        )
        for epoch in range(self.start_epoch, self.cfg.epochs):
            self.close_mosaic(epoch)
            started = time.perf_counter()
            row: dict[str, float] = {"epoch": epoch + 1}
            row.update(self.train_one_epoch(epoch))
            if (epoch + 1) % self.cfg.val_interval == 0 or epoch + 1 == self.cfg.epochs:
                metrics = self.validate()
                row.update(metrics)
                if metrics:
                    self.logger.info(
                        f"epoch {epoch + 1} val: mAP50-95 {metrics['map50_95']:.4f} "
                        f"mAP50 {metrics['map50']:.4f} loss {metrics['val_loss']:.4f}"
                    )
            row["lr"] = self.optimizer.param_groups[0]["lr"]
            row["seconds"] = round(time.perf_counter() - started, 2)
            self.history.append(row)
            self.csv.log(row)

            extra = {"epoch": epoch + 1, "metrics": row}
            if row.get("map50_95", 0.0) > self.best_map:
                self.best_map = row.get("map50_95", 0.0)
                save_checkpoint(self.cfg.out_dir / "best.pt", self.eval_model, self.names, **extra)
            save_checkpoint(
                self.cfg.out_dir / "last.pt", self.eval_model, self.names,
                trainer=self.state(epoch + 1), **extra,
            )
        return self.history
