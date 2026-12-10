from __future__ import annotations

import torch
from torch import nn

from cvlytics.config import STRIDES, ModelConfig
from cvlytics.models.backbone import CSPBackbone
from cvlytics.models.head import DecoupledHead
from cvlytics.models.neck import PANNeck


def make_points(height: int, width: int, stride: int, like: torch.Tensor) -> torch.Tensor:
    """Cell centers of an H x W grid in input pixels, shape (H * W, 2) as (x, y)."""
    ys = (torch.arange(height, device=like.device, dtype=like.dtype) + 0.5) * stride
    xs = (torch.arange(width, device=like.device, dtype=like.dtype) + 0.5) * stride
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([grid_x.flatten(), grid_y.flatten()], dim=-1)


class Detector(nn.Module):
    """Reference anchor-free detector: CSP backbone, PAN neck, decoupled head.

    ``forward`` returns a dict, identical in train and eval mode:

    - ``cls_logits``: (B, N, num_classes) raw class logits
    - ``boxes``: (B, N, 4) decoded xyxy boxes in input pixels
    - ``points``: (N, 2) anchor point centers in input pixels
    - ``strides``: (N,) stride of each anchor point

    N is the total number of grid cells over strides 8, 16 and 32.
    """

    strides = STRIDES

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = CSPBackbone(cfg.width, cfg.depth)
        self.neck = PANNeck(self.backbone.out_channels, n=max(1, round(3 * cfg.depth)))
        self.head = DecoupledHead(self.neck.out_channels, cfg.num_classes, self.strides)
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eps, module.momentum = 1e-3, 0.03

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.neck(self.backbone(images))
        cls_all, ltrb_all, points_all, strides_all = [], [], [], []
        for (cls, ltrb), stride in zip(self.head(feats), self.strides):
            height, width = cls.shape[2:]
            cls_all.append(cls.flatten(2).transpose(1, 2))
            ltrb_all.append(ltrb.flatten(2).transpose(1, 2) * stride)
            points = make_points(height, width, stride, cls)
            points_all.append(points)
            strides_all.append(points.new_full((points.shape[0],), stride))

        points = torch.cat(points_all)
        ltrb = torch.cat(ltrb_all, dim=1)
        boxes = torch.cat([points - ltrb[..., :2], points + ltrb[..., 2:]], dim=-1)
        return {
            "cls_logits": torch.cat(cls_all, dim=1),
            "boxes": boxes,
            "points": points,
            "strides": torch.cat(strides_all),
        }

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
