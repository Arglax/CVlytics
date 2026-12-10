from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from cvlytics.models.layers import ConvBNAct


class DecoupledHead(nn.Module):
    """Anchor-free head with separate classification and box branches per level.

    For every level it returns class logits (B, num_classes, H, W) and positive
    left/top/right/bottom distances (B, 4, H, W) measured in units of that level's stride.
    """

    def __init__(self, channels: tuple[int, ...], num_classes: int, prior: float = 0.01) -> None:
        super().__init__()
        hidden = channels[0]
        self.cls_branches = nn.ModuleList()
        self.box_branches = nn.ModuleList()
        for c in channels:
            self.cls_branches.append(
                nn.Sequential(
                    ConvBNAct(c, hidden, 3), ConvBNAct(hidden, hidden, 3),
                    nn.Conv2d(hidden, num_classes, 1),
                )
            )
            self.box_branches.append(
                nn.Sequential(
                    ConvBNAct(c, hidden, 3), ConvBNAct(hidden, hidden, 3), nn.Conv2d(hidden, 4, 1)
                )
            )
        for cls_branch, box_branch in zip(self.cls_branches, self.box_branches):
            nn.init.constant_(cls_branch[-1].bias, -math.log((1 - prior) / prior))
            nn.init.constant_(box_branch[-1].bias, 1.0)

    def forward(self, feats: tuple[torch.Tensor, ...]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [
            (cls_branch(x), F.softplus(box_branch(x)))
            for x, cls_branch, box_branch in zip(feats, self.cls_branches, self.box_branches)
        ]
