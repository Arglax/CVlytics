from __future__ import annotations

import torch
from torch import nn

from cvlytics.models.layers import SPPF, ConvBNAct, CSPBlock, make_divisible

BASE_CHANNELS = (64, 128, 256, 512, 1024)
BASE_DEPTHS = (3, 6, 6, 3)


class CSPBackbone(nn.Module):
    """Five stride-2 stages. Returns the stride 8, 16 and 32 feature maps (P3, P4, P5)."""

    def __init__(self, width: float, depth: float) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = (make_divisible(c * width) for c in BASE_CHANNELS)
        n1, n2, n3, n4 = (max(1, round(n * depth)) for n in BASE_DEPTHS)
        self.out_channels = (c3, c4, c5)

        self.stem = ConvBNAct(3, c1, 3, 2)
        self.stage1 = nn.Sequential(ConvBNAct(c1, c2, 3, 2), CSPBlock(c2, c2, n1))
        self.stage2 = nn.Sequential(ConvBNAct(c2, c3, 3, 2), CSPBlock(c3, c3, n2))
        self.stage3 = nn.Sequential(ConvBNAct(c3, c4, 3, 2), CSPBlock(c4, c4, n3))
        self.stage4 = nn.Sequential(ConvBNAct(c4, c5, 3, 2), CSPBlock(c5, c5, n4), SPPF(c5, c5))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p3 = self.stage2(self.stage1(self.stem(x)))
        p4 = self.stage3(p3)
        p5 = self.stage4(p4)
        return p3, p4, p5
