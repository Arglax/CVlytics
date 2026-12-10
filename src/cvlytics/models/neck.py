from __future__ import annotations

import torch
from torch import nn

from cvlytics.models.layers import ConvBNAct, CSPBlock


class PANNeck(nn.Module):
    """Path aggregation: a top-down pass followed by a bottom-up pass.

    Input and output are (P3, P4, P5) with unchanged channel counts.
    """

    def __init__(self, channels: tuple[int, int, int], n: int = 1) -> None:
        super().__init__()
        c3, c4, c5 = channels
        self.out_channels = channels
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.td4 = CSPBlock(c5 + c4, c4, n, shortcut=False)
        self.td3 = CSPBlock(c4 + c3, c3, n, shortcut=False)
        self.down3 = ConvBNAct(c3, c3, 3, 2)
        self.bu4 = CSPBlock(c3 + c4, c4, n, shortcut=False)
        self.down4 = ConvBNAct(c4, c4, 3, 2)
        self.bu5 = CSPBlock(c4 + c5, c5, n, shortcut=False)

    def forward(
        self, feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p3, p4, p5 = feats
        m4 = self.td4(torch.cat([self.upsample(p5), p4], dim=1))
        n3 = self.td3(torch.cat([self.upsample(m4), p3], dim=1))
        n4 = self.bu4(torch.cat([self.down3(n3), m4], dim=1))
        n5 = self.bu5(torch.cat([self.down4(n4), p5], dim=1))
        return n3, n4, n5
