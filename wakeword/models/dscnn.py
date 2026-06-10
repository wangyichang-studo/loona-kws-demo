from __future__ import annotations

import torch
from torch import nn


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DSCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        width_multiplier: float = 1.0,
        dropout: float = 0.1,
        pooling: str = "avg",
    ) -> None:
        super().__init__()
        channels = max(8, int(32 * width_multiplier))
        pooling = pooling.lower().strip()
        if pooling not in {"avg", "avgmax"}:
            raise ValueError("pooling must be 'avg' or 'avgmax'")
        self.pooling = pooling
        self.features = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            DepthwiseSeparableConv(channels, dropout),
            DepthwiseSeparableConv(channels, dropout),
            DepthwiseSeparableConv(channels, dropout),
        )
        classifier_channels = channels * 2 if pooling == "avgmax" else channels
        self.classifier = nn.Linear(classifier_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        avg = nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        if self.pooling == "avgmax":
            peak = nn.functional.adaptive_max_pool2d(x, (1, 1)).flatten(1)
            avg = torch.cat([avg, peak], dim=1)
        return self.classifier(avg)
