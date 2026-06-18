"""A small CIFAR-10 CNN.

Design notes:
- GroupNorm is used instead of BatchNorm so the model is Opacus/DP-SGD compatible
  (BatchNorm mixes information across a batch and is rejected by Opacus).
- A global-average-pooling head keeps the parameter count low (~57k), which keeps
  homomorphic-encrypted aggregation tractable (fewer CKKS chunks per update).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


def _block(in_ch: int, out_ch: int, groups: int = 8) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(num_groups=min(groups, out_ch), num_channels=out_ch),
        nn.ReLU(inplace=False),  # inplace ops break Opacus per-sample-grad hooks
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            _block(3, 32),    # 32x16x16
            _block(32, 64),   # 64x8x8
            _block(64, 64),   # 64x4x4
        )
        self.pool = nn.AdaptiveAvgPool2d(1)  # 64x1x1
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def build_model(cfg: Dict) -> nn.Module:
    name = cfg.get("name", "cnn")
    if name != "cnn":
        raise ValueError(f"Unknown model '{name}'")
    return SmallCNN(num_classes=cfg.get("num_classes", 10))
