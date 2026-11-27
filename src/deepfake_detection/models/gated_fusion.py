"""Gated 2D convolution used to fuse spatio-temporal and frequency features."""
from __future__ import annotations

import torch
import torch.nn as nn


class GatedConv2d(nn.Module):
    """Gated convolution implementing the paper's gated-fusion formulation.

    Acts as a spatial soft-attention mechanism that learns to localize
    manipulation artifacts on the face before the fused feature map is
    pooled, rather than blending the two modalities uniformly across all
    spatial positions.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, padding: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * 2, kernel_size, padding=padding)
        self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        # Split the doubled channel dimension symmetrically into a gate
        # half and a feature half.
        gates, features = torch.chunk(out, 2, dim=1)
        # Paper formulation: sigmoid(W_gates) * relu(W_features).
        gated_out = torch.sigmoid(gates) * torch.relu(features)
        return self.norm(gated_out)
