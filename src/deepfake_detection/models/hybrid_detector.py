"""Hybrid spatio-temporal + frequency-domain deepfake detector.

Combines an R(2+1)D-18 branch (spatio-temporal motion cues) with an
F3Net FAD branch (frequency-domain artifacts) through a 2D gated-fusion
module, following the fusion formulation evaluated in the accompanying
thesis. Fusion happens at the 2D spatial feature-map level (H x W)
rather than after global pooling, so spatial correspondence between the
two modalities' artifacts is preserved instead of being diluted into two
independent feature vectors before concatenation.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.video as video_models

# External dependency: the F3Net reference implementation (Qian et al.,
# ECCV 2020) is not redistributed in this repository. See
# `external/README.md` for how to obtain it and add it to PYTHONPATH.
from f3net import F3Net

from .gated_fusion import GatedConv2d


class HybridDetector(nn.Module):
    """R(2+1)D + F3Net-FAD, fused through a 2D gated adaptive fusion module.

    Args:
        num_frames: Number of frames per input video clip. Retained for
            interface parity with the model factory; the R(2+1)D branch
            itself is agnostic to clip length.
        img_size: Spatial resolution of the frame fed to the F3Net
            branch. Must match the FAD head's configured DCT size.
        proj_dim: Common channel dimension both branches are projected to
            before fusion.
    """

    def __init__(self, num_frames: int = 16, img_size: int = 256, proj_dim: int = 256) -> None:
        super().__init__()

        # -- Branch 1: R(2+1)D (spatio-temporal) --------------------------
        r2plus1d = video_models.r2plus1d_18(
            weights=video_models.R2Plus1D_18_Weights.KINETICS400_V1
        )
        # Drop the pooling and FC head so the branch output stays a 2D
        # spatial feature map instead of a pooled vector.
        self.r2plus1d_feat = nn.Sequential(*list(r2plus1d.children())[:-2])
        self.r2_conv = nn.Conv2d(512, proj_dim, kernel_size=1)

        # -- Branch 2: F3Net FAD (frequency) ------------------------------
        f3net_full = F3Net(
            num_classes=1,
            img_width=img_size,
            img_height=img_size,
            mode="FAD",
        )
        self.fad_head = f3net_full.FAD_head
        self.fad_xcep_feat = f3net_full.FAD_xcep
        self.f3_conv = nn.Conv2d(2048, proj_dim, kernel_size=1)

        # -- Adaptive feature fusion (2D gated) ---------------------------
        self.gated_fusion = GatedConv2d(
            in_channels=proj_dim * 2, out_channels=proj_dim, kernel_size=3, padding=1
        )

        # -- Classifier head -----------------------------------------------
        self.classifier = nn.Sequential(
            nn.Linear(proj_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 1),
        )

    def _extract_f3net_feat(self, x: torch.Tensor) -> torch.Tensor:
        """Extract F3Net's frequency features as a 2D spatial map, shape (B, 2048, h, w)."""
        fea = self.fad_head(x)
        fea = self.fad_xcep_feat.features(fea)
        return torch.relu(fea)

    def forward(self, video: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        """
        Args:
            video: (B, 3, T, H, W) clip for the R(2+1)D branch.
            frame: (B, 3, H, W) middle frame for the F3Net branch.

        Returns:
            Raw classification logits of shape (B, 1).
        """
        # 1. Spatio-temporal features.
        r2_raw = self.r2plus1d_feat(video)  # (B, 512, T, H_r2, W_r2)
        # Average over time so the sequence collapses into a single 2D
        # spatial representation.
        r2_spatial = torch.mean(r2_raw, dim=2)  # (B, 512, H_r2, W_r2)
        r2_feat = self.r2_conv(r2_spatial)  # (B, proj_dim, H_r2, W_r2)

        # 2. Frequency-domain features.
        f3_raw = self._extract_f3net_feat(frame)  # (B, 2048, H_f3, W_f3)
        f3_feat = self.f3_conv(f3_raw)  # (B, proj_dim, H_f3, W_f3)

        # 3. Align spatial resolution between the two branches before fusion.
        if r2_feat.shape[-2:] != f3_feat.shape[-2:]:
            r2_feat = F.interpolate(
                r2_feat, size=f3_feat.shape[-2:], mode="bilinear", align_corners=False
            )

        # 4. Gated feature fusion.
        combined_2d = torch.cat([r2_feat, f3_feat], dim=1)  # (B, 2*proj_dim, h, w)
        f_mixture = self.gated_fusion(combined_2d)  # (B, proj_dim, h, w)

        # Residual connection to keep gradient propagation stable.
        f_out = f_mixture + r2_feat

        # 5. Global average pooling after gated filtering.
        f_pool = F.adaptive_avg_pool2d(f_out, (1, 1)).flatten(1)  # (B, proj_dim)

        return self.classifier(f_pool)
