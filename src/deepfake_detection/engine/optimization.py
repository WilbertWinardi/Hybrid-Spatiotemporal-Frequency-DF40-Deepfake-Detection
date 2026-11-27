"""Two-stage fine-tuning schedule: parameter freezing and optimizer construction.

Both pretrained backbones (R(2+1)D and F3Net's Xception) are frozen for
an initial "head warm-up" stage so the randomly-initialized fusion and
classifier layers converge to a sane starting point before any gradient
reaches the backbones. Stage 2 then unfreezes each backbone's last block
at a reduced learning rate, which limits catastrophic forgetting of the
pretrained representations while still allowing task-specific
adaptation.
"""
from __future__ import annotations

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def freeze_backbone(model: nn.Module, model_name: str) -> None:
    """Freeze both pretrained backbones for Stage 1 (head-only) training."""
    if model_name == "hybrid":
        for param in model.r2plus1d_feat.parameters():
            param.requires_grad = False
        for _name, param in model.fad_xcep_feat.named_parameters():
            param.requires_grad = False
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info("[Stage 1] Trainable parameters: %d", trainable)


def unfreeze_last_layers(model: nn.Module, model_name: str) -> None:
    """Unfreeze each backbone's final block for Stage 2 fine-tuning."""
    if model_name == "hybrid":
        # `nn.Sequential` re-indexes children numerically, so what was
        # `layer4` in the original R(2+1)D backbone surfaces under the
        # "4." prefix here.
        for name, param in model.r2plus1d_feat.named_parameters():
            if "layer4" in name or name.startswith("4."):
                param.requires_grad = True
        unfreeze_keys = ["block12", "conv3", "bn3", "conv4", "bn4"]
        for name, param in model.fad_xcep_feat.named_parameters():
            if any(k in name for k in unfreeze_keys):
                param.requires_grad = True
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info("[Stage 2] Trainable parameters: %d", trainable)


def get_optimizer_for_stage(
    model: nn.Module,
    model_name: str,
    stage: int,
    base_lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Build the AdamW optimizer for the given fine-tuning stage.

    Stage 1 uses a single parameter group over whatever is currently
    trainable (i.e. the fusion + classifier head). Stage 2 splits
    parameters into head and backbone groups so newly-unfrozen backbone
    layers train at one tenth of the head's learning rate — aggressive
    enough to adapt, gentle enough not to erase the pretrained features.

    Args:
        model: The model instance.
        model_name: Registry key, used to select the stage-2
            parameter-grouping strategy. Branches for baselines outside
            this repository's registry (``f3net``, ``3dcnn_vit``) are
            retained verbatim from the original experiment script for
            forward compatibility with the thesis's broader comparative
            model suite; they are unreachable while only ``hybrid`` is
            registered in `models.factory`.
        stage: 1 or 2.
        base_lr: Learning rate for the head parameter group.
        weight_decay: AdamW weight decay, applied uniformly for strong L2
            regularization against cross-domain overfitting.

    Raises:
        ValueError: If `stage` is not 1 or 2.
    """
    if stage == 1:
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=base_lr, weight_decay=weight_decay)

    if stage == 2:
        if model_name == "f3net":
            head_params = [
                p for n, p in model.named_parameters() if p.requires_grad and "FAD_xcep" not in n
            ]
            backbone_params = [
                p for n, p in model.named_parameters() if p.requires_grad and "FAD_xcep" in n
            ]
            return torch.optim.AdamW(
                [
                    {"params": head_params, "lr": base_lr},
                    {"params": backbone_params, "lr": base_lr * 0.1},
                ],
                weight_decay=weight_decay,
            )

        if model_name == "3dcnn_vit":
            cnn_keys = ["cnn3d", "gap"]
            transformer_keys = ["transformer", "cls_token", "proj"]
            head_keys = ["classifier"]
            cnn_params = [
                p for n, p in model.named_parameters() if p.requires_grad and any(k in n for k in cnn_keys)
            ]
            transformer_params = [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and any(k in n for k in transformer_keys)
            ]
            head_params = [
                p for n, p in model.named_parameters() if p.requires_grad and any(k in n for k in head_keys)
            ]
            return torch.optim.AdamW(
                [
                    {"params": head_params, "lr": base_lr},
                    {"params": transformer_params, "lr": base_lr * 0.5},
                    {"params": cnn_params, "lr": base_lr * 0.1},
                ],
                weight_decay=weight_decay,
            )

        if model_name == "hybrid":
            proj_attn_keys = ["r2_conv", "f3_conv", "gated_fusion", "classifier", "fad_head"]
            head_params = [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and any(k in n for k in proj_attn_keys)
            ]
            backbone_params = [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and not any(k in n for k in proj_attn_keys)
            ]
            return torch.optim.AdamW(
                [
                    {"params": head_params, "lr": base_lr},
                    {"params": backbone_params, "lr": base_lr * 0.1},
                ],
                weight_decay=weight_decay,
            )

        head_keys = ["fc", "classifier", "fusion", "bilstm"]
        head_params = [
            p for n, p in model.named_parameters() if p.requires_grad and any(k in n for k in head_keys)
        ]
        backbone_params = [
            p for n, p in model.named_parameters() if p.requires_grad and not any(k in n for k in head_keys)
        ]
        return torch.optim.AdamW(
            [
                {"params": head_params, "lr": base_lr},
                {"params": backbone_params, "lr": base_lr * 0.1},
            ],
            weight_decay=weight_decay,
        )

    raise ValueError(f"Unsupported fine-tuning stage: {stage}")
