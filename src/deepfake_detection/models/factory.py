"""Model registry / factory for the thesis's comparative model suite.

Only `HybridDetector` — the paper-aligned fusion architecture — is
implemented in this repository. The registry pattern is kept so
single-modality baselines from the broader comparative study (evaluated
in sibling experiments of the same thesis) can be registered here
without any change to training or evaluation code.
"""
from __future__ import annotations

import torch.nn as nn

from .hybrid_detector import HybridDetector

_MODEL_REGISTRY = {
    "hybrid": HybridDetector,
}


def get_model(model_name: str, num_frames: int = 16, image_size: int = 256) -> nn.Module:
    """Instantiate a registered model by name.

    Args:
        model_name: Key into the model registry (currently only
            ``"hybrid"``).
        num_frames: Forwarded to models with a video branch.
        image_size: Forwarded to models with an image/frequency branch.

    Raises:
        ValueError: If `model_name` is not registered.
    """
    if model_name not in _MODEL_REGISTRY:
        raise ValueError(
            f'Model "{model_name}" is not registered. Choose from: {list(_MODEL_REGISTRY)}'
        )
    if model_name == "hybrid":
        return HybridDetector(num_frames=num_frames, img_size=image_size)
    raise ValueError(f'Model "{model_name}" is registered but has no constructor branch.')
