"""Reproducibility helpers."""
from __future__ import annotations

import torch


def set_seed(seed: int) -> None:
    """Seed the global torch RNG.

    Only `torch.manual_seed` is set, matching the original experiment
    exactly: the train/validation split uses its own explicitly-seeded
    `torch.Generator` (see `data.loaders.build_train_val_loaders`), and
    no other random source (Python's `random`, NumPy's global RNG) is
    seeded or consumed anywhere in this pipeline.
    """
    torch.manual_seed(seed)
