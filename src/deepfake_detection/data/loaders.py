"""Dataset/DataLoader construction for a given experiment configuration."""
from __future__ import annotations

import logging
import multiprocessing
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, random_split

from ..config import ExperimentConfig
from .df40_dataset import DF40Dataset, get_transforms

logger = logging.getLogger(__name__)

_TRAIN_VAL_SPLIT_RATIO = 0.9
_SMOKE_TRAIN_SAMPLES = 160
_SMOKE_TEST_SAMPLES = 32


def _multiprocessing_context(num_workers: int):
    if num_workers == 0:
        return None
    return "fork" if "fork" in multiprocessing.get_all_start_methods() else None


def _limit_for_smoke_test(dataset, n_samples: int):
    if len(dataset) <= n_samples:
        return dataset
    indices = np.linspace(0, len(dataset) - 1, n_samples, dtype=int).tolist()
    return Subset(dataset, indices)


def build_train_val_loaders(config: ExperimentConfig) -> Tuple[DataLoader, DataLoader]:
    train_transform, _val_transform = get_transforms(config.image_size, augment=True)

    logger.info("Loading TRAINING dataset (Phase %d)...", config.training_phase)
    full_train_dataset = DF40Dataset(
        json_dir=config.json_dir,
        image_root=config.image_root,
        configs=config.phase_config["train"],
        is_video=config.is_video_model,
        num_frames=config.num_frames,
        image_size=config.image_size,
        transform=train_transform,
        use_frequency=config.use_frequency,
    )

    if config.smoke_test:
        full_train_dataset = _limit_for_smoke_test(full_train_dataset, _SMOKE_TRAIN_SAMPLES)

    train_size = int(_TRAIN_VAL_SPLIT_RATIO * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    train_set, internal_val_set = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(config.seed),
    )
    logger.info("Train: %d | Internal Val: %d", len(train_set), len(internal_val_set))

    persistent = config.num_workers > 0
    mp_context = _multiprocessing_context(config.num_workers)

    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=persistent,
        multiprocessing_context=mp_context,
    )
    val_loader = DataLoader(
        internal_val_set,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
        persistent_workers=persistent,
        multiprocessing_context=mp_context,
    )
    return train_loader, val_loader


def build_test_loaders(config: ExperimentConfig) -> Dict[str, DataLoader]:
    _train_transform, val_transform = get_transforms(config.image_size, augment=True)

    logger.info("Loading TEST datasets...")
    persistent = False
    mp_context = _multiprocessing_context(config.num_workers)

    test_loaders: Dict[str, DataLoader] = {}
    for test_cfg in config.phase_config["test"]:
        cfg_copy = [{"domain": test_cfg["domain"], "method": test_cfg["method"], "split": test_cfg["split"]}]
        try:
            ds = DF40Dataset(
                json_dir=config.json_dir,
                image_root=config.image_root,
                configs=cfg_copy,
                is_video=config.is_video_model,
                num_frames=config.num_frames,
                image_size=config.image_size,
                transform=val_transform,
                use_frequency=config.use_frequency,
            )
            if config.smoke_test:
                ds = _limit_for_smoke_test(ds, _SMOKE_TEST_SAMPLES)
            if len(ds) > 0:
                test_loaders[test_cfg["name"]] = DataLoader(
                    ds,
                    batch_size=config.batch_size,
                    shuffle=False,
                    num_workers=config.num_workers,
                    pin_memory=True,
                    persistent_workers=persistent,
                    multiprocessing_context=mp_context,
                )
                logger.info("%s: %d samples", test_cfg["name"], len(ds))
            else:
                logger.warning("%s: 0 samples — skipped", test_cfg["name"])
        except Exception as exc:  # noqa: BLE001 - isolates one bad test set from the rest
            logger.error("%s: error — %s", test_cfg["name"], exc)

    logger.info("Total test sets available: %d", len(test_loaders))
    return test_loaders
