"""Experiment configuration for the hybrid deepfake detector.

Centralizes every hyperparameter and dataset-partition definition that
was previously scattered across notebook cells as global variables.
Keeping them in one dataclass, loadable from a single YAML file, is what
lets an entire training run be fully specified — and reproduced — from
one config diff instead of a chain of manually-edited notebook cells.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import torch
import yaml

# ---------------------------------------------------------------------------
# Dataset partition recipes
# ---------------------------------------------------------------------------
# Phase 1 trains on a single manipulation method (BlendFace) to establish a
# baseline. Phase 2 additionally exposes the model to Wav2Lip-manipulated
# data so cross-method generalization improvement can be measured. The
# `test` batteries are intentionally identical across phases: every phase
# is scored against the same held-out set of manipulation methods and
# domains so phase-to-phase comparisons are apples-to-apples.
PHASE_CONFIGS: Dict[int, Dict[str, List[dict]]] = {
    1: {
        "train": [
            {"domain": "ff", "method": "blendface", "split": "train"},
        ],
        "test": [
            {"domain": "ff", "method": "blendface", "split": "test", "name": "BlendFace-FF"},
            {"domain": "cdf", "method": "blendface", "split": "test", "name": "BlendFace-CDF"},
            {"domain": "ff", "method": "wav2lip", "split": "test", "name": "Wav2Lip-FF"},
            {"domain": "cdf", "method": "wav2lip", "split": "test", "name": "Wav2Lip-CDF"},
            {"domain": "ff", "method": "lia", "split": "test", "name": "Lia-FF"},
            {"domain": "cdf", "method": "mcnet", "split": "test", "name": "MCNet-CDF"},
            {"domain": "ff", "method": "uniface", "split": "test", "name": "Uniface-FF"},
            {"domain": "cdf", "method": "simswap", "split": "test", "name": "SimSwap-CDF"},
            {"domain": "none", "method": "heygen", "split": "test", "name": "HeyGen"},
            {"domain": "none", "method": "deepfacelab", "split": "test", "name": "DeepFaceLab"},
        ],
    },
    2: {
        "train": [
            {"domain": "ff", "method": "blendface", "split": "train"},
            {"domain": "ff", "method": "wav2lip", "split": "train"},
        ],
        "test": [
            {"domain": "ff", "method": "blendface", "split": "test", "name": "BlendFace-FF"},
            {"domain": "cdf", "method": "blendface", "split": "test", "name": "BlendFace-CDF"},
            {"domain": "ff", "method": "wav2lip", "split": "test", "name": "Wav2Lip-FF"},
            {"domain": "cdf", "method": "wav2lip", "split": "test", "name": "Wav2Lip-CDF"},
            {"domain": "ff", "method": "lia", "split": "test", "name": "Lia-FF"},
            {"domain": "cdf", "method": "mcnet", "split": "test", "name": "MCNet-CDF"},
            {"domain": "ff", "method": "uniface", "split": "test", "name": "Uniface-FF"},
            {"domain": "cdf", "method": "simswap", "split": "test", "name": "SimSwap-CDF"},
            {"domain": "none", "method": "heygen", "split": "test", "name": "HeyGen"},
            {"domain": "none", "method": "deepfacelab", "split": "test", "name": "DeepFaceLab"},
        ],
    },
}

# Model-family registry metadata, retained from the original experiment
# script for interface parity with `DF40Dataset`. `HybridDetector` itself
# always consumes both a video clip and a middle frame regardless of
# these lists; they exist so single-modality baselines from the broader
# comparative study can plug into the same dataset/config code without
# modification.
VIDEO_MODELS: List[str] = ["r2plus1d", "3dcnn_vit", "efficientnet_bilstm"]
IMAGE_MODELS: List[str] = ["freqnet", "f3net", "spsl"]


@dataclass
class ExperimentConfig:
    """All settings required to reproduce one training run end-to-end."""

    model_name: str = "hybrid"
    training_phase: int = 2

    image_root: str = "./data/deepfakes_detection_datasets"
    json_dir: str = "./data/dataset_json_update"
    checkpoint_dir: str = "./checkpoints"

    num_frames: int = 16
    image_size: int = 256
    batch_size: int = 16
    num_epochs: int = 25
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    accumulation_steps: int = 2
    num_workers: int = 2
    seed: int = 42

    # Two-stage fine-tuning schedule: Stage 1 trains only the fusion head
    # while both pretrained backbones stay frozen; Stage 2 unfreezes their
    # last blocks at a reduced learning rate. The stage epoch counts must
    # sum to `num_epochs` for progress logging to stay accurate, though
    # early stopping may end either stage sooner.
    stage_epochs: Dict[int, int] = field(default_factory=lambda: {1: 5, 2: 20})
    early_stopping_patience: int = 5

    # Debug-only switch for validating the pipeline end-to-end on a small,
    # class-balanced slice of the data before spending GPU hours on a full
    # run. It is off by default and has no effect on reported experiments.
    smoke_test: bool = False

    def __post_init__(self) -> None:
        if self.smoke_test:
            # Shrink the schedule and redirect artifacts so a smoke run can
            # neither take long nor overwrite a real checkpoint.
            self.stage_epochs = {1: 1, 2: 1}
            self.num_epochs = 2
            self.checkpoint_dir = os.path.join(self.checkpoint_dir, "smoke_test")

    @property
    def is_video_model(self) -> bool:
        return self.model_name in VIDEO_MODELS

    @property
    def use_frequency(self) -> bool:
        return self.model_name == "freqnet"

    @property
    def phase_config(self) -> Dict[str, List[dict]]:
        return PHASE_CONFIGS[self.training_phase]

    @property
    def device(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def ensure_checkpoint_dir(self) -> None:
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def as_dict(self) -> dict:
        return asdict(self)


def load_config(path: Optional[str] = None, **overrides) -> ExperimentConfig:
    """Build an `ExperimentConfig` from defaults, an optional YAML file, and overrides.

    Args:
        path: Optional path to a YAML file whose keys match
            `ExperimentConfig` fields.
        **overrides: Keyword overrides (e.g. parsed CLI arguments). Keys
            with a `None` value are ignored, so callers can pass every CLI
            flag unconditionally without clobbering the YAML/default value
            of flags the user didn't set.

    Returns:
        A fully-populated `ExperimentConfig`.
    """
    data: dict = {}
    if path is not None:
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}

    # `stage_epochs` keys come back from YAML as strings; normalize to int
    # so `dict.items()` iteration order and lookups behave as expected.
    if "stage_epochs" in data and data["stage_epochs"] is not None:
        data["stage_epochs"] = {int(k): int(v) for k, v in data["stage_epochs"].items()}

    data.update({k: v for k, v in overrides.items() if v is not None})
    return ExperimentConfig(**data)
