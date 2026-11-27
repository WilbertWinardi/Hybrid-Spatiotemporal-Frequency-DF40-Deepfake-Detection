"""Lightweight sanity checks.

These tests intentionally avoid anything that needs the DF40 dataset,
network access, or the external F3Net/pretrained-weight dependency, so
they can run in any CI environment. `HybridDetector`'s forward pass is
an integration concern covered separately (see `test_hybrid_detector.py`)
since it requires the F3Net external dependency described in
`external/README.md`.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch

from deepfake_detection.config import PHASE_CONFIGS, ExperimentConfig, load_config
from deepfake_detection.models.gated_fusion import GatedConv2d


def test_gated_conv2d_output_shape():
    layer = GatedConv2d(in_channels=8, out_channels=4, kernel_size=3, padding=1)
    x = torch.randn(2, 8, 16, 16)
    out = layer(x)
    assert out.shape == (2, 4, 16, 16)


def test_gated_conv2d_gate_is_non_negative_before_batchnorm():
    # Sanity check on the gating formulation: sigmoid(gate) * relu(feature)
    # is non-negative everywhere prior to batch normalization.
    layer = GatedConv2d(in_channels=4, out_channels=2)
    x = torch.randn(1, 4, 8, 8)
    with torch.no_grad():
        pre_norm = layer.conv(x)
        gates, features = torch.chunk(pre_norm, 2, dim=1)
        gated = torch.sigmoid(gates) * torch.relu(features)
    assert torch.all(gated >= 0)


def test_config_defaults_match_thesis_setup():
    cfg = ExperimentConfig()
    assert cfg.model_name == "hybrid"
    assert cfg.num_frames == 16
    assert cfg.image_size == 256
    assert cfg.stage_epochs == {1: 5, 2: 20}
    assert sum(cfg.stage_epochs.values()) == cfg.num_epochs


def test_phase_configs_have_symmetric_test_batteries():
    assert set(PHASE_CONFIGS.keys()) == {1, 2}
    phase1_names = {t["name"] for t in PHASE_CONFIGS[1]["test"]}
    phase2_names = {t["name"] for t in PHASE_CONFIGS[2]["test"]}
    assert phase1_names == phase2_names
    assert len(phase1_names) == 10


def test_load_config_overrides_take_precedence_over_defaults():
    cfg = load_config(path=None, batch_size=32, seed=None)
    assert cfg.batch_size == 32
    assert cfg.seed == 42  # untouched by the `None` override


def test_smoke_test_shrinks_schedule_and_isolates_artifacts():
    cfg = ExperimentConfig(smoke_test=True, checkpoint_dir="./checkpoints")
    assert cfg.stage_epochs == {1: 1, 2: 1}
    assert cfg.num_epochs == 2
    assert os.path.basename(cfg.checkpoint_dir) == "smoke_test"


def test_default_config_is_unaffected_by_smoke_test_option():
    cfg = ExperimentConfig()
    assert cfg.smoke_test is False
    assert cfg.checkpoint_dir == "./checkpoints"
