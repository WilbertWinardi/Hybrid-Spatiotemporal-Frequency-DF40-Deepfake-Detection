"""Integration test for the full HybridDetector forward pass.

Skipped automatically unless the external F3Net dependency (see
`external/README.md`) is importable, since it requires code and
pretrained weights that are not redistributed with this repository, and
downloads the ImageNet-pretrained R(2+1)D backbone on first run.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import torch

pytest.importorskip("f3net", reason="External F3Net dependency not installed; see external/README.md")

_WEIGHTS = os.path.join("pretrained", "xception-b5690688.pth")
pytestmark = pytest.mark.skipif(
    not os.path.isfile(_WEIGHTS),
    reason="Xception weights missing; run pytest from the repo root with ./pretrained/ populated.",
)


def test_hybrid_detector_forward_shape():
    from deepfake_detection.models.hybrid_detector import HybridDetector

    model = HybridDetector(num_frames=4, img_size=64)
    model.eval()

    video = torch.randn(1, 3, 4, 64, 64)
    frame = torch.randn(1, 3, 64, 64)

    with torch.no_grad():
        logits = model(video, frame)

    assert logits.shape == (1, 1)
