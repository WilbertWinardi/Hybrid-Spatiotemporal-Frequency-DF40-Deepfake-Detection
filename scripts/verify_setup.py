#!/usr/bin/env python
"""Check a local setup against the reference values of the thesis experiment.

Compares quantities recorded during the reported Phase 2 run with what this
repository builds from your local DF40 copy, without any training and
without a GPU: dataset composition (sample counts per train/validation/test
set) and model structure (total, initially trainable, and Stage-1 trainable
parameter counts). A mismatch means the data paths, JSON indices, external
model files, or model code differ from the experiment behind the reported
results, so it is worth running once before a full training run.

Example:
    python scripts/verify_setup.py --image-root ./data/deepfakes_detection_datasets --json-dir ./data/dataset_json_update
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

_REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(_REPO_ROOT, "external"))

from deepfake_detection.config import load_config
from deepfake_detection.data.loaders import build_test_loaders, build_train_val_loaders
from deepfake_detection.engine.optimization import freeze_backbone
from deepfake_detection.models.factory import get_model
from deepfake_detection.utils.preflight import check_pretrained_weights
from deepfake_detection.utils.seeding import set_seed

# Reference values recorded during the reported Phase 2 experiment.
EXPECTED_TRAIN = {"train": 2577, "val": 287}
EXPECTED_TEST = {
    "BlendFace-FF": 280,
    "BlendFace-CDF": 818,
    "Wav2Lip-FF": 280,
    "Wav2Lip-CDF": 844,
    "Lia-FF": 280,
    "MCNet-CDF": 825,
    "Uniface-FF": 280,
    "SimSwap-CDF": 819,
    "HeyGen": 101,
    "DeepFaceLab": 149,
}
EXPECTED_PARAMS = {"total": 55_799_783, "trainable_initial": 55_406_567, "trainable_stage1": 3_294_849}

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")


def _report(rows: list, name: str, expected: int, actual: int) -> None:
    rows.append((name, expected, actual, expected == actual))


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a local setup against the reference experiment.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--image-root", type=str, default=None)
    parser.add_argument("--json-dir", type=str, default=None)
    parser.add_argument("--skip-data", action="store_true", help="Only check model parameter counts.")
    parser.add_argument("--skip-model", action="store_true", help="Only check dataset sample counts.")
    args = parser.parse_args()

    config = load_config(
        args.config, image_root=args.image_root, json_dir=args.json_dir, training_phase=2
    )
    rows: list = []

    if not args.skip_data:
        train_loader, val_loader = build_train_val_loaders(config)
        _report(rows, "train split", EXPECTED_TRAIN["train"], len(train_loader.dataset))
        _report(rows, "internal val split", EXPECTED_TRAIN["val"], len(val_loader.dataset))
        test_loaders = build_test_loaders(config)
        for name, expected in EXPECTED_TEST.items():
            actual = len(test_loaders[name].dataset) if name in test_loaders else 0
            _report(rows, f"test: {name}", expected, actual)

    if not args.skip_model:
        check_pretrained_weights()
        set_seed(config.seed)
        model = get_model(config.model_name, num_frames=config.num_frames, image_size=config.image_size)
        _report(rows, "params: total", EXPECTED_PARAMS["total"], sum(p.numel() for p in model.parameters()))
        _report(
            rows,
            "params: trainable (initial)",
            EXPECTED_PARAMS["trainable_initial"],
            sum(p.numel() for p in model.parameters() if p.requires_grad),
        )
        freeze_backbone(model, config.model_name)
        _report(
            rows,
            "params: trainable (stage 1)",
            EXPECTED_PARAMS["trainable_stage1"],
            sum(p.numel() for p in model.parameters() if p.requires_grad),
        )

    width = max(len(r[0]) for r in rows) if rows else 10
    print(f"{'check':<{width}}  {'expected':>12}  {'actual':>12}  status")
    for name, expected, actual, ok in rows:
        print(f"{name:<{width}}  {expected:>12,}  {actual:>12,}  {'OK' if ok else 'MISMATCH'}")

    failed = [r for r in rows if not r[3]]
    print(f"\n{len(rows) - len(failed)}/{len(rows)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
