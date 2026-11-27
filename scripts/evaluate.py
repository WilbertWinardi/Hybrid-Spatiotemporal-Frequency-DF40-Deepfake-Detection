#!/usr/bin/env python
"""Standalone evaluation entrypoint.

Loads an existing checkpoint and tests it across every held-out set
defined for its training phase, without retraining. Model architecture
and phase are read back from the checkpoint's embedded config, so this
script only needs the dataset paths.

Example:
    python scripts/evaluate.py --checkpoint checkpoints/hybrid_phase2_best.pth --image-root ./data/deepfakes_detection_datasets --json-dir ./data/dataset_json_update
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys

_REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(_REPO_ROOT, "external"))

import torch

from deepfake_detection.config import load_config
from deepfake_detection.data.loaders import build_test_loaders
from deepfake_detection.engine.evaluator import evaluate
from deepfake_detection.models.factory import get_model
from deepfake_detection.utils.preflight import check_pretrained_weights
from deepfake_detection.utils.visualization import plot_cross_dataset_results

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

_AVG_METRIC_KEYS = ("acc", "auc", "pr_auc", "f1", "balanced_acc", "precision", "recall")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved checkpoint on all held-out test sets.")
    parser.add_argument("--config", type=str, default=None, help="Optional base YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to a *_best.pth checkpoint.")
    parser.add_argument("--image-root", type=str, default=None)
    parser.add_argument("--json-dir", type=str, default=None)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a tiny, fast pipeline check (small data slice, 2 epochs, separate output dir).",
    )
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Where to write result artifacts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(
        args.config,
        image_root=args.image_root,
        json_dir=args.json_dir,
        checkpoint_dir=args.checkpoint_dir,
        smoke_test=True if args.smoke_test else None,
    )
    device = config.device
    check_pretrained_weights()

    logger.info("Loading checkpoint: %s", args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_config = ckpt.get("config", {})

    config.model_name = ckpt_config.get("model_name", config.model_name)
    config.training_phase = ckpt_config.get("phase", config.training_phase)
    config.num_frames = ckpt_config.get("num_frames", config.num_frames)
    config.image_size = ckpt_config.get("image_size", config.image_size)
    logger.info(
        "Model: %s | Phase: %d | Epoch: %d | Val AUC: %.4f",
        config.model_name,
        config.training_phase,
        ckpt["epoch"],
        ckpt["val_auc"],
    )

    model = get_model(config.model_name, num_frames=config.num_frames, image_size=config.image_size).to(device)
    model.load_state_dict(ckpt["model_state"])

    test_loaders = build_test_loaders(config)
    use_amp = device.type == "cuda"

    results = {}
    for name, loader in test_loaders.items():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        metrics = evaluate(model, loader, device, use_amp, desc=f"Test [{name}]")
        results[name] = {k: round(v, 4) for k, v in metrics.items()}
        logger.info("%s: acc=%.2f auc=%.4f", name, metrics["acc"], metrics["auc"])

    avg_metrics = (
        {key: sum(v[key] for v in results.values()) / len(results) for key in _AVG_METRIC_KEYS}
        if results
        else {}
    )

    config.ensure_checkpoint_dir()
    results_path = os.path.join(
        config.checkpoint_dir, f"{config.model_name}_phase{config.training_phase}_results.json"
    )
    with open(results_path, "w") as f:
        json.dump(
            {
                "model": config.model_name,
                "phase": config.training_phase,
                "epoch": ckpt["epoch"],
                "best_val_auc": float(ckpt["val_auc"]),
                "avg_test_metrics": {k: round(v, 4) for k, v in avg_metrics.items()},
                "test_results": results,
            },
            f,
            indent=2,
        )
    logger.info("Results saved: %s", results_path)

    if results:
        proof_plot_path = os.path.join(
            config.checkpoint_dir, f"{config.model_name}_phase{config.training_phase}_cross_dataset.png"
        )
        plot_cross_dataset_results(results_path, config.model_name, config.training_phase, proof_plot_path)
        logger.info("Plot saved: %s", proof_plot_path)


if __name__ == "__main__":
    main()
