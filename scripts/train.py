#!/usr/bin/env python
"""
Train the hybrid deepfake detector.

python scripts/train.py --config configs/default.yaml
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

from deepfake_detection.config import ExperimentConfig, load_config
from deepfake_detection.data.loaders import build_test_loaders, build_train_val_loaders
from deepfake_detection.engine.evaluator import evaluate
from deepfake_detection.engine.trainer import train
from deepfake_detection.models.factory import get_model
from deepfake_detection.utils.seeding import set_seed
from deepfake_detection.utils.preflight import check_pretrained_weights
from deepfake_detection.utils.visualization import plot_cross_dataset_results, plot_training_history

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

_AVG_METRIC_KEYS = ("acc", "auc", "pr_auc", "f1", "balanced_acc", "precision", "recall")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the hybrid deepfake detector.")
    parser.add_argument("--config", type=str, default=None, help="Path to a YAML config file.")
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--training-phase", type=int, default=None)
    parser.add_argument("--image-root", type=str, default=None)
    parser.add_argument("--json-dir", type=str, default=None)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a tiny, fast pipeline check (small data slice, 2 epochs, separate output dir).",
    )
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--num-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def _average_metrics(results: dict) -> dict:
    if not results:
        return {}
    return {key: sum(v[key] for v in results.values()) / len(results) for key in _AVG_METRIC_KEYS}


def run_test_suite(model, test_loaders: dict, device: torch.device) -> dict:
    """Evaluate `model` on every named test loader, returning per-dataset metrics."""
    use_amp = device.type == "cuda"
    results = {}
    for name, loader in test_loaders.items():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        metrics = evaluate(model, loader, device, use_amp, desc=f"Test [{name}]")
        results[name] = {k: round(v, 4) for k, v in metrics.items()}
        logger.info("%s: acc=%.2f auc=%.4f", name, metrics["acc"], metrics["auc"])
    return results


def main() -> None:
    args = parse_args()
    overrides = {
        "model_name": args.model_name,
        "training_phase": args.training_phase,
        "image_root": args.image_root,
        "json_dir": args.json_dir,
        "checkpoint_dir": args.checkpoint_dir,
        "num_epochs": args.num_epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "smoke_test": True if args.smoke_test else None,
    }
    config: ExperimentConfig = load_config(args.config, **overrides)
    config.ensure_checkpoint_dir()

    check_pretrained_weights()
    set_seed(config.seed)
    device = config.device
    logger.info("Model: %s | Phase: %d | Device: %s", config.model_name, config.training_phase, device)

    train_loader, val_loader = build_train_val_loaders(config)
    test_loaders = build_test_loaders(config)

    model = get_model(config.model_name, num_frames=config.num_frames, image_size=config.image_size).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info("Total parameters: %d", total_params)

    checkpoint_path = os.path.join(
        config.checkpoint_dir, f"{config.model_name}_phase{config.training_phase}_best.pth"
    )

    history = train(model, train_loader, val_loader, config, device, checkpoint_path)

    best_val_auc = max(history["val_auc"]) if history["val_auc"] else 0.0
    history_plot_path = os.path.join(
        config.checkpoint_dir, f"{config.model_name}_phase{config.training_phase}_history.png"
    )
    plot_training_history(
        history,
        config.stage_epochs,
        config.num_epochs,
        best_val_auc,
        config.model_name,
        config.training_phase,
        history_plot_path,
    )
    logger.info("History plot saved: %s", history_plot_path)

    # -- Evaluate the best checkpoint on every held-out test set ----------
    logger.info("Loading best checkpoint for testing...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    results = run_test_suite(model, test_loaders, device)
    avg_metrics = _average_metrics(results)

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
        logger.info("Cross-dataset plot saved: %s", proof_plot_path)


if __name__ == "__main__":
    main()
