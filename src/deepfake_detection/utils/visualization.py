"""Plotting utilities for training curves and cross-dataset results."""
from __future__ import annotations

import json
import os
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(
    history: Dict[str, list],
    stage_epochs: Dict[int, int],
    num_epochs: int,
    best_val_auc: float,
    model_name: str,
    training_phase: int,
    save_path: str,
) -> None:
    """Plot loss/accuracy/AUC curves with vertical lines marking stage boundaries."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"Training History — {model_name} | Phase {training_phase}", fontsize=13)

    epochs = range(1, len(history["train_loss"]) + 1)

    stage_boundaries = []
    cumulative = 0
    for _stage, n_ep in stage_epochs.items():
        cumulative += n_ep
        if cumulative < num_epochs:
            stage_boundaries.append(cumulative + 0.5)

    def add_stage_lines(ax) -> None:
        """Draw dashed vertical separators and stage labels on `ax`."""
        for boundary in stage_boundaries:
            ax.axvline(x=boundary, color="gray", linestyle="--", alpha=0.5, linewidth=1)
        prev = 0
        for stage, n_ep in stage_epochs.items():
            mid = prev + n_ep / 2
            ax.text(mid + 0.5, ax.get_ylim()[1] * 0.95, f"S{stage}", fontsize=8, color="gray", ha="center")
            prev += n_ep

    axes[0].plot(epochs, history["train_loss"], "b-o", markersize=3)
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    add_stage_lines(axes[0])

    axes[1].plot(epochs, history["train_acc"], "g-o", label="Train", markersize=3)
    axes[1].plot(epochs, history["val_acc"], "r-o", label="Val", markersize=3)
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Acc (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    add_stage_lines(axes[1])

    axes[2].plot(epochs, history["val_auc"], "m-o", markersize=3)
    axes[2].axhline(y=best_val_auc, color="orange", linestyle=":", alpha=0.7, label=f"Best: {best_val_auc:.4f}")
    axes[2].set_title("Validation AUC")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("AUC")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    add_stage_lines(axes[2])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cross_dataset_results(
    results_path: str,
    model_name: str,
    training_phase: int,
    save_path: str,
) -> None:
    """Recreate the grouped-bar cross-dataset generalization chart from a saved results JSON.

    Args:
        results_path: Path to a `*_results.json` file produced by
            `scripts/train.py` or `scripts/evaluate.py`.
        model_name: Used in the chart title only.
        training_phase: Used in the chart title only.
        save_path: Where to save the rendered PNG.

    Raises:
        FileNotFoundError: If `results_path` does not exist.
    """
    if not os.path.exists(results_path):
        raise FileNotFoundError(f"Results file not found: {results_path}")

    with open(results_path, "r") as f:
        data = json.load(f)

    test_results = data["test_results"]
    datasets = list(test_results.keys())

    # Accuracy is already on a 0-100 scale; AUC is rescaled to match so
    # both series share one axis.
    acc_scores = [test_results[ds]["acc"] for ds in datasets]
    auc_scores = [test_results[ds]["auc"] * 100 for ds in datasets]

    x = np.arange(len(datasets))
    width = 0.35

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(15, 7))

    rects1 = ax.bar(x - width / 2, auc_scores, width, label="ROC-AUC (x100)", color="#2b8cbe", edgecolor="black")
    rects2 = ax.bar(x + width / 2, acc_scores, width, label="Accuracy (%)", color="#31a354", edgecolor="black")

    ax.set_ylabel("Performance Score (%)", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Cross-Dataset Generalization: {model_name.upper()} (Phase {training_phase})",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=35, ha="right", fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    def autolabel(rects) -> None:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.1f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
