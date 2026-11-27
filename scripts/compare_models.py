#!/usr/bin/env python
"""Compare final test metrics across multiple saved `*_results.json` files.

Useful for the thesis's comparative analysis across model variants and
training phases (e.g. hybrid vs. its single-modality baselines, or
Phase 1 vs. Phase 2 of the same model).

Example:
    python scripts/compare_models.py checkpoints/r2plus1d_phase1_results.json checkpoints/f3net_phase1_results.json checkpoints/hybrid_phase1_results.json --save-path checkpoints/model_comparison.png
"""
from __future__ import annotations

import argparse
import json
import os
from typing import List, Tuple

import matplotlib.pyplot as plt
import pandas as pd


def load_results(file_paths: List[str]) -> Tuple[List[dict], List[dict]]:
    """Load per-dataset accuracy and AUC rows from a list of results JSON files."""
    acc_rows, auc_rows = [], []
    for path in file_paths:
        if not os.path.exists(path):
            print(f"Warning: file not found, skipping: {path}")
            continue
        with open(path, "r") as f:
            data = json.load(f)

        base_model = data.get("model", os.path.basename(path).replace(".json", ""))
        phase = data.get("phase", "")
        model_label = f"{base_model}-{phase}"

        acc_row = {"Model": model_label}
        auc_row = {"Model": model_label}
        for dataset, metrics in data["test_results"].items():
            acc_row[dataset] = metrics["acc"]
            auc_row[dataset] = metrics["auc"] * 100
        acc_rows.append(acc_row)
        auc_rows.append(auc_row)
    return acc_rows, auc_rows


def plot_comparison(file_paths: List[str], save_path: str | None = None) -> None:
    """Render side-by-side accuracy and AUC comparison bar charts."""
    acc_rows, auc_rows = load_results(file_paths)
    df_acc = pd.DataFrame(acc_rows).set_index("Model").T
    df_auc = pd.DataFrame(auc_rows).set_index("Model").T

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    colors = ["#2b8cbe", "#f03b20", "#31a354", "#756bb1", "#e6550d"]

    df_acc.plot(kind="bar", ax=ax1, width=0.7, color=colors[: len(df_acc.columns)], edgecolor="black")
    ax1.set_title("A. Accuracy Comparison Across Models (%)", fontsize=16, fontweight="bold", pad=15)
    ax1.set_ylabel("Accuracy (%)", fontsize=12, fontweight="bold")
    ax1.set_ylim(0, 110)
    ax1.set_xticklabels(df_acc.index, rotation=30, ha="right", fontsize=11)
    ax1.legend(title="Model Variant", fontsize=11, title_fontsize=12)

    df_auc.plot(kind="bar", ax=ax2, width=0.7, color=colors[: len(df_auc.columns)], edgecolor="black")
    ax2.set_title("B. AUC Comparison Across Models (%)", fontsize=16, fontweight="bold", pad=15)
    ax2.set_ylabel("AUC (x100)", fontsize=12, fontweight="bold")
    ax2.set_ylim(0, 110)
    ax2.set_xticklabels(df_auc.index, rotation=30, ha="right", fontsize=11)
    ax2.legend(title="Model Variant", fontsize=11, title_fontsize=12)

    def add_labels(ax) -> None:
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", padding=3, fontsize=10, fontweight="bold")

    add_labels(ax1)
    add_labels(ax2)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.7)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare test-results JSON files across model runs.")
    parser.add_argument("results", nargs="+", help="Paths to *_results.json files.")
    parser.add_argument("--save-path", default=None, help="Optional path to save the comparison figure.")
    args = parser.parse_args()
    plot_comparison(args.results, save_path=args.save_path)


if __name__ == "__main__":
    main()
