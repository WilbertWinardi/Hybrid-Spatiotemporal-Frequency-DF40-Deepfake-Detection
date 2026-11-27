"""Model evaluation and metric computation."""
from __future__ import annotations

import logging
from typing import Dict

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    use_amp: bool,
    desc: str = "Evaluating",
) -> Dict[str, float]:
    """Run inference over `loader` and compute the full metric suite.

    Supports both dual-input batches ``(video, frame, labels)`` — used by
    `HybridDetector` — and single-input batches ``(inputs, labels)`` —
    used by single-modality baselines — so the same evaluation loop
    serves every model in the comparative study.

    Args:
        model: Model to evaluate; will be switched to eval mode.
        loader: A `torch.utils.data.DataLoader` yielding 2- or 3-tuples.
        device: Device to run inference on.
        use_amp: Whether to run the forward pass under mixed precision.
        desc: Progress-bar label.

    Returns:
        A dict with keys ``acc`` (0-100 scale), ``auc``, ``pr_auc``,
        ``f1``, ``balanced_acc``, ``precision``, ``recall``. ``auc`` and
        ``pr_auc`` are ``nan`` if the batch of labels contains a single
        class only, since ROC/PR-AUC are undefined in that case.
    """
    model.eval()
    all_labels, all_probs = [], []

    for batch in tqdm(loader, desc=desc, leave=False):
        if len(batch) == 3:
            inputs, frame, labels = batch
            inputs = inputs.to(device)
            frame = frame.to(device)
            labels = labels.float().to(device)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(inputs, frame).squeeze(1)
        else:
            inputs, labels = batch
            inputs = inputs.to(device)
            labels = labels.float().to(device)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(inputs).squeeze(1)

        probs = torch.sigmoid(logits)
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    all_labels = np.asarray(all_labels)
    all_probs = np.asarray(all_probs)
    all_preds = (all_probs > 0.5).astype(int)

    unique_labels = set(all_labels)
    if len(unique_labels) < 2:
        logger.warning("[%s] Only one class present in labels: %s", desc, unique_labels)
        auc = float("nan")
        pr_auc = float("nan")
    else:
        auc = float(roc_auc_score(all_labels, all_probs))
        pr_auc = float(average_precision_score(all_labels, all_probs))

    acc = float(accuracy_score(all_labels, all_preds) * 100)
    precision = float(precision_score(all_labels, all_preds, zero_division=0))
    recall = float(recall_score(all_labels, all_preds, zero_division=0))
    f1 = float(f1_score(all_labels, all_preds, zero_division=0))
    balanced_acc = float(balanced_accuracy_score(all_labels, all_preds))

    return {
        "acc": acc,
        "auc": auc,
        "pr_auc": pr_auc,
        "f1": f1,
        "balanced_acc": balanced_acc,
        "precision": precision,
        "recall": recall,
    }
