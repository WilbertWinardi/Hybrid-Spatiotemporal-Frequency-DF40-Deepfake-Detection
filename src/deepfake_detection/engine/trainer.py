"""Two-stage training loop with per-stage early stopping and checkpointing."""
from __future__ import annotations

import gc
import logging
from typing import Dict, List

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from ..config import ExperimentConfig
from .evaluator import evaluate
from .optimization import freeze_backbone, get_optimizer_for_stage, unfreeze_last_layers

logger = logging.getLogger(__name__)


def initialize_stage1_optimizer(model: nn.Module, config: ExperimentConfig) -> torch.optim.Optimizer:
    """Freeze both backbones and build the Stage-1 (head-only) optimizer."""
    freeze_backbone(model, config.model_name)
    return get_optimizer_for_stage(
        model,
        config.model_name,
        stage=1,
        base_lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def train(
    model: nn.Module,
    train_loader,
    val_loader,
    config: ExperimentConfig,
    device: torch.device,
    checkpoint_path: str,
) -> Dict[str, List]:
    """Run the full two-stage fine-tuning schedule.

    Stage 1 trains the fusion head with both backbones frozen. Stage 2
    reloads Stage 1's best checkpoint, unfreezes each backbone's last
    block, and continues training at a reduced backbone learning rate.
    Each stage tracks its own early-stopping counter so a Stage-1
    plateau does not prematurely end Stage 2. The best checkpoint by
    validation AUC (evaluated across both stages) is persisted to
    `checkpoint_path` after every improving epoch.

    Args:
        model: Model to train, already moved to `device`.
        train_loader: Training DataLoader.
        val_loader: Internal-validation DataLoader.
        config: Experiment configuration.
        device: Device to train on.
        checkpoint_path: Where to save/load the best checkpoint. Also
            read back at the Stage 1 -> Stage 2 transition.

    Returns:
        The training history dict (also embedded in the saved checkpoint).
    """
    criterion = nn.BCEWithLogitsLoss()
    optimizer = initialize_stage1_optimizer(model, config)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type) if use_amp else None
    logger.info("Mixed precision: %s", use_amp)

    history: Dict[str, List] = {
        "train_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_auc": [],
        "stage": [],
    }
    best_val_auc = 0.0
    epoch_counter = 0

    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    logger.info("Training %s | Phase %d", config.model_name, config.training_phase)

    for stage, n_epochs in config.stage_epochs.items():
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if stage == 2:
            logger.info("Entering Stage 2: unfreezing backbone.")
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            logger.info("Loaded epoch %d, Val AUC %.4f", ckpt["epoch"], ckpt["val_auc"])
            unfreeze_last_layers(model, config.model_name)
            optimizer = get_optimizer_for_stage(
                model,
                config.model_name,
                stage=2,
                base_lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)

        patience = config.early_stopping_patience
        no_improve_count = 0
        best_val_auc_stage = 0.0

        for _epoch in range(n_epochs):
            epoch_counter += 1
            model.train()
            running_loss, running_correct, running_total = 0.0, 0, 0
            optimizer.zero_grad()

            pbar = tqdm(
                enumerate(train_loader),
                total=len(train_loader),
                desc=f"Epoch {epoch_counter:03d}/{config.num_epochs} [Stage {stage}]",
            )

            for step, batch in pbar:
                if batch is None:
                    continue

                video, frame, labels = batch
                video = video.to(device, non_blocking=True)
                frame = frame.to(device, non_blocking=True)
                labels = labels.to(device, dtype=torch.float, non_blocking=True)

                scaled = False
                if use_amp:
                    with torch.amp.autocast(device_type=device.type):
                        logits = model(video, frame).squeeze(1)
                        loss = criterion(logits, labels) / config.accumulation_steps
                    scaler.scale(loss).backward()
                    scaled = True
                else:
                    logits = model(video, frame).squeeze(1)
                    loss = criterion(logits, labels) / config.accumulation_steps
                    loss.backward()

                # Fail fast on divergence rather than spending the rest of
                # the epoch computing statistics from a corrupted state.
                if torch.isnan(loss):
                    logger.warning("NaN loss detected at step %d; skipping batch.", step)
                    optimizer.zero_grad()
                    continue

                preds = (torch.sigmoid(logits) > 0.5).float()
                running_correct += (preds == labels).sum().item()
                running_total += labels.size(0)
                running_loss += loss.item() * config.accumulation_steps

                if (step + 1) % config.accumulation_steps == 0:
                    if use_amp and scaled:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    elif not use_amp:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    optimizer.zero_grad()

                pbar.set_postfix(
                    {
                        "loss": f"{running_loss / (step + 1):.4f}",
                        "acc": f"{running_correct / running_total * 100:.1f}%",
                    }
                )

            scheduler.step()

            val_metrics = evaluate(model, val_loader, device, use_amp, desc="Validating")
            val_acc = val_metrics["acc"]
            val_auc = val_metrics["auc"]

            if val_auc > best_val_auc_stage:
                best_val_auc_stage = val_auc
                no_improve_count = 0
            else:
                no_improve_count += 1
                if no_improve_count >= patience:
                    logger.info(
                        "Early stopping Stage %d at epoch %d (best stage Val AUC: %.4f)",
                        stage,
                        epoch_counter,
                        best_val_auc_stage,
                    )
                    break

            train_loss = running_loss / max(len(train_loader), 1)
            train_acc = running_correct / max(running_total, 1) * 100

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)
            history["val_auc"].append(val_auc)
            history["stage"].append(stage)

            logger.info(
                "Epoch %03d [S%d] | Loss: %.4f | Train Acc: %.2f%% | Val Acc: %.2f%% | Val AUC: %.4f",
                epoch_counter,
                stage,
                train_loss,
                train_acc,
                val_acc,
                val_auc,
            )

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                torch.save(
                    {
                        "epoch": epoch_counter,
                        "stage": stage,
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "val_auc": float(val_auc),
                        "history": history,
                        "stage_epochs": config.stage_epochs,
                        "config": {
                            "model_name": config.model_name,
                            "phase": config.training_phase,
                            "num_frames": config.num_frames,
                            "image_size": config.image_size,
                        },
                    },
                    checkpoint_path,
                )
                logger.info("Checkpoint saved (Val AUC: %.4f)", val_auc)

    logger.info("Training complete. Best Val AUC: %.4f", best_val_auc)
    return history
