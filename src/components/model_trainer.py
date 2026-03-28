import copy
import os
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from src.logger import get_logger
from src.models.torch_helpers import (
    build_model_from_config,
    count_trainable_params,
    freeze_backbone,
    unfreeze_top_layers,
)
from src.utils.common import ensure_dir, get_timestamp, load_config

logger = get_logger(__name__)


class ModelTrainer:
    """
    Builds, compiles, and trains a CNN image classifier with PyTorch.

    Supports:
    - Transfer learning (MobileNetV2 / ResNet50 / EfficientNetB0)
    - Custom CNN fallback
    - Phase-1 head training + Phase-2 fine-tuning
    - Checkpointing, early stopping, LR scheduler, TensorBoard, CSV logs
    """

    def __init__(self, config_path: str = "src/config/config.yaml"):
        self.cfg = load_config(config_path)
        self.mcfg = self.cfg.model
        self.tcfg = self.cfg.training
        self.ccfg = self.cfg.callbacks
        self.acfg = self.cfg.artifacts

        self.model_dir = ensure_dir(self.acfg.model_dir)
        self.log_dir = ensure_dir(self.acfg.logs_dir)
        self.ckpt_dir = ensure_dir(self.acfg.checkpoints_dir)
        self.timestamp = get_timestamp()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Public API ─────────────────────────────────────────────────────

    def run(self, train_loader, val_loader) -> Tuple[nn.Module, dict]:
        """
        Build model, run Phase-1 training, optionally run Phase-2 fine-tune.

        Returns:
            (model, history_dict)
        """
        logger.info("=" * 60)
        logger.info("MODEL TRAINING — START")
        logger.info(f"Device: {self.device}")

        model = build_model_from_config(self.cfg)

        if self.mcfg.backbone != "custom" and self.mcfg.freeze_base:
            freeze_backbone(model, trainable=False)
        model.to(self.device)

        logger.info(model)
        logger.info(f"Trainable params: {count_trainable_params(model):,}")

        # ── Phase 1: Train head only ───────────────────────────────────
        logger.info("Phase 1: Training classification head (base frozen)…")
        history1 = self._train(
            model,
            train_loader,
            val_loader,
            epochs=int(self.tcfg.epochs),
            lr=float(self.tcfg.learning_rate),
            phase=1,
        )

        # ── Phase 2: Fine-tune top layers ──────────────────────────────
        if self.mcfg.pretrained and self.mcfg.freeze_base and self.mcfg.backbone != "custom":
            trainable = unfreeze_top_layers(model, n_layers=20)
            logger.info(f"Phase 2: Fine-tuning top layers (trainable={trainable})…")
            history2 = self._train(
                model,
                train_loader,
                val_loader,
                epochs=int(self.tcfg.fine_tune_epochs),
                lr=float(self.tcfg.fine_tune_lr),
                phase=2,
            )
            full_history = self._merge_histories(history1, history2)
        else:
            full_history = history1

        # ── Save final model ───────────────────────────────────────────
        model_path = os.path.join(self.model_dir, "best_model.pt")
        torch.save(
            {
                "model_state": model.state_dict(),
                "backbone": self.mcfg.backbone,
                "num_classes": int(self.mcfg.num_classes),
            },
            model_path,
        )
        logger.info(f"Final model saved → {model_path}")

        logger.info("MODEL TRAINING — COMPLETE")
        return model, full_history

    # ── Training helpers ───────────────────────────────────────────────

    def _train(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        epochs: int,
        lr: float,
        phase: int,
    ) -> dict:
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(self.ccfg.reduce_lr_factor),
            patience=int(self.ccfg.reduce_lr_patience),
            min_lr=float(self.ccfg.min_lr),
        )

        tag = f"phase{phase}_{self.timestamp}"
        writer = SummaryWriter(log_dir=os.path.join(self.log_dir, f"tb_{tag}"))
        csv_path = os.path.join(self.log_dir, f"training_log_{tag}.csv")

        history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
        best_val_acc = -1.0
        best_val_loss = float("inf")
        best_state = None
        patience = int(self.ccfg.early_stopping_patience)
        patience_counter = 0

        if not os.path.exists(csv_path):
            with open(csv_path, "w") as f:
                f.write("epoch,loss,accuracy,val_loss,val_accuracy,lr\n")

        logger.info(f"  Learning rate : {lr}")
        logger.info(f"  Epochs        : {epochs}")

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self._run_epoch(model, train_loader, criterion, optimizer)
            val_loss, val_acc = self._run_epoch(model, val_loader, criterion, optimizer=None)

            history["loss"].append(train_loss)
            history["accuracy"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_acc)

            scheduler.step(val_loss)

            lr_current = optimizer.param_groups[0]["lr"]

            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("Acc/train", train_acc, epoch)
            writer.add_scalar("Acc/val", val_acc, epoch)
            writer.add_scalar("LR", lr_current, epoch)

            with open(csv_path, "a") as f:
                f.write(f"{epoch},{train_loss:.6f},{train_acc:.4f},{val_loss:.6f},{val_acc:.4f},{lr_current:.8f}\n")

            logger.info(
                f"Epoch {epoch:02d}/{epochs} — "
                f"loss={train_loss:.4f} acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )

            # ── Checkpoint (best val accuracy) ────────────────────────
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = copy.deepcopy(model.state_dict())
                ckpt_path = os.path.join(
                    self.ckpt_dir,
                    f"ckpt_{tag}_epoch{epoch:02d}_val{val_acc:.4f}.pt",
                )
                torch.save({"model_state": model.state_dict()}, ckpt_path)
                logger.info(f"  ✓ New best checkpoint saved → {ckpt_path}")

            # ── Early stopping (val loss) ─────────────────────────────
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(
                        f"Early stopping triggered (patience={patience}). "
                        f"Best val_loss={best_val_loss:.4f}"
                    )
                    break

        writer.close()

        if best_state is not None:
            model.load_state_dict(best_state)

        return history

    def _run_epoch(self, model, loader, criterion, optimizer=None):
        is_train = optimizer is not None
        if is_train:
            model.train()
        else:
            model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        with torch.set_grad_enabled(is_train):
            for images, labels in loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                if is_train:
                    optimizer.zero_grad()

                outputs = model(images)
                loss = criterion(outputs, labels)

                if is_train:
                    loss.backward()
                    optimizer.step()

                total_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        avg_loss = total_loss / max(total, 1)
        acc = correct / max(total, 1)
        return avg_loss, acc

    @staticmethod
    def _merge_histories(h1: dict, h2: dict) -> dict:
        merged = {}
        for key in h1:
            merged[key] = h1.get(key, []) + h2.get(key, [])
        return merged
