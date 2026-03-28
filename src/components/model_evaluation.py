import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.logger import get_logger
from src.utils.common import ensure_dir, load_config, save_json

logger = get_logger(__name__)


class ModelEvaluation:
    """
    Evaluates a trained model on the validation dataset and saves:
      - metrics.json
      - classification_report.txt
      - confusion_matrix.png
      - training_curves.png
    """

    def __init__(self, config_path: str = "src/config/config.yaml"):
        self.cfg = load_config(config_path)
        self.classes = self.cfg.data.classes
        self.eval_dir = ensure_dir(self.cfg.artifacts.evaluation_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Public API ─────────────────────────────────────────────────────

    def run(self, model, val_loader, history: dict) -> dict:
        """
        Run full evaluation pipeline.

        Returns:
            metrics dict (also saved to evaluation_dir/metrics.json)
        """
        logger.info("=" * 60)
        logger.info("MODEL EVALUATION — START")

        y_true, y_pred, _ = self._predict(model, val_loader)
        metrics = self._compute_metrics(y_true, y_pred)

        self._save_metrics(metrics)
        self._save_classification_report(y_true, y_pred)
        self._save_confusion_matrix(y_true, y_pred)
        self._save_training_curves(history)

        logger.info("MODEL EVALUATION — COMPLETE")
        logger.info(f"All evaluation files saved to: {self.eval_dir}")
        return metrics

    # ── Prediction ─────────────────────────────────────────────────────

    def _predict(self, model, val_loader):
        logger.info("Running predictions on validation set…")
        model.to(self.device)
        model.eval()

        y_prob_list, y_true_list = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(self.device)
                outputs = model(images)
                probs = torch.softmax(outputs, dim=1)

                y_prob_list.append(probs.cpu().numpy())
                y_true_list.append(labels.numpy())

        y_prob = np.vstack(y_prob_list)
        y_true = np.concatenate(y_true_list)
        y_pred = np.argmax(y_prob, axis=1)
        return y_true, y_pred, y_prob

    # ── Metrics ────────────────────────────────────────────────────────

    def _compute_metrics(self, y_true, y_pred) -> dict:
        acc = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        macro_p = precision_score(y_true, y_pred, average="macro", zero_division=0)
        macro_r = recall_score(y_true, y_pred, average="macro", zero_division=0)

        per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
        per_class_p = precision_score(y_true, y_pred, average=None, zero_division=0)
        per_class_r = recall_score(y_true, y_pred, average=None, zero_division=0)

        metrics = {
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(macro_f1), 4),
            "macro_precision": round(float(macro_p), 4),
            "macro_recall": round(float(macro_r), 4),
            "per_class": {
                cls: {
                    "f1": round(float(per_class_f1[i]), 4),
                    "precision": round(float(per_class_p[i]), 4),
                    "recall": round(float(per_class_r[i]), 4),
                }
                for i, cls in enumerate(self.classes)
            },
        }

        logger.info(f"  Accuracy       : {metrics['accuracy']:.4f}")
        logger.info(f"  Macro F1       : {metrics['macro_f1']:.4f}")
        logger.info(f"  Macro Precision: {metrics['macro_precision']:.4f}")
        logger.info(f"  Macro Recall   : {metrics['macro_recall']:.4f}")
        return metrics

    # ── Save helpers ───────────────────────────────────────────────────

    def _save_metrics(self, metrics: dict) -> None:
        path = os.path.join(self.eval_dir, "metrics.json")
        save_json(metrics, path)

    def _save_classification_report(self, y_true, y_pred) -> None:
        report = classification_report(y_true, y_pred, target_names=self.classes, zero_division=0)
        path = os.path.join(self.eval_dir, "classification_report.txt")
        with open(path, "w") as f:
            f.write(report)
        logger.info(f"Classification report saved → {path}")
        logger.info("\n" + report)

    def _save_confusion_matrix(self, y_true, y_pred) -> None:
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=self.classes,
            yticklabels=self.classes,
            ax=ax,
            linewidths=0.5,
        )
        ax.set_title("Confusion Matrix", fontsize=15, fontweight="bold", pad=12)
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)
        plt.tight_layout()
        path = os.path.join(self.eval_dir, "confusion_matrix.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Confusion matrix saved → {path}")

    def _save_training_curves(self, history: dict) -> None:
        if not history:
            logger.warning("No history dict — skipping training curves.")
            return

        epochs = range(1, len(history.get("accuracy", [])) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        fig.suptitle("Training Curves", fontsize=14, fontweight="bold")

        # Loss
        axes[0].plot(epochs, history.get("loss", []), "b-o", markersize=3, label="Train Loss")
        axes[0].plot(epochs, history.get("val_loss", []), "r-o", markersize=3, label="Val Loss")
        axes[0].set_title("Loss vs Epoch")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Accuracy
        axes[1].plot(epochs, history.get("accuracy", []), "b-o", markersize=3, label="Train Acc")
        axes[1].plot(epochs, history.get("val_accuracy", []), "r-o", markersize=3, label="Val Acc")
        axes[1].set_title("Accuracy vs Epoch")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(self.eval_dir, "training_curves.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Training curves saved → {path}")
