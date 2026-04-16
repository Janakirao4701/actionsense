"""
ActionSense — Model Evaluation.

Comprehensive model evaluation with per-class metrics, confusion matrix,
and report generation.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from actionsense.utils.metrics import MetricsResult, compute_metrics

logger = logging.getLogger(__name__)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    class_names: Optional[List[str]] = None,
    num_classes: int = 101,
    use_amp: bool = True,
) -> MetricsResult:
    """
    Evaluate a model on a dataset.

    Args:
        model: Trained model
        data_loader: Evaluation data loader
        device: Compute device
        class_names: List of class names for per-class metrics
        num_classes: Number of classes
        use_amp: Use automatic mixed precision

    Returns:
        MetricsResult with comprehensive metrics
    """
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []

    pbar = tqdm(data_loader, desc="Evaluating", ncols=80, leave=False)

    for videos, labels in pbar:
        videos = videos.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(device_type=device.type, enabled=use_amp):
            logits = model(videos)

        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)

    metrics = compute_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        class_names=class_names,
        num_classes=num_classes,
    )

    logger.info(
        f"📊 Evaluation | Top-1: {metrics.top1_accuracy:.4f} | "
        f"Top-5: {metrics.top5_accuracy:.4f} | "
        f"F1 (macro): {metrics.f1_macro:.4f} | "
        f"Samples: {metrics.total_samples}"
    )

    return metrics


def save_evaluation_report(
    metrics: MetricsResult,
    output_dir: str | Path,
    class_names: Optional[List[str]] = None,
    model_name: str = "model",
) -> Dict[str, str]:
    """
    Save evaluation report with visualizations.

    Args:
        metrics: Evaluation metrics
        output_dir: Output directory
        class_names: Class names for visualization
        model_name: Model name for filenames

    Returns:
        Dictionary of saved file paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_files = {}

    # Save metrics JSON
    metrics_path = output_dir / f"{model_name}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics.to_dict(), f, indent=2)
    saved_files["metrics"] = str(metrics_path)

    # Save classification report
    if metrics.classification_report_str:
        report_path = output_dir / f"{model_name}_classification_report.txt"
        with open(report_path, "w") as f:
            f.write(metrics.classification_report_str)
        saved_files["report"] = str(report_path)

    # Plot confusion matrix
    if metrics.confusion_matrix is not None:
        cm_path = output_dir / f"{model_name}_confusion_matrix.png"
        plot_confusion_matrix(
            metrics.confusion_matrix,
            class_names=class_names,
            save_path=cm_path,
            title=f"{model_name} - Confusion Matrix",
        )
        saved_files["confusion_matrix"] = str(cm_path)

    # Plot per-class accuracy
    if metrics.per_class_accuracy:
        acc_path = output_dir / f"{model_name}_per_class_accuracy.png"
        plot_per_class_metrics(
            metrics.per_class_accuracy,
            metric_name="Accuracy",
            save_path=acc_path,
            title=f"{model_name} - Per-Class Accuracy",
        )
        saved_files["per_class_accuracy"] = str(acc_path)

    # Plot per-class F1
    if metrics.per_class_f1:
        f1_path = output_dir / f"{model_name}_per_class_f1.png"
        plot_per_class_metrics(
            metrics.per_class_f1,
            metric_name="F1 Score",
            save_path=f1_path,
            title=f"{model_name} - Per-Class F1 Score",
        )
        saved_files["per_class_f1"] = str(f1_path)

    logger.info(f"📄 Report saved to: {output_dir}")
    return saved_files


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str | Path] = None,
    title: str = "Confusion Matrix",
    figsize: Tuple[int, int] = (16, 14),
    top_n: int = 30,
) -> None:
    """Plot confusion matrix as heatmap."""
    # If too many classes, show top-N most confused
    if cm.shape[0] > top_n:
        # Find classes with most errors
        errors = cm.sum(axis=1) - cm.diagonal()
        top_indices = np.argsort(errors)[-top_n:]
        cm = cm[np.ix_(top_indices, top_indices)]
        if class_names:
            class_names = [class_names[i] for i in top_indices]
        title += f" (Top-{top_n} Most Confused)"

    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        cm, annot=cm.shape[0] <= 20, fmt="d",
        cmap="YlOrRd", ax=ax,
        xticklabels=class_names or "auto",
        yticklabels=class_names or "auto",
        square=True,
        linewidths=0.5,
    )

    ax.set_title(title, fontsize=16, fontweight="bold", pad=20)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)

    if class_names:
        plt.xticks(rotation=45, ha="right", fontsize=8)
        plt.yticks(rotation=0, fontsize=8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_per_class_metrics(
    metrics_dict: Dict[str, float],
    metric_name: str = "Accuracy",
    save_path: Optional[str | Path] = None,
    title: str = "Per-Class Metrics",
    top_n: int = 40,
) -> None:
    """Plot per-class metrics as horizontal bar chart."""
    # Sort by value
    sorted_items = sorted(metrics_dict.items(), key=lambda x: x[1], reverse=True)

    if len(sorted_items) > top_n:
        sorted_items = sorted_items[:top_n]

    names = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]

    fig, ax = plt.subplots(figsize=(10, max(6, len(names) * 0.3)))

    colors = plt.cm.RdYlGn(np.array(values))
    bars = ax.barh(range(len(names)), values, color=colors, edgecolor="white", linewidth=0.5)

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel(metric_name, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()
    ax.axvline(x=np.mean(values), color="red", linestyle="--", alpha=0.7, label=f"Mean: {np.mean(values):.3f}")
    ax.legend(fontsize=10)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_training_history(
    history: List[Dict],
    save_path: Optional[str | Path] = None,
) -> None:
    """Plot training curves (loss + accuracy over epochs)."""
    epochs = [h["epoch"] for h in history]
    train_loss = [h.get("train_loss", 0) for h in history]
    val_loss = [h.get("val_loss", 0) for h in history]
    train_acc = [h.get("train_top1", 0) for h in history]
    val_acc = [h.get("val_top1", 0) for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    ax1.plot(epochs, train_loss, "b-", label="Train", linewidth=2)
    ax1.plot(epochs, val_loss, "r-", label="Validation", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss", fontweight="bold")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Accuracy
    ax2.plot(epochs, train_acc, "b-", label="Train", linewidth=2)
    ax2.plot(epochs, val_acc, "r-", label="Validation", linewidth=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Top-1 Accuracy")
    ax2.set_title("Training & Validation Accuracy", fontweight="bold")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
