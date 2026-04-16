"""
ActionSense — Evaluation Metrics.

Comprehensive metrics computation for action recognition evaluation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)

logger = logging.getLogger(__name__)


@dataclass
class MetricsResult:
    """Container for evaluation metrics."""

    top1_accuracy: float = 0.0
    top5_accuracy: float = 0.0
    precision_macro: float = 0.0
    recall_macro: float = 0.0
    f1_macro: float = 0.0
    precision_weighted: float = 0.0
    recall_weighted: float = 0.0
    f1_weighted: float = 0.0
    confusion_matrix: Optional[np.ndarray] = None
    per_class_accuracy: Dict[str, float] = field(default_factory=dict)
    per_class_precision: Dict[str, float] = field(default_factory=dict)
    per_class_recall: Dict[str, float] = field(default_factory=dict)
    per_class_f1: Dict[str, float] = field(default_factory=dict)
    classification_report_str: str = ""
    total_samples: int = 0

    def to_dict(self) -> Dict:
        """Convert to serializable dictionary."""
        return {
            "top1_accuracy": self.top1_accuracy,
            "top5_accuracy": self.top5_accuracy,
            "precision_macro": self.precision_macro,
            "recall_macro": self.recall_macro,
            "f1_macro": self.f1_macro,
            "precision_weighted": self.precision_weighted,
            "recall_weighted": self.recall_weighted,
            "f1_weighted": self.f1_weighted,
            "per_class_accuracy": self.per_class_accuracy,
            "per_class_f1": self.per_class_f1,
            "total_samples": self.total_samples,
        }


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
    num_classes: Optional[int] = None,
) -> MetricsResult:
    """
    Compute comprehensive evaluation metrics.

    Args:
        y_true: Ground truth labels (N,)
        y_pred: Predicted labels (N,)
        y_prob: Prediction probabilities (N, C) for top-k accuracy
        class_names: List of class names for per-class metrics
        num_classes: Number of classes

    Returns:
        MetricsResult with all computed metrics
    """
    result = MetricsResult()
    result.total_samples = len(y_true)

    # Overall metrics
    result.top1_accuracy = accuracy_score(y_true, y_pred)

    if y_prob is not None and num_classes and num_classes >= 5:
        try:
            result.top5_accuracy = top_k_accuracy_score(
                y_true, y_prob, k=min(5, num_classes), labels=list(range(num_classes))
            )
        except Exception:
            result.top5_accuracy = 0.0

    # Precision, Recall, F1 (macro & weighted)
    result.precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    result.recall_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    result.f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    result.precision_weighted = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    result.recall_weighted = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    result.f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # Confusion matrix
    result.confusion_matrix = confusion_matrix(y_true, y_pred)

    # Per-class metrics
    if class_names:
        report = classification_report(
            y_true, y_pred, target_names=class_names,
            output_dict=True, zero_division=0,
        )
        result.classification_report_str = classification_report(
            y_true, y_pred, target_names=class_names, zero_division=0,
        )

        for cls_name in class_names:
            if cls_name in report:
                result.per_class_precision[cls_name] = report[cls_name]["precision"]
                result.per_class_recall[cls_name] = report[cls_name]["recall"]
                result.per_class_f1[cls_name] = report[cls_name]["f1-score"]

        # Per-class accuracy from confusion matrix
        cm = result.confusion_matrix
        for i, cls_name in enumerate(class_names):
            if i < cm.shape[0]:
                total = cm[i].sum()
                correct = cm[i][i] if i < cm.shape[1] else 0
                result.per_class_accuracy[cls_name] = correct / total if total > 0 else 0.0

    return result


class AverageMeter:
    """Computes and stores the average and current value."""

    def __init__(self, name: str = "meter"):
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0

    def __str__(self) -> str:
        return f"{self.name}: {self.avg:.4f}"


class TopKAccuracy:
    """Tracks top-k accuracy during training/evaluation."""

    def __init__(self, k: int = 5):
        self.k = k
        self.correct = 0
        self.total = 0

    def update(self, output: torch.Tensor, target: torch.Tensor) -> float:
        """
        Update with batch predictions.

        Args:
            output: Model logits (B, C)
            target: Ground truth labels (B,)

        Returns:
            Batch top-k accuracy
        """
        with torch.no_grad():
            batch_size = target.size(0)
            _, pred = output.topk(min(self.k, output.size(1)), dim=1, largest=True, sorted=True)
            pred = pred.t()
            correct = pred.eq(target.view(1, -1).expand_as(pred))
            correct_k = correct[:min(self.k, output.size(1))].reshape(-1).float().sum(0)

            self.correct += correct_k.item()
            self.total += batch_size

            return correct_k.item() / batch_size

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0

    def reset(self) -> None:
        self.correct = 0
        self.total = 0
