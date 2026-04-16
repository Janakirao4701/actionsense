"""
ActionSense — Training Callbacks.

Checkpoint saving, early stopping, and learning rate scheduling callbacks.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class Callback:
    """Base callback class."""

    def on_epoch_end(self, epoch: int, model: nn.Module, optimizer: Any, metrics: Dict) -> bool:
        """Called at end of each epoch. Return True to stop training."""
        return False

    def on_train_end(self, model: nn.Module, metrics: Dict) -> None:
        """Called at end of training."""
        pass


class CallbackManager:
    """Manages multiple callbacks."""

    def __init__(self, callbacks: List[Callback]):
        self.callbacks = callbacks

    def on_epoch_end(self, **kwargs) -> bool:
        should_stop = False
        for cb in self.callbacks:
            if cb.on_epoch_end(**kwargs):
                should_stop = True
        return should_stop

    def on_train_end(self, **kwargs) -> None:
        for cb in self.callbacks:
            cb.on_train_end(**kwargs)


class ModelCheckpoint(Callback):
    """
    Save model checkpoints based on monitored metric.

    Saves best checkpoint and periodic checkpoints with top-K management.
    """

    def __init__(
        self,
        save_dir: str | Path,
        monitor: str = "val_top1",
        mode: str = "max",
        save_every_n_epochs: int = 5,
        keep_top_k: int = 3,
    ):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.mode = mode
        self.save_every_n_epochs = save_every_n_epochs
        self.keep_top_k = keep_top_k

        self.best_metric = float("-inf") if mode == "max" else float("inf")
        self.saved_checkpoints: List[tuple] = []  # (metric_value, path)

    def on_epoch_end(self, epoch: int, model: nn.Module, optimizer: Any, metrics: Dict) -> bool:
        current = metrics.get(self.monitor, 0)

        # Check if this is the best
        is_best = (
            (self.mode == "max" and current > self.best_metric) or
            (self.mode == "min" and current < self.best_metric)
        )

        if is_best:
            self.best_metric = current
            best_path = self.save_dir / "best_model.pth"
            self._save_checkpoint(model, optimizer, epoch, metrics, best_path)
            logger.info(f"💾 Best model saved: {self.monitor}={current:.4f}")

        # Periodic save
        if (epoch + 1) % self.save_every_n_epochs == 0:
            periodic_path = self.save_dir / f"checkpoint_epoch{epoch + 1}.pth"
            self._save_checkpoint(model, optimizer, epoch, metrics, periodic_path)

            self.saved_checkpoints.append((current, periodic_path))
            self._cleanup_old_checkpoints()

        return False

    def _save_checkpoint(
        self, model: nn.Module, optimizer: Any,
        epoch: int, metrics: Dict, path: Path,
    ) -> None:
        """Save a checkpoint."""
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float))},
            "best_metric": self.best_metric,
        }, path)

    def _cleanup_old_checkpoints(self) -> None:
        """Remove old checkpoints, keeping top-K."""
        if len(self.saved_checkpoints) <= self.keep_top_k:
            return

        # Sort by metric value
        reverse = self.mode == "max"
        self.saved_checkpoints.sort(key=lambda x: x[0], reverse=reverse)

        # Remove worst checkpoints
        while len(self.saved_checkpoints) > self.keep_top_k:
            _, path = self.saved_checkpoints.pop()
            if path.exists() and "best_model" not in path.name:
                path.unlink()
                logger.debug(f"🗑️ Removed old checkpoint: {path.name}")


class EarlyStopping(Callback):
    """
    Stop training when monitored metric stops improving.
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-4,
        monitor: str = "val_top1",
        mode: str = "max",
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.mode = mode

        self.best_metric = float("-inf") if mode == "max" else float("inf")
        self.counter = 0

    def on_epoch_end(self, epoch: int, model: nn.Module, optimizer: Any, metrics: Dict) -> bool:
        current = metrics.get(self.monitor, 0)

        if self.mode == "max":
            improved = current > self.best_metric + self.min_delta
        else:
            improved = current < self.best_metric - self.min_delta

        if improved:
            self.best_metric = current
            self.counter = 0
        else:
            self.counter += 1
            remaining = self.patience - self.counter
            if remaining > 0:
                logger.debug(f"EarlyStopping: no improvement for {self.counter}/{self.patience} epochs")

        return self.counter >= self.patience
