"""
ActionSense — Training Engine.

Production-grade training loop with mixed precision, gradient accumulation,
MLflow logging, checkpointing, and early stopping.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from actionsense.training.callbacks import CallbackManager, EarlyStopping, ModelCheckpoint
from actionsense.training.evaluator import evaluate_model
from actionsense.training.optimizer import create_optimizer, create_scheduler
from actionsense.utils.device import configure_cuda_optimizations, get_optimal_device
from actionsense.utils.metrics import AverageMeter, TopKAccuracy
from config.settings import get_training_config

logger = logging.getLogger(__name__)


class ActionTrainer:
    """
    End-to-end training engine for action recognition models.

    Features:
        - Mixed precision training (AMP) with GradScaler
        - Gradient accumulation for large effective batch sizes
        - MixUp / CutMix data augmentation
        - Label smoothing cross-entropy loss
        - Learning rate warmup + cosine annealing
        - Model checkpointing (best + periodic)
        - Early stopping with patience
        - MLflow experiment tracking
        - Rich progress bars with live metrics
        - torch.compile optimization (PyTorch 2.0+)
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Optional[Dict[str, Any]] = None,
        device: Optional[torch.device] = None,
        output_dir: str | Path = "./data/checkpoints",
        experiment_name: str = "actionsense",
        run_name: Optional[str] = None,
    ):
        self.config = config or {}
        self.tc = get_training_config(**self.config)

        # Device setup
        self.device = device or get_optimal_device()
        configure_cuda_optimizations()

        # Model
        self.model = model.to(self.device)

        # Compile model for faster training (PyTorch 2.0+)
        if hasattr(torch, "compile") and self.device.type == "cuda":
            try:
                self.model = torch.compile(self.model, mode="reduce-overhead")
                logger.info("⚡ Model compiled with torch.compile")
            except Exception as e:
                logger.warning(f"torch.compile failed, using eager mode: {e}")

        # Data loaders
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Optimizer & Scheduler
        self.optimizer = create_optimizer(
            self.model,
            name=self.tc.optimizer,
            lr=self.tc.learning_rate,
            weight_decay=self.tc.weight_decay,
        )

        self.scheduler = create_scheduler(
            self.optimizer,
            name=self.tc.scheduler,
            epochs=self.tc.epochs,
            warmup_epochs=self.tc.warmup_epochs,
            min_lr=self.tc.min_lr,
        )

        # Loss function (with label smoothing)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=self.tc.label_smoothing)

        # Mixed precision
        self.scaler = GradScaler("cuda", enabled=self.tc.use_amp)
        self.use_amp = self.tc.use_amp

        # Output
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Callbacks
        self.callbacks = CallbackManager([
            ModelCheckpoint(
                save_dir=self.output_dir,
                monitor="val_top1",
                mode="max",
                save_every_n_epochs=self.tc.save_every_n_epochs,
                keep_top_k=self.tc.keep_top_k_checkpoints,
            ),
            EarlyStopping(
                patience=self.tc.early_stopping_patience,
                min_delta=self.tc.early_stopping_min_delta,
                monitor="val_top1",
                mode="max",
            ),
        ])

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = 0.0
        self.history: List[Dict] = []

        # MLflow tracking
        self.experiment_name = experiment_name
        self.run_name = run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self._mlflow_run = None

    def train(self, epochs: Optional[int] = None, resume_from: Optional[str] = None) -> Dict:
        """
        Run the full training loop.

        Args:
            epochs: Override number of training epochs
            resume_from: Path to checkpoint to resume from

        Returns:
            Dictionary with training results and best metrics
        """
        num_epochs = epochs or self.tc.epochs

        if resume_from:
            self._load_checkpoint(resume_from)

        # Initialize MLflow
        self._init_mlflow()

        logger.info("=" * 70)
        logger.info(f"🚀 Starting Training: {self.experiment_name}")
        logger.info(f"   Model: {self.model.__class__.__name__}")
        logger.info(f"   Device: {self.device}")
        logger.info(f"   Epochs: {num_epochs}")
        logger.info(f"   Batch Size: {self.tc.batch_size}")
        logger.info(f"   Learning Rate: {self.tc.learning_rate}")
        logger.info(f"   AMP: {self.use_amp}")
        logger.info("=" * 70)

        start_time = time.time()

        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch

            # Train epoch
            train_metrics = self._train_epoch(epoch, num_epochs)

            # Validate
            val_metrics = self._validate_epoch(epoch, num_epochs)

            # Combined metrics
            epoch_metrics = {
                "epoch": epoch,
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()},
                "lr": self.optimizer.param_groups[0]["lr"],
            }
            self.history.append(epoch_metrics)

            # Step scheduler
            if self.scheduler:
                self.scheduler.step()

            # Callbacks
            should_stop = self.callbacks.on_epoch_end(
                epoch=epoch,
                model=self.model,
                optimizer=self.optimizer,
                metrics=epoch_metrics,
            )

            # Log to MLflow
            self._log_mlflow(epoch_metrics, epoch)

            # Update best metric
            val_top1 = val_metrics.get("top1", 0.0)
            if val_top1 > self.best_metric:
                self.best_metric = val_top1
                logger.info(f"🏆 New best accuracy: {val_top1:.4f}")

            # Print epoch summary
            self._print_epoch_summary(epoch, num_epochs, train_metrics, val_metrics)

            if should_stop:
                logger.info(f"⏹️  Early stopping at epoch {epoch}")
                break

        elapsed = time.time() - start_time

        # Final results
        results = {
            "best_val_top1": self.best_metric,
            "total_epochs": self.current_epoch + 1,
            "training_time_minutes": elapsed / 60,
            "history": self.history,
        }

        # Save final model and results
        self._save_final(results)
        self._end_mlflow()

        logger.info(f"✅ Training complete in {elapsed / 60:.1f}min | Best: {self.best_metric:.4f}")
        return results

    def _train_epoch(self, epoch: int, total_epochs: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()

        loss_meter = AverageMeter("loss")
        top1_meter = TopKAccuracy(k=1)
        top5_meter = TopKAccuracy(k=5)

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch + 1}/{total_epochs} [Train]",
            ncols=100,
            leave=False,
        )

        self.optimizer.zero_grad()

        for batch_idx, (videos, labels) in enumerate(pbar):
            videos = videos.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # MixUp augmentation
            if self.tc.use_mixup and np.random.random() < 0.5:
                from actionsense.data.transforms import mixup_data
                videos, labels_a, labels_b, lam = mixup_data(videos, labels, self.tc.mixup_alpha)
                mixed = True
            else:
                mixed = False

            # Forward pass with AMP
            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(videos)

                if mixed:
                    loss = lam * self.criterion(logits, labels_a) + (1 - lam) * self.criterion(logits, labels_b)
                else:
                    loss = self.criterion(logits, labels)

                loss = loss / self.tc.accumulation_steps

            # Backward pass
            self.scaler.scale(loss).backward()

            # Gradient accumulation
            if (batch_idx + 1) % self.tc.accumulation_steps == 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.tc.gradient_clip_max_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            # Metrics
            loss_meter.update(loss.item() * self.tc.accumulation_steps, videos.size(0))
            if not mixed:
                top1_meter.update(logits, labels)
                top5_meter.update(logits, labels)

            self.global_step += 1

            # Progress bar
            pbar.set_postfix({
                "loss": f"{loss_meter.avg:.4f}",
                "top1": f"{top1_meter.accuracy:.3f}",
                "lr": f"{self.optimizer.param_groups[0]['lr']:.2e}",
            })

        return {
            "loss": loss_meter.avg,
            "top1": top1_meter.accuracy,
            "top5": top5_meter.accuracy,
        }

    @torch.no_grad()
    def _validate_epoch(self, epoch: int, total_epochs: int) -> Dict[str, float]:
        """Validate for one epoch."""
        self.model.eval()

        loss_meter = AverageMeter("val_loss")
        top1_meter = TopKAccuracy(k=1)
        top5_meter = TopKAccuracy(k=5)

        pbar = tqdm(
            self.val_loader,
            desc=f"Epoch {epoch + 1}/{total_epochs} [Val]",
            ncols=100,
            leave=False,
        )

        for videos, labels in pbar:
            videos = videos.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(videos)
                loss = self.criterion(logits, labels)

            loss_meter.update(loss.item(), videos.size(0))
            top1_meter.update(logits, labels)
            top5_meter.update(logits, labels)

            pbar.set_postfix({
                "loss": f"{loss_meter.avg:.4f}",
                "top1": f"{top1_meter.accuracy:.3f}",
            })

        return {
            "loss": loss_meter.avg,
            "top1": top1_meter.accuracy,
            "top5": top5_meter.accuracy,
        }

    def _print_epoch_summary(
        self, epoch: int, total: int,
        train: Dict, val: Dict,
    ) -> None:
        """Print formatted epoch summary."""
        lr = self.optimizer.param_groups[0]["lr"]
        logger.info(
            f"Epoch {epoch + 1}/{total} │ "
            f"Train Loss: {train['loss']:.4f} Acc: {train['top1']:.4f} │ "
            f"Val Loss: {val['loss']:.4f} Acc: {val['top1']:.4f} │ "
            f"LR: {lr:.2e}"
        )

    def _save_final(self, results: Dict) -> None:
        """Save final model and training results."""
        # Save results JSON
        results_path = self.output_dir / "training_results.json"
        serializable = {k: v for k, v in results.items() if k != "history"}
        serializable["history"] = [
            {k: float(v) if isinstance(v, (float, np.floating)) else v
             for k, v in epoch.items()}
            for epoch in results["history"]
        ]
        with open(results_path, "w") as f:
            json.dump(serializable, f, indent=2)

        # Save final model
        final_path = self.output_dir / "final_model.pth"
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epoch": self.current_epoch,
            "best_metric": self.best_metric,
        }, final_path)

        logger.info(f"💾 Saved: {results_path}, {final_path}")

    def _load_checkpoint(self, path: str) -> None:
        """Resume training from a checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint.get("epoch", 0) + 1
        self.best_metric = checkpoint.get("best_metric", 0.0)
        logger.info(f"📂 Resumed from epoch {self.current_epoch}, best: {self.best_metric:.4f}")

    def _init_mlflow(self) -> None:
        """Initialize MLflow tracking."""
        try:
            import mlflow
            mlflow.set_experiment(self.experiment_name)
            self._mlflow_run = mlflow.start_run(run_name=self.run_name)
            mlflow.log_params({
                "model": self.model.__class__.__name__,
                "optimizer": self.tc.optimizer,
                "lr": self.tc.learning_rate,
                "batch_size": self.tc.batch_size,
                "epochs": self.tc.epochs,
                "use_amp": self.tc.use_amp,
            })
            logger.info(f"📊 MLflow run started: {self.run_name}")
        except Exception as e:
            logger.warning(f"MLflow not available: {e}")

    def _log_mlflow(self, metrics: Dict, step: int) -> None:
        """Log metrics to MLflow."""
        try:
            import mlflow
            if self._mlflow_run:
                mlflow.log_metrics(
                    {k: v for k, v in metrics.items() if isinstance(v, (int, float))},
                    step=step,
                )
        except Exception:
            pass

    def _end_mlflow(self) -> None:
        """End MLflow run."""
        try:
            import mlflow
            if self._mlflow_run:
                mlflow.end_run()
        except Exception:
            pass
