"""
ActionSense — Optimizer & Scheduler Factory.

Creates optimizers and learning rate schedulers with best-practice defaults.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import SGD, Adam, AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    LambdaLR,
    OneCycleLR,
    ReduceLROnPlateau,
    StepLR,
)

logger = logging.getLogger(__name__)


def create_optimizer(
    model: nn.Module,
    name: str = "adamw",
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    momentum: float = 0.9,
    betas: tuple = (0.9, 0.999),
    no_decay_keywords: list = None,
) -> torch.optim.Optimizer:
    """
    Create an optimizer with parameter group separation.

    Separates parameters into weight-decay and no-weight-decay groups
    (bias and LayerNorm parameters are excluded from weight decay).

    Args:
        model: PyTorch model
        name: Optimizer name (adamw, adam, sgd, lars)
        lr: Learning rate
        weight_decay: Weight decay coefficient
        momentum: Momentum (for SGD)
        betas: Beta coefficients (for Adam/AdamW)
        no_decay_keywords: Additional parameter name keywords to exclude from decay

    Returns:
        Configured optimizer
    """
    no_decay = no_decay_keywords or []
    no_decay_defaults = ["bias", "LayerNorm", "layernorm", "layer_norm", "bn", "norm"]
    no_decay.extend(no_decay_defaults)

    # Separate parameters
    decay_params = []
    no_decay_params = []

    for param_name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if any(nd in param_name for nd in no_decay):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    name = name.lower()
    if name == "adamw":
        optimizer = AdamW(param_groups, lr=lr, betas=betas, eps=1e-8)
    elif name == "adam":
        optimizer = Adam(param_groups, lr=lr, betas=betas, eps=1e-8)
    elif name == "sgd":
        optimizer = SGD(param_groups, lr=lr, momentum=momentum, nesterov=True)
    else:
        raise ValueError(f"Unknown optimizer: {name}. Use: adamw, adam, sgd")

    total_params = sum(len(g["params"]) for g in param_groups)
    logger.info(
        f"Optimizer: {name} | LR: {lr} | WD: {weight_decay} | "
        f"Params: {len(decay_params)} decay + {len(no_decay_params)} no-decay"
    )

    return optimizer


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    name: str = "cosine",
    epochs: int = 50,
    warmup_epochs: int = 5,
    min_lr: float = 1e-6,
    steps_per_epoch: Optional[int] = None,
    **kwargs,
) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
    """
    Create a learning rate scheduler with optional warmup.

    Args:
        optimizer: PyTorch optimizer
        name: Scheduler name (cosine, step, plateau, onecycle, warmup_cosine)
        epochs: Total training epochs
        warmup_epochs: Number of warmup epochs
        min_lr: Minimum learning rate
        steps_per_epoch: Steps per epoch (for OneCycleLR)

    Returns:
        LR scheduler
    """
    name = name.lower()

    if name == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer, T_max=epochs - warmup_epochs, eta_min=min_lr,
        )
    elif name == "step":
        step_size = kwargs.get("step_size", epochs // 3)
        gamma = kwargs.get("gamma", 0.1)
        scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif name == "plateau":
        scheduler = ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=5, min_lr=min_lr,
        )
    elif name == "onecycle":
        if steps_per_epoch is None:
            raise ValueError("steps_per_epoch required for OneCycleLR")
        max_lr = optimizer.param_groups[0]["lr"]
        scheduler = OneCycleLR(
            optimizer, max_lr=max_lr,
            total_steps=steps_per_epoch * epochs,
        )
    elif name == "warmup_cosine":
        scheduler = _create_warmup_cosine(optimizer, warmup_epochs, epochs, min_lr)
    elif name == "none":
        return None
    else:
        raise ValueError(f"Unknown scheduler: {name}")

    # Wrap with warmup if applicable
    if warmup_epochs > 0 and name not in ("onecycle", "warmup_cosine"):
        scheduler = _WarmupScheduler(optimizer, scheduler, warmup_epochs)

    logger.info(f"Scheduler: {name} | Warmup: {warmup_epochs} epochs | Min LR: {min_lr}")
    return scheduler


def _create_warmup_cosine(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int,
    total_epochs: int,
    min_lr: float,
) -> LambdaLR:
    """Create a warmup + cosine annealing schedule."""
    import math

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        return max(min_lr / optimizer.defaults["lr"], 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


class _WarmupScheduler(torch.optim.lr_scheduler.LRScheduler):
    """Wraps a scheduler with linear warmup."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        base_scheduler: torch.optim.lr_scheduler.LRScheduler,
        warmup_epochs: int,
    ):
        self.base_scheduler = base_scheduler
        self.warmup_epochs = warmup_epochs
        self.base_lrs_saved = [group["lr"] for group in optimizer.param_groups]
        super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            alpha = (self.last_epoch + 1) / self.warmup_epochs
            return [base_lr * alpha for base_lr in self.base_lrs_saved]
        return self.base_scheduler.get_lr()

    def step(self, epoch=None):
        if self.last_epoch >= self.warmup_epochs:
            self.base_scheduler.step(epoch)
        super().step(epoch)
