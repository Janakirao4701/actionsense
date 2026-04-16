"""
ActionSense — Model Registry & Factory.

Central registry for all model architectures with factory pattern.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Type

import torch.nn as nn

from config.constants import Architecture

logger = logging.getLogger(__name__)

# Global model registry
_MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {}


def register_model(name: str) -> Callable:
    """Decorator to register a model class."""
    def decorator(cls: Type[nn.Module]) -> Type[nn.Module]:
        _MODEL_REGISTRY[name.lower()] = cls
        return cls
    return decorator


def _ensure_models_registered() -> None:
    """Import and register all built-in model classes."""
    if _MODEL_REGISTRY:
        return

    from actionsense.models.cnn_lstm import CNNLSTM
    from actionsense.models.resnet3d import ResNet3D, R2Plus1D
    from actionsense.models.transformer import VideoTransformer

    _MODEL_REGISTRY["cnn_lstm"] = CNNLSTM
    _MODEL_REGISTRY["resnet3d"] = ResNet3D
    _MODEL_REGISTRY["r2plus1d"] = R2Plus1D
    _MODEL_REGISTRY["video_transformer"] = VideoTransformer
    _MODEL_REGISTRY["timesformer"] = VideoTransformer  # Alias


def get_model(name: str, **kwargs: Any) -> nn.Module:
    """
    Create a model instance by name.

    Args:
        name: Model architecture name
        **kwargs: Model constructor arguments

    Returns:
        Instantiated model

    Raises:
        ValueError: If model name is unknown
    """
    _ensure_models_registered()
    name = name.lower().replace("-", "_")

    if name not in _MODEL_REGISTRY:
        available = ", ".join(sorted(_MODEL_REGISTRY.keys()))
        raise ValueError(f"Unknown model: '{name}'. Available: {available}")

    model_cls = _MODEL_REGISTRY[name]
    model = model_cls(**kwargs)

    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info(
        f"📦 Created {name}: {total_params / 1e6:.1f}M params "
        f"({trainable / 1e6:.1f}M trainable)"
    )

    return model


def list_models() -> List[Dict[str, Any]]:
    """List all available model architectures."""
    _ensure_models_registered()

    models = []
    for name, cls in sorted(_MODEL_REGISTRY.items()):
        models.append({
            "name": name,
            "class": cls.__name__,
            "module": cls.__module__,
            "doc": (cls.__doc__ or "").strip().split("\n")[0],
        })

    return models
