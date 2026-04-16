"""
ActionSense — Pretrained Backbone Loader.

Loads and configures pretrained CNN/ViT backbones for transfer learning.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def load_backbone(
    name: str,
    pretrained: bool = True,
    freeze: bool = False,
    num_classes: Optional[int] = None,
) -> Tuple[nn.Module, int]:
    """
    Load a pretrained backbone network.

    Args:
        name: Backbone name (resnet50, efficientnet_b0, vit_base, swin_tiny, etc.)
        pretrained: Use pretrained weights
        freeze: Freeze all backbone parameters
        num_classes: If provided, replace classifier head

    Returns:
        (model, feature_dim) tuple
    """
    name = name.lower().replace("-", "_")

    if name.startswith("resnet"):
        model, feat_dim = _load_resnet(name, pretrained)
    elif name.startswith("efficientnet"):
        model, feat_dim = _load_efficientnet(name, pretrained)
    elif name.startswith("vit"):
        model, feat_dim = _load_vit(name, pretrained)
    elif name.startswith("swin"):
        model, feat_dim = _load_swin(name, pretrained)
    else:
        # Try loading from timm
        model, feat_dim = _load_timm(name, pretrained, num_classes)
        if freeze:
            freeze_model(model)
        return model, feat_dim

    if freeze:
        freeze_model(model)

    logger.info(f"Loaded backbone: {name} (features={feat_dim}, frozen={freeze})")
    return model, feat_dim


def _load_resnet(name: str, pretrained: bool) -> Tuple[nn.Module, int]:
    """Load ResNet backbone."""
    import torchvision.models as models

    weights_map = {
        "resnet18": ("ResNet18_Weights", 512),
        "resnet34": ("ResNet34_Weights", 512),
        "resnet50": ("ResNet50_Weights", 2048),
        "resnet101": ("ResNet101_Weights", 2048),
    }

    if name not in weights_map:
        raise ValueError(f"Unknown ResNet variant: {name}")

    weights_name, feat_dim = weights_map[name]
    weights = getattr(models, weights_name).IMAGENET1K_V2 if pretrained else None
    model = getattr(models, name)(weights=weights)

    # Remove classifier
    model.fc = nn.Identity()

    return model, feat_dim


def _load_efficientnet(name: str, pretrained: bool) -> Tuple[nn.Module, int]:
    """Load EfficientNet backbone."""
    import torchvision.models as models

    dim_map = {
        "efficientnet_b0": 1280,
        "efficientnet_b1": 1280,
        "efficientnet_b2": 1408,
        "efficientnet_b3": 1536,
        "efficientnet_b4": 1792,
        "efficientnet_b5": 2048,
    }

    feat_dim = dim_map.get(name, 1280)
    weights = "IMAGENET1K_V1" if pretrained else None
    model = getattr(models, name)(weights=weights)
    model.classifier = nn.Identity()

    return model, feat_dim


def _load_vit(name: str, pretrained: bool) -> Tuple[nn.Module, int]:
    """Load Vision Transformer backbone."""
    import torchvision.models as models

    dim_map = {
        "vit_b_16": 768,
        "vit_b_32": 768,
        "vit_l_16": 1024,
        "vit_l_32": 1024,
        "vit_base_patch16_224": 768,
        "vit_large_patch16_224": 1024,
    }

    # Map common names to torchvision names
    tv_name_map = {
        "vit_base_patch16_224": "vit_b_16",
        "vit_large_patch16_224": "vit_l_16",
    }

    tv_name = tv_name_map.get(name, name)
    feat_dim = dim_map.get(name, dim_map.get(tv_name, 768))

    weights = "IMAGENET1K_V1" if pretrained else None
    model = getattr(models, tv_name)(weights=weights)
    model.heads = nn.Identity()

    return model, feat_dim


def _load_swin(name: str, pretrained: bool) -> Tuple[nn.Module, int]:
    """Load Swin Transformer backbone."""
    import torchvision.models as models

    dim_map = {
        "swin_t": 768,
        "swin_s": 768,
        "swin_b": 1024,
        "swin_tiny_patch4_window7_224": 768,
        "swin_base_patch4_window7_224": 1024,
    }

    tv_name_map = {
        "swin_tiny_patch4_window7_224": "swin_t",
        "swin_base_patch4_window7_224": "swin_b",
    }

    tv_name = tv_name_map.get(name, name)
    feat_dim = dim_map.get(name, dim_map.get(tv_name, 768))

    weights = "IMAGENET1K_V1" if pretrained else None
    model = getattr(models, tv_name)(weights=weights)
    model.head = nn.Identity()

    return model, feat_dim


def _load_timm(name: str, pretrained: bool, num_classes: Optional[int]) -> Tuple[nn.Module, int]:
    """Load backbone from timm library."""
    try:
        import timm
        model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes or 0)
        feat_dim = model.num_features
        return model, feat_dim
    except ImportError:
        raise ImportError("timm required for this backbone: pip install timm")


def freeze_model(model: nn.Module) -> None:
    """Freeze all model parameters."""
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_model(model: nn.Module) -> None:
    """Unfreeze all model parameters."""
    for param in model.parameters():
        param.requires_grad = True


def freeze_bn(model: nn.Module) -> None:
    """Freeze batch normalization layers."""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()
            for param in m.parameters():
                param.requires_grad = False


def get_backbone_info() -> Dict[str, Dict]:
    """Get info about all available backbones."""
    return {
        "resnet18": {"family": "ResNet", "params_m": 11.7, "feat_dim": 512},
        "resnet34": {"family": "ResNet", "params_m": 21.8, "feat_dim": 512},
        "resnet50": {"family": "ResNet", "params_m": 25.6, "feat_dim": 2048},
        "resnet101": {"family": "ResNet", "params_m": 44.5, "feat_dim": 2048},
        "efficientnet_b0": {"family": "EfficientNet", "params_m": 5.3, "feat_dim": 1280},
        "efficientnet_b3": {"family": "EfficientNet", "params_m": 12.2, "feat_dim": 1536},
        "vit_base_patch16_224": {"family": "ViT", "params_m": 86.6, "feat_dim": 768},
        "swin_tiny_patch4_window7_224": {"family": "Swin", "params_m": 28.3, "feat_dim": 768},
    }
