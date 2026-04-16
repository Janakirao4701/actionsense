"""
ActionSense — 3D CNN Architecture (ResNet3D / SlowFast).

3D convolutional networks for spatiotemporal video understanding.
Uses torchvision's r3d_18 or builds custom R(2+1)D variants.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class ResNet3D(nn.Module):
    """
    3D ResNet for video action recognition.

    Uses inflated 3D convolutions to process spatiotemporal video data.
    Supports R3D-18 (from torchvision) and custom deeper variants.
    """

    def __init__(
        self,
        num_classes: int = 101,
        depth: int = 18,
        pretrained: bool = True,
        dropout: float = 0.5,
        freeze_stages: int = 0,
    ):
        super().__init__()
        self.num_classes = num_classes

        if depth == 18:
            from torchvision.models.video import r3d_18, R3D_18_Weights

            weights = R3D_18_Weights.KINETICS400_V1 if pretrained else None
            base_model = r3d_18(weights=weights)

            # Replace classification head
            self.features = nn.Sequential(*list(base_model.children())[:-1])
            feature_dim = 512

        else:
            # Build custom 3D ResNet
            self.features = self._build_custom_3d(depth)
            feature_dim = 512

        # Freeze early stages
        if freeze_stages > 0:
            self._freeze_stages(freeze_stages)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes),
        )

        logger.info(f"ResNet3D-{depth}: pretrained={pretrained} → {num_classes} classes")

    def _build_custom_3d(self, depth: int) -> nn.Sequential:
        """Build custom 3D ResNet backbone."""
        return nn.Sequential(
            nn.Conv3d(3, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            self._make_3d_layer(64, 64, 2),
            self._make_3d_layer(64, 128, 2, stride=2),
            self._make_3d_layer(128, 256, 2, stride=2),
            self._make_3d_layer(256, 512, 2, stride=2),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
        )

    def _make_3d_layer(self, in_channels: int, out_channels: int, blocks: int, stride: int = 1) -> nn.Sequential:
        """Build a 3D residual layer."""
        layers = [Basic3DBlock(in_channels, out_channels, stride)]
        for _ in range(1, blocks):
            layers.append(Basic3DBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def _freeze_stages(self, num_stages: int) -> None:
        """Freeze early feature extraction stages."""
        for i, child in enumerate(self.features.children()):
            if i < num_stages:
                for param in child.parameters():
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Video tensor (B, T, C, H, W) or (B, C, T, H, W)

        Returns:
            Logits (B, num_classes)
        """
        # Handle both input formats
        if x.dim() == 5 and x.shape[1] != 3:
            # (B, T, C, H, W) → (B, C, T, H, W)
            x = x.permute(0, 2, 1, 3, 4)

        features = self.features(x)
        features = features.flatten(1)
        logits = self.classifier(features)
        return logits


class Basic3DBlock(nn.Module):
    """Basic 3D residual block."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()

        self.conv1 = nn.Conv3d(
            in_channels, out_channels, kernel_size=3,
            stride=(1, stride, stride), padding=1, bias=False,
        )
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False,
        )
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1,
                          stride=(1, stride, stride), bias=False),
                nn.BatchNorm3d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.downsample:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


class R2Plus1D(nn.Module):
    """
    R(2+1)D Architecture.

    Decomposes 3D convolutions into separate spatial (2D) and temporal (1D)
    components for more efficient and effective spatiotemporal modeling.
    """

    def __init__(
        self,
        num_classes: int = 101,
        pretrained: bool = True,
        dropout: float = 0.5,
    ):
        super().__init__()

        from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights

        weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
        base_model = r2plus1d_18(weights=weights)

        self.features = nn.Sequential(*list(base_model.children())[:-1])
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

        logger.info(f"R(2+1)D-18: pretrained={pretrained} → {num_classes} classes")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 5 and x.shape[1] != 3:
            x = x.permute(0, 2, 1, 3, 4)

        features = self.features(x)
        features = features.flatten(1)
        return self.classifier(features)
