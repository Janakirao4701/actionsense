"""
ActionSense — CNN + LSTM Architecture.

Two-stream architecture combining a CNN backbone for spatial features
with an LSTM for temporal modeling of action sequences.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torchvision.models as models

logger = logging.getLogger(__name__)


class CNNEncoder(nn.Module):
    """
    CNN feature extractor using pretrained backbones.

    Extracts per-frame spatial features from video clips.
    """

    BACKBONE_FEATURES = {
        "resnet18": 512,
        "resnet34": 512,
        "resnet50": 2048,
        "resnet101": 2048,
        "efficientnet_b0": 1280,
        "efficientnet_b3": 1536,
    }

    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        freeze_until_layer: Optional[int] = None,
    ):
        super().__init__()
        self.backbone_name = backbone
        self.feature_dim = self.BACKBONE_FEATURES.get(backbone, 2048)

        # Load pretrained backbone
        if backbone.startswith("resnet"):
            weights = "IMAGENET1K_V2" if pretrained else None
            base_model = getattr(models, backbone)(weights=weights)
            # Remove classification head
            self.features = nn.Sequential(*list(base_model.children())[:-1])

        elif backbone.startswith("efficientnet"):
            weights = "IMAGENET1K_V1" if pretrained else None
            base_model = getattr(models, backbone)(weights=weights)
            self.features = nn.Sequential(
                base_model.features,
                base_model.avgpool,
            )
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Freeze layers
        if freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False
            logger.info(f"Froze all {backbone} layers")

        elif freeze_until_layer is not None:
            for i, child in enumerate(self.features.children()):
                if i < freeze_until_layer:
                    for param in child.parameters():
                        param.requires_grad = False
            logger.info(f"Froze {backbone} layers 0-{freeze_until_layer - 1}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from a single frame.

        Args:
            x: Input frame (B, C, H, W)

        Returns:
            Feature vector (B, feature_dim)
        """
        features = self.features(x)
        return features.flatten(1)


class CNNLSTM(nn.Module):
    """
    CNN + LSTM model for video action recognition.

    Architecture:
        1. CNN backbone extracts per-frame spatial features
        2. LSTM models temporal dependencies across frames
        3. FC classification head produces action predictions

    Supports: ResNet-18/34/50/101, EfficientNet-B0/B3 backbones
    """

    def __init__(
        self,
        num_classes: int = 101,
        backbone: str = "resnet50",
        pretrained: bool = True,
        lstm_hidden_size: int = 512,
        lstm_num_layers: int = 2,
        lstm_dropout: float = 0.3,
        fc_dropout: float = 0.5,
        bidirectional: bool = True,
        freeze_backbone: bool = False,
        attention: bool = True,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.attention_enabled = attention

        # CNN encoder
        self.encoder = CNNEncoder(
            backbone=backbone,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )

        cnn_feature_dim = self.encoder.feature_dim
        lstm_input_dim = cnn_feature_dim

        # LSTM temporal model
        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0,
            bidirectional=bidirectional,
        )

        lstm_output_dim = lstm_hidden_size * (2 if bidirectional else 1)

        # Temporal attention
        if attention:
            self.attention_layer = nn.Sequential(
                nn.Linear(lstm_output_dim, lstm_output_dim // 4),
                nn.Tanh(),
                nn.Linear(lstm_output_dim // 4, 1),
            )

        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_output_dim),
            nn.Dropout(fc_dropout),
            nn.Linear(lstm_output_dim, lstm_hidden_size),
            nn.GELU(),
            nn.Dropout(fc_dropout * 0.5),
            nn.Linear(lstm_hidden_size, num_classes),
        )

        logger.info(
            f"CNN+LSTM: {backbone} → LSTM({lstm_hidden_size}x{lstm_num_layers}, "
            f"bi={bidirectional}) → {num_classes} classes"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for video classification.

        Args:
            x: Video tensor (B, T, C, H, W)

        Returns:
            Logits (B, num_classes)
        """
        batch_size, seq_len = x.shape[:2]

        # Extract per-frame features: (B*T, C, H, W) → (B*T, D)
        x = x.reshape(batch_size * seq_len, *x.shape[2:])
        features = self.encoder(x)

        # Reshape to sequence: (B, T, D)
        features = features.reshape(batch_size, seq_len, -1)

        # LSTM temporal modeling: (B, T, H)
        lstm_out, _ = self.lstm(features)

        # Temporal aggregation
        if self.attention_enabled:
            # Attention-weighted pooling
            attn_weights = self.attention_layer(lstm_out)  # (B, T, 1)
            attn_weights = torch.softmax(attn_weights, dim=1)
            context = (lstm_out * attn_weights).sum(dim=1)  # (B, H)
        else:
            # Use last hidden state
            context = lstm_out[:, -1, :]  # (B, H)

        # Classification
        logits = self.classifier(context)  # (B, num_classes)
        return logits

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
