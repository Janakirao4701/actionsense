"""Tests for model architectures."""

import pytest
import torch

from actionsense.models.registry import get_model, list_models


class TestModelRegistry:
    """Test model registry and factory."""

    def test_list_models(self):
        models = list_models()
        assert len(models) >= 4
        names = [m["name"] for m in models]
        assert "cnn_lstm" in names
        assert "resnet3d" in names
        assert "video_transformer" in names

    def test_get_unknown_model(self):
        with pytest.raises(ValueError, match="Unknown model"):
            get_model("nonexistent_model")


class TestCNNLSTM:
    """Test CNN + LSTM architecture."""

    def test_forward_shape(self, device, num_classes):
        model = get_model("cnn_lstm", num_classes=num_classes, backbone="resnet18", pretrained=False)
        model = model.to(device)
        x = torch.randn(2, 16, 3, 224, 224, device=device)
        out = model(x)
        assert out.shape == (2, num_classes)

    def test_small_backbone(self, device):
        model = get_model("cnn_lstm", num_classes=10, backbone="resnet18", pretrained=False)
        model = model.to(device)
        x = torch.randn(1, 8, 3, 224, 224, device=device)
        out = model(x)
        assert out.shape == (1, 10)

    def test_parameter_count(self):
        model = get_model("cnn_lstm", num_classes=101, backbone="resnet18", pretrained=False)
        assert model.num_parameters > 0
        assert model.num_trainable_parameters > 0


class TestResNet3D:
    """Test 3D CNN architecture."""

    def test_forward_shape(self, device, num_classes):
        model = get_model("resnet3d", num_classes=num_classes, pretrained=False)
        model = model.to(device)
        x = torch.randn(2, 16, 3, 224, 224, device=device)
        out = model(x)
        assert out.shape == (2, num_classes)


class TestVideoTransformer:
    """Test Video Transformer architecture."""

    def test_forward_shape(self, device):
        model = get_model(
            "video_transformer",
            num_classes=10,
            embed_dim=128,
            depth=2,
            num_heads=4,
            clip_length=16,
            resolution=224,
        )
        model = model.to(device)
        x = torch.randn(1, 16, 3, 224, 224, device=device)
        out = model(x)
        assert out.shape == (1, 10)

    def test_parameter_count(self):
        model = get_model(
            "video_transformer",
            num_classes=10,
            embed_dim=128,
            depth=2,
            num_heads=4,
        )
        assert model.num_parameters > 0
