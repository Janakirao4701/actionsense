"""ActionSense Test Suite — Shared Fixtures."""

import sys
from pathlib import Path

import pytest
import torch
import numpy as np

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def device():
    """Get test device (CPU for CI, GPU if available)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def dummy_video_tensor():
    """Create a dummy video tensor (B, T, C, H, W)."""
    return torch.randn(2, 16, 3, 224, 224)


@pytest.fixture
def dummy_frames():
    """Create dummy video frames as numpy array (T, H, W, C)."""
    return np.random.randint(0, 255, (16, 224, 224, 3), dtype=np.uint8)


@pytest.fixture
def dummy_labels():
    """Create dummy labels."""
    return torch.randint(0, 101, (2,))


@pytest.fixture
def num_classes():
    """Default number of classes."""
    return 101
