"""
ActionSense — Spatial-Temporal Feature Descriptors.

Computes HOG, motion histograms, and spatial-temporal feature vectors.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from torch import nn

logger = logging.getLogger(__name__)


class SpatialTemporalDescriptor:
    """
    Computes spatial-temporal descriptors from video clips.

    Combines appearance (spatial) and motion (temporal) features.
    """

    def __init__(
        self,
        spatial_size: Tuple[int, int] = (64, 64),
        temporal_bins: int = 8,
        hog_orientations: int = 9,
        hog_cell_size: int = 8,
    ):
        self.spatial_size = spatial_size
        self.temporal_bins = temporal_bins
        self.hog_orientations = hog_orientations
        self.hog_cell_size = hog_cell_size

        # Initialize HOG descriptor
        self.hog = cv2.HOGDescriptor(
            _winSize=(spatial_size[0], spatial_size[1]),
            _blockSize=(hog_cell_size * 2, hog_cell_size * 2),
            _blockStride=(hog_cell_size, hog_cell_size),
            _cellSize=(hog_cell_size, hog_cell_size),
            _nbins=hog_orientations,
        )

    def compute_hog_features(self, frame: np.ndarray) -> np.ndarray:
        """Compute HOG features for a single frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) if frame.ndim == 3 else frame
        gray = cv2.resize(gray, self.spatial_size)
        features = self.hog.compute(gray)
        return features.flatten()

    def compute_motion_histogram(self, flow: np.ndarray, bins: int = 36) -> np.ndarray:
        """
        Compute motion histogram from optical flow.

        Args:
            flow: Optical flow (H, W, 2)
            bins: Number of direction bins

        Returns:
            Motion histogram (bins + 1,) including magnitude bin
        """
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        ang_degrees = ang * 180 / np.pi

        # Direction histogram
        hist, _ = np.histogram(ang_degrees, bins=bins, range=(0, 360), weights=mag)
        hist = hist / (hist.sum() + 1e-7)

        # Add mean magnitude feature
        mean_mag = mag.mean()
        return np.concatenate([hist, [mean_mag]])

    def compute_clip_descriptor(self, frames: np.ndarray) -> np.ndarray:
        """
        Compute spatial-temporal descriptor for a video clip.

        Args:
            frames: Video frames (T, H, W, C) RGB uint8

        Returns:
            Descriptor vector combining spatial and temporal features
        """
        # Spatial features (HOG on key frames)
        key_indices = np.linspace(0, len(frames) - 1, self.temporal_bins, dtype=int)
        spatial_features = []
        for idx in key_indices:
            hog_feat = self.compute_hog_features(frames[idx])
            spatial_features.append(hog_feat)

        # Temporal features (motion histograms)
        temporal_features = []
        for i in range(len(frames) - 1):
            gray1 = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
            gray2 = cv2.cvtColor(frames[i + 1], cv2.COLOR_RGB2GRAY)
            flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            motion_hist = self.compute_motion_histogram(flow)
            temporal_features.append(motion_hist)

        # Combine
        spatial = np.concatenate(spatial_features)
        temporal = np.concatenate(temporal_features) if temporal_features else np.array([])

        return np.concatenate([spatial, temporal])

    def compute_clip_descriptor_tensor(self, frames: np.ndarray) -> torch.Tensor:
        """Compute descriptor and return as tensor."""
        desc = self.compute_clip_descriptor(frames)
        return torch.from_numpy(desc).float()


class TemporalGradientFeature(nn.Module):
    """
    Learnable temporal gradient features.

    Computes temporal differences and gradients as additional input channels.
    """

    def __init__(self, mode: str = "difference"):
        super().__init__()
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute temporal gradient features.

        Args:
            x: Input video tensor (B, T, C, H, W)

        Returns:
            Gradient features (B, T-1, C, H, W) or concatenated (B, T-1, 2*C, H, W)
        """
        if self.mode == "difference":
            # Simple frame differences
            return x[:, 1:] - x[:, :-1]
        elif self.mode == "concat":
            # Concatenate frame pairs with their differences
            diff = x[:, 1:] - x[:, :-1]
            return torch.cat([x[:, 1:], diff], dim=2)
        else:
            return x[:, 1:] - x[:, :-1]
