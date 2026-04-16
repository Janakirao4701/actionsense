"""
ActionSense — Optical Flow Computation.

Dense optical flow extraction using Farnebäck (CPU) and RAFT (GPU) methods.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)


class OpticalFlowExtractor:
    """
    Compute dense optical flow between consecutive frames.

    Supports Farnebäck (CPU, fast) and TV-L1 (CPU, accurate) methods.
    """

    def __init__(self, method: str = "farneback"):
        self.method = method.lower()

        if self.method == "farneback":
            self._flow_params = dict(
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0,
            )
        elif self.method == "tvl1":
            self._tvl1 = cv2.optflow.DualTVL1OpticalFlow_create() if hasattr(cv2, 'optflow') else None
        else:
            raise ValueError(f"Unknown method: {method}. Use 'farneback' or 'tvl1'")

    def compute_flow(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray,
    ) -> np.ndarray:
        """
        Compute optical flow between two frames.

        Args:
            frame1: First frame (H, W, C) RGB uint8
            frame2: Second frame (H, W, C) RGB uint8

        Returns:
            Flow field (H, W, 2) as float32
        """
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_RGB2GRAY)

        if self.method == "farneback":
            flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, **self._flow_params)
        elif self.method == "tvl1" and self._tvl1:
            flow = self._tvl1.calc(gray1, gray2, None)
        else:
            flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, **self._flow_params)

        return flow

    def compute_flow_sequence(
        self,
        frames: np.ndarray,
    ) -> np.ndarray:
        """
        Compute optical flow for a sequence of frames.

        Args:
            frames: Video frames (T, H, W, C) RGB uint8

        Returns:
            Flow sequence (T-1, H, W, 2) float32
        """
        flows = []
        for i in range(len(frames) - 1):
            flow = self.compute_flow(frames[i], frames[i + 1])
            flows.append(flow)

        return np.stack(flows)

    def compute_flow_tensor(
        self,
        frames: np.ndarray,
    ) -> torch.Tensor:
        """
        Compute optical flow and return as PyTorch tensor.

        Args:
            frames: Video frames (T, H, W, C) RGB uint8

        Returns:
            Flow tensor (T-1, 2, H, W) float32
        """
        flows = self.compute_flow_sequence(frames)
        # (T-1, H, W, 2) → (T-1, 2, H, W)
        tensor = torch.from_numpy(flows).float().permute(0, 3, 1, 2)
        return tensor


def flow_to_rgb(flow: np.ndarray) -> np.ndarray:
    """
    Convert optical flow to RGB visualization using HSV color wheel.

    Args:
        flow: Optical flow (H, W, 2)

    Returns:
        RGB visualization (H, W, 3) uint8
    """
    h, w = flow.shape[:2]
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2  # Hue = direction
    hsv[..., 1] = 255  # Full saturation
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)  # Value = magnitude

    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return rgb


def compute_motion_magnitude(flow: np.ndarray) -> np.ndarray:
    """
    Compute motion magnitude from optical flow.

    Args:
        flow: Optical flow (H, W, 2)

    Returns:
        Magnitude map (H, W) float32
    """
    return np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
