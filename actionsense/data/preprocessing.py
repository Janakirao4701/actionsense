"""
ActionSense — Video Preprocessing Pipeline.

Frame extraction, normalization, and preprocessing for model input.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

from config.constants import DEFAULT_CLIP_LENGTH, DEFAULT_RESOLUTION, IMAGENET_MEAN, IMAGENET_STD

logger = logging.getLogger(__name__)


class VideoPreprocessor:
    """
    Pre-processes raw video into model-ready tensors.

    Pipeline: decode → sample → resize → normalize → tensor
    """

    def __init__(
        self,
        clip_length: int = DEFAULT_CLIP_LENGTH,
        resolution: int = DEFAULT_RESOLUTION,
        mean: List[float] = IMAGENET_MEAN,
        std: List[float] = IMAGENET_STD,
        sampling_strategy: str = "uniform",
    ):
        self.clip_length = clip_length
        self.resolution = resolution
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 1, 3)
        self.sampling_strategy = sampling_strategy

    def preprocess_video(self, video_path: str | Path) -> torch.Tensor:
        """
        Full preprocessing pipeline for a video file.

        Args:
            video_path: Path to video file

        Returns:
            Tensor of shape (1, T, C, H, W) ready for model input
        """
        frames = self._extract_frames(str(video_path))
        frames = self._resize_frames(frames)
        frames = self._normalize_frames(frames)
        tensor = self._to_tensor(frames)
        return tensor.unsqueeze(0)  # Add batch dimension

    def preprocess_frames(self, frames: np.ndarray) -> torch.Tensor:
        """
        Preprocess pre-extracted frames.

        Args:
            frames: Array of shape (T, H, W, C) in RGB uint8

        Returns:
            Tensor of shape (1, T, C, H, W)
        """
        frames = self._sample_frames(frames, self.clip_length)
        frames = self._resize_frames(frames)
        frames = self._normalize_frames(frames)
        tensor = self._to_tensor(frames)
        return tensor.unsqueeze(0)

    def _extract_frames(self, video_path: str) -> np.ndarray:
        """Extract and sample frames from video file."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        frames = []
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
        finally:
            cap.release()

        if not frames:
            raise ValueError(f"No frames extracted from: {video_path}")

        frames = np.stack(frames)
        return self._sample_frames(frames, self.clip_length)

    def _sample_frames(self, frames: np.ndarray, num_frames: int) -> np.ndarray:
        """Sample fixed number of frames with configurable strategy."""
        total = len(frames)

        if self.sampling_strategy == "uniform":
            indices = np.linspace(0, total - 1, num_frames, dtype=int)
        elif self.sampling_strategy == "random":
            indices = sorted(np.random.choice(total, size=min(num_frames, total), replace=total < num_frames))
        elif self.sampling_strategy == "center":
            center = total // 2
            start = max(0, center - num_frames // 2)
            indices = np.arange(start, min(start + num_frames, total))
        else:
            indices = np.linspace(0, total - 1, num_frames, dtype=int)

        # Pad if needed
        if len(indices) < num_frames:
            pad = np.full(num_frames - len(indices), indices[-1])
            indices = np.concatenate([indices, pad])

        return frames[indices[:num_frames]]

    def _resize_frames(self, frames: np.ndarray) -> np.ndarray:
        """Resize frames to target resolution."""
        resized = []
        for frame in frames:
            resized.append(
                cv2.resize(frame, (self.resolution, self.resolution), interpolation=cv2.INTER_LINEAR)
            )
        return np.stack(resized)

    def _normalize_frames(self, frames: np.ndarray) -> np.ndarray:
        """Normalize frames with ImageNet mean/std."""
        frames = frames.astype(np.float32) / 255.0
        frames = (frames - self.mean) / self.std
        return frames

    def _to_tensor(self, frames: np.ndarray) -> torch.Tensor:
        """Convert (T, H, W, C) numpy array to (T, C, H, W) tensor."""
        tensor = torch.from_numpy(frames).float()
        tensor = tensor.permute(0, 3, 1, 2)  # (T, H, W, C) → (T, C, H, W)
        return tensor


class FrameBuffer:
    """
    Sliding window frame buffer for real-time streaming inference.

    Maintains a fixed-size buffer of recent frames for clip-based prediction.
    """

    def __init__(
        self,
        clip_length: int = DEFAULT_CLIP_LENGTH,
        stride: int = 8,
        resolution: int = DEFAULT_RESOLUTION,
    ):
        self.clip_length = clip_length
        self.stride = stride
        self.resolution = resolution
        self.buffer: List[np.ndarray] = []
        self.frame_count = 0

    def add_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Add a frame to the buffer.

        Returns:
            Clip array (T, H, W, C) when buffer is full and stride reached, else None
        """
        # Resize frame
        frame = cv2.resize(frame, (self.resolution, self.resolution))
        self.buffer.append(frame)
        self.frame_count += 1

        # Keep buffer at clip_length size
        if len(self.buffer) > self.clip_length:
            self.buffer.pop(0)

        # Return clip every `stride` frames when buffer is full
        if len(self.buffer) == self.clip_length and self.frame_count % self.stride == 0:
            return np.stack(self.buffer)

        return None

    def reset(self) -> None:
        """Clear the buffer."""
        self.buffer.clear()
        self.frame_count = 0
