"""
ActionSense — Video I/O Utilities.

Handles video reading, writing, frame extraction, and metadata with OpenCV.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, List, Optional, Tuple

import cv2
import numpy as np

from config.constants import SUPPORTED_VIDEO_EXTENSIONS

logger = logging.getLogger(__name__)


@dataclass
class VideoMetadata:
    """Video file metadata."""
    path: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float
    codec: str
    file_size_mb: float

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "total_frames": self.total_frames,
            "duration_seconds": round(self.duration_seconds, 2),
            "codec": self.codec,
            "file_size_mb": round(self.file_size_mb, 2),
        }


def get_video_metadata(video_path: str | Path) -> VideoMetadata:
    """
    Extract metadata from a video file.

    Args:
        video_path: Path to video file

    Returns:
        VideoMetadata with file properties

    Raises:
        FileNotFoundError: If video file doesn't exist
        ValueError: If video cannot be opened
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported format: {path.suffix}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
        file_size_mb = path.stat().st_size / (1024 * 1024)

        return VideoMetadata(
            path=str(path),
            width=width,
            height=height,
            fps=fps if fps > 0 else 30.0,
            total_frames=total_frames,
            duration_seconds=total_frames / fps if fps > 0 else 0.0,
            codec=codec,
            file_size_mb=file_size_mb,
        )
    finally:
        cap.release()


def extract_frames(
    video_path: str | Path,
    num_frames: int = 16,
    strategy: str = "uniform",
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    resize: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Extract frames from a video file.

    Args:
        video_path: Path to video file
        num_frames: Number of frames to extract
        strategy: Sampling strategy - 'uniform', 'random', 'sequential'
        start_frame: First frame index
        end_frame: Last frame index (None = end of video)
        resize: Optional (width, height) to resize frames

    Returns:
        np.ndarray of shape (T, H, W, C) in RGB format
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if end_frame is None:
            end_frame = total_frames - 1
        end_frame = min(end_frame, total_frames - 1)
        available_frames = end_frame - start_frame + 1

        # Compute frame indices based on strategy
        if strategy == "uniform":
            if available_frames >= num_frames:
                indices = np.linspace(start_frame, end_frame, num_frames, dtype=int)
            else:
                # Repeat last frame if video is too short
                indices = np.arange(start_frame, end_frame + 1)
                pad = np.full(num_frames - len(indices), end_frame, dtype=int)
                indices = np.concatenate([indices, pad])

        elif strategy == "random":
            if available_frames >= num_frames:
                indices = sorted(np.random.choice(
                    range(start_frame, end_frame + 1), size=num_frames, replace=False
                ))
            else:
                indices = sorted(np.random.choice(
                    range(start_frame, end_frame + 1), size=num_frames, replace=True
                ))

        elif strategy == "sequential":
            indices = np.arange(start_frame, min(start_frame + num_frames, end_frame + 1))
            if len(indices) < num_frames:
                pad = np.full(num_frames - len(indices), indices[-1], dtype=int)
                indices = np.concatenate([indices, pad])
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Extract frames
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret:
                # Use last valid frame or black frame
                if frames:
                    frame = frames[-1].copy()
                else:
                    h = resize[1] if resize else 224
                    w = resize[0] if resize else 224
                    frame = np.zeros((h, w, 3), dtype=np.uint8)

            # BGR → RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if resize:
                frame = cv2.resize(frame, resize, interpolation=cv2.INTER_LINEAR)

            frames.append(frame)

        return np.stack(frames, axis=0)  # (T, H, W, C)
    finally:
        cap.release()


def stream_frames(
    source: str | int,
    resize: Optional[Tuple[int, int]] = None,
    max_frames: Optional[int] = None,
) -> Generator[Tuple[int, np.ndarray], None, None]:
    """
    Stream frames from a video file or RTSP source.

    Args:
        source: Video path, RTSP URL, or camera index
        resize: Optional resize dimensions
        max_frames: Maximum frames to yield

    Yields:
        (frame_index, frame_rgb) tuples
    """
    cap = cv2.VideoCapture(source if isinstance(source, str) else int(source))
    if not cap.isOpened():
        raise ValueError(f"Cannot open source: {source}")

    try:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if resize:
                frame = cv2.resize(frame, resize, interpolation=cv2.INTER_LINEAR)

            yield frame_idx, frame
            frame_idx += 1

            if max_frames and frame_idx >= max_frames:
                break
    finally:
        cap.release()


def save_video(
    frames: np.ndarray,
    output_path: str | Path,
    fps: float = 30.0,
    codec: str = "mp4v",
) -> None:
    """
    Save frames as a video file.

    Args:
        frames: Array of shape (T, H, W, C) in RGB
        output_path: Output file path
        fps: Frames per second
        codec: Video codec
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    h, w = frames.shape[1], frames.shape[2]
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))

    try:
        for frame in frames:
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            writer.write(bgr)
    finally:
        writer.release()

    logger.info(f"Saved video: {path} ({len(frames)} frames, {fps} fps)")
