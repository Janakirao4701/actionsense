"""
ActionSense — Data Ingestion Service.

Handles video upload validation, RTSP stream connection, and batch dataset import.
"""

from __future__ import annotations

import json
import logging
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

from actionsense.utils.video import VideoMetadata, get_video_metadata
from config.constants import MAX_UPLOAD_SIZE_BYTES, SUPPORTED_VIDEO_EXTENSIONS

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    """Result of a video ingestion operation."""
    success: bool
    path: Optional[str] = None
    metadata: Optional[VideoMetadata] = None
    error: Optional[str] = None
    checksum: Optional[str] = None


def ingest_video(video_path: str | Path) -> IngestionResult:
    """
    Validate and ingest a single video file.

    Performs format validation, size checks, and metadata extraction.

    Args:
        video_path: Path to video file

    Returns:
        IngestionResult with validation status and metadata
    """
    path = Path(video_path)

    # Validate existence
    if not path.exists():
        return IngestionResult(success=False, error=f"File not found: {path}")

    # Validate extension
    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        return IngestionResult(
            success=False,
            error=f"Unsupported format: {path.suffix}. Supported: {SUPPORTED_VIDEO_EXTENSIONS}"
        )

    # Validate size
    file_size = path.stat().st_size
    if file_size > MAX_UPLOAD_SIZE_BYTES:
        return IngestionResult(
            success=False,
            error=f"File too large: {file_size / 1024**2:.1f}MB (max: {MAX_UPLOAD_SIZE_BYTES / 1024**2:.0f}MB)"
        )

    # Extract metadata
    try:
        metadata = get_video_metadata(path)
    except Exception as e:
        return IngestionResult(success=False, error=f"Cannot read video: {e}")

    # Validate content
    if metadata.total_frames < 8:
        return IngestionResult(success=False, error=f"Video too short: {metadata.total_frames} frames (min: 8)")

    # Compute checksum
    checksum = _compute_file_checksum(path)

    logger.info(
        f"✅ Ingested: {path.name} | "
        f"{metadata.width}x{metadata.height} @ {metadata.fps:.1f}fps | "
        f"{metadata.duration_seconds:.1f}s | {metadata.file_size_mb:.1f}MB"
    )

    return IngestionResult(
        success=True,
        path=str(path),
        metadata=metadata,
        checksum=checksum,
    )


def ingest_rtsp_stream(
    url: str,
    timeout_seconds: int = 10,
) -> Generator[Tuple[int, np.ndarray], None, None]:
    """
    Connect to an RTSP stream and yield frames.

    Args:
        url: RTSP stream URL
        timeout_seconds: Connection timeout

    Yields:
        (frame_index, rgb_frame) tuples
    """
    logger.info(f"🎥 Connecting to RTSP stream: {url}")

    cap = cv2.VideoCapture(url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)

    if not cap.isOpened():
        raise ConnectionError(f"Cannot connect to RTSP stream: {url}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    logger.info(f"📡 Stream connected: {width}x{height} @ {fps:.1f}fps")

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Stream ended or connection lost")
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            yield frame_idx, rgb_frame
            frame_idx += 1
    finally:
        cap.release()
        logger.info(f"Stream closed after {frame_idx} frames")


def ingest_batch(
    directory: str | Path,
    metadata_file: Optional[str] = None,
    recursive: bool = True,
) -> List[IngestionResult]:
    """
    Batch import videos from a directory.

    Args:
        directory: Directory containing video files
        metadata_file: Optional JSON metadata file with annotations
        recursive: Search subdirectories

    Returns:
        List of IngestionResult for each video
    """
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    # Find all video files
    pattern = "**/*" if recursive else "*"
    video_files = [
        f for f in directory.glob(pattern)
        if f.is_file() and f.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    ]

    logger.info(f"📂 Found {len(video_files)} videos in {directory}")

    # Load metadata if provided
    annotations: Dict = {}
    if metadata_file:
        meta_path = Path(metadata_file)
        if meta_path.exists():
            with open(meta_path, "r") as f:
                annotations = json.load(f)

    # Ingest each video
    results = []
    for video_file in sorted(video_files):
        result = ingest_video(video_file)
        results.append(result)

    successful = sum(1 for r in results if r.success)
    logger.info(f"✅ Batch ingestion complete: {successful}/{len(results)} successful")

    return results


def _compute_file_checksum(path: Path, algorithm: str = "md5") -> str:
    """Compute file checksum for integrity verification."""
    hasher = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()
