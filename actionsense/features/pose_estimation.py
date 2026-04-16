"""
ActionSense — Human Pose Estimation.

MediaPipe-based pose keypoint extraction for skeleton features.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)

# Lazy import to avoid startup cost
_mp = None
_mp_pose = None


def _init_mediapipe():
    """Lazy-load MediaPipe."""
    global _mp, _mp_pose
    if _mp is None:
        import mediapipe as mp
        _mp = mp
        _mp_pose = mp.solutions.pose
    return _mp, _mp_pose


@dataclass
class PoseResult:
    """Single frame pose estimation result."""
    keypoints: np.ndarray       # (33, 3) x, y, visibility
    landmarks_3d: Optional[np.ndarray] = None  # (33, 4) x, y, z, visibility
    detected: bool = True


class PoseEstimator:
    """
    Human pose estimation using MediaPipe Pose.

    Extracts 33 body keypoints per frame with confidence scores.
    """

    # MediaPipe Pose landmark indices
    LANDMARK_NAMES = [
        "nose", "left_eye_inner", "left_eye", "left_eye_outer",
        "right_eye_inner", "right_eye", "right_eye_outer",
        "left_ear", "right_ear", "mouth_left", "mouth_right",
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_pinky", "right_pinky",
        "left_index", "right_index", "left_thumb", "right_thumb",
        "left_hip", "right_hip", "left_knee", "right_knee",
        "left_ankle", "right_ankle", "left_heel", "right_heel",
        "left_foot_index", "right_foot_index",
    ]

    # Key body part connections for visualization
    CONNECTIONS = [
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  # Arms
        (11, 23), (12, 24), (23, 24),                        # Torso
        (23, 25), (25, 27), (24, 26), (26, 28),              # Legs
        (27, 29), (28, 30), (29, 31), (30, 32),              # Feet
    ]

    def __init__(
        self,
        static_image_mode: bool = False,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 1,
    ):
        mp, mp_pose = _init_mediapipe()
        self.pose = mp_pose.Pose(
            static_image_mode=static_image_mode,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            model_complexity=model_complexity,
        )

    def estimate(self, frame: np.ndarray) -> PoseResult:
        """
        Estimate pose from a single RGB frame.

        Args:
            frame: RGB image (H, W, 3) uint8

        Returns:
            PoseResult with keypoint coordinates
        """
        results = self.pose.process(frame)

        if not results.pose_landmarks:
            return PoseResult(
                keypoints=np.zeros((33, 3), dtype=np.float32),
                detected=False,
            )

        # Extract 2D keypoints (normalized 0-1)
        keypoints = np.array([
            [lm.x, lm.y, lm.visibility]
            for lm in results.pose_landmarks.landmark
        ], dtype=np.float32)

        # Extract 3D landmarks if available
        landmarks_3d = None
        if results.pose_world_landmarks:
            landmarks_3d = np.array([
                [lm.x, lm.y, lm.z, lm.visibility]
                for lm in results.pose_world_landmarks.landmark
            ], dtype=np.float32)

        return PoseResult(
            keypoints=keypoints,
            landmarks_3d=landmarks_3d,
            detected=True,
        )

    def estimate_sequence(self, frames: np.ndarray) -> List[PoseResult]:
        """
        Estimate pose for a sequence of frames.

        Args:
            frames: Video frames (T, H, W, C) RGB uint8

        Returns:
            List of PoseResult for each frame
        """
        return [self.estimate(frame) for frame in frames]

    def extract_keypoint_tensor(self, frames: np.ndarray) -> torch.Tensor:
        """
        Extract pose keypoints as a PyTorch tensor.

        Args:
            frames: Video frames (T, H, W, C) RGB uint8

        Returns:
            Tensor of shape (T, 33, 3) with (x, y, confidence) per keypoint
        """
        results = self.estimate_sequence(frames)
        keypoints = np.stack([r.keypoints for r in results])
        return torch.from_numpy(keypoints).float()

    def close(self):
        """Release MediaPipe resources."""
        if hasattr(self, 'pose'):
            self.pose.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def draw_pose(
    frame: np.ndarray,
    pose_result: PoseResult,
    draw_connections: bool = True,
    keypoint_color: Tuple[int, int, int] = (0, 255, 128),
    connection_color: Tuple[int, int, int] = (255, 255, 255),
    keypoint_radius: int = 4,
    connection_thickness: int = 2,
) -> np.ndarray:
    """
    Draw pose skeleton on a frame.

    Args:
        frame: RGB image (H, W, 3)
        pose_result: PoseResult from estimator
        draw_connections: Draw lines between connected keypoints

    Returns:
        Frame with pose overlay
    """
    if not pose_result.detected:
        return frame

    frame = frame.copy()
    h, w = frame.shape[:2]
    kps = pose_result.keypoints

    # Draw connections
    if draw_connections:
        for i, j in PoseEstimator.CONNECTIONS:
            if kps[i][2] > 0.5 and kps[j][2] > 0.5:
                pt1 = (int(kps[i][0] * w), int(kps[i][1] * h))
                pt2 = (int(kps[j][0] * w), int(kps[j][1] * h))
                cv2.line(frame, pt1, pt2, connection_color, connection_thickness)

    # Draw keypoints
    for i, (x, y, conf) in enumerate(kps):
        if conf > 0.5:
            center = (int(x * w), int(y * h))
            cv2.circle(frame, center, keypoint_radius, keypoint_color, -1)

    return frame
