"""
ActionSense — PyTorch Dataset Classes.

Efficient video datasets for UCF-101 and HMDB-51 with multi-strategy
frame sampling, caching, and augmentation support.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from actionsense.data.transforms import VideoTransform
from actionsense.utils.video import extract_frames
from config.constants import (
    DEFAULT_CLIP_LENGTH,
    DEFAULT_RESOLUTION,
    HMDB51_CLASSES,
    UCF101_CLASSES,
)

logger = logging.getLogger(__name__)


class VideoDataset(Dataset):
    """
    Base video dataset with multi-strategy frame sampling.

    Supports uniform, random, and sequential sampling strategies.
    Returns tensors of shape (T, C, H, W) in [0, 1] range.
    """

    def __init__(
        self,
        video_paths: List[str],
        labels: List[int],
        class_names: List[str],
        clip_length: int = DEFAULT_CLIP_LENGTH,
        resolution: int = DEFAULT_RESOLUTION,
        sampling_strategy: str = "uniform",
        transform: Optional[Callable] = None,
    ):
        assert len(video_paths) == len(labels), "Paths and labels must match"

        self.video_paths = video_paths
        self.labels = labels
        self.class_names = class_names
        self.clip_length = clip_length
        self.resolution = resolution
        self.sampling_strategy = sampling_strategy
        self.transform = transform

    def __len__(self) -> int:
        return len(self.video_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        video_path = self.video_paths[idx]
        label = self.labels[idx]

        try:
            # Extract frames: (T, H, W, C) uint8
            frames = extract_frames(
                video_path,
                num_frames=self.clip_length,
                strategy=self.sampling_strategy,
                resize=(self.resolution, self.resolution),
            )

            # Convert to tensor: (T, C, H, W) float32 [0, 1]
            video = torch.from_numpy(frames).float().permute(0, 3, 1, 2) / 255.0

            # Apply transforms
            if self.transform:
                video = self.transform(video)

            return video, label

        except Exception as e:
            logger.warning(f"Error loading {video_path}: {e}, returning zeros")
            video = torch.zeros(self.clip_length, 3, self.resolution, self.resolution)
            return video, label

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


class UCF101Dataset(VideoDataset):
    """
    UCF-101 Action Recognition Dataset.

    Automatically discovers video files from directory structure:
    root/
      ApplyEyeMakeup/
        v_ApplyEyeMakeup_g01_c01.avi
        ...
      Archery/
        ...
    """

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        split_id: int = 1,
        clip_length: int = DEFAULT_CLIP_LENGTH,
        resolution: int = DEFAULT_RESOLUTION,
        sampling_strategy: str = "uniform",
        transform: Optional[Callable] = None,
        splits_dir: Optional[str | Path] = None,
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.split_id = split_id

        # Discover videos and labels
        video_paths, labels = self._load_split(splits_dir)

        if not transform:
            transform = (
                VideoTransform.train_transform(resolution)
                if split == "train"
                else VideoTransform.val_transform(resolution)
            )

        super().__init__(
            video_paths=video_paths,
            labels=labels,
            class_names=UCF101_CLASSES,
            clip_length=clip_length,
            resolution=resolution,
            sampling_strategy=sampling_strategy,
            transform=transform,
        )

        logger.info(
            f"UCF-101 {split} split {split_id}: "
            f"{len(self.video_paths)} videos, {self.num_classes} classes"
        )

    def _load_split(self, splits_dir: Optional[str | Path] = None) -> Tuple[List[str], List[int]]:
        """Load train/test split from annotation files or discover from directory."""
        video_paths = []
        labels = []

        # Build class to index mapping
        class_to_idx = {cls: idx for idx, cls in enumerate(UCF101_CLASSES)}

        # Try loading from split files first
        if splits_dir:
            split_file = Path(splits_dir) / f"{'trainlist' if self.split == 'train' else 'testlist'}0{self.split_id}.txt"
            if split_file.exists():
                with open(split_file, "r") as f:
                    for line in f:
                        parts = line.strip().split()
                        rel_path = parts[0]
                        class_name = rel_path.split("/")[0]
                        video_path = self.root_dir / rel_path

                        if video_path.exists() and class_name in class_to_idx:
                            video_paths.append(str(video_path))
                            labels.append(class_to_idx[class_name])

                return video_paths, labels

        # Fallback: discover from directory structure
        for class_name in sorted(os.listdir(self.root_dir)):
            class_dir = self.root_dir / class_name
            if not class_dir.is_dir() or class_name not in class_to_idx:
                continue

            class_idx = class_to_idx[class_name]
            for video_file in sorted(class_dir.iterdir()):
                if video_file.suffix.lower() in {".avi", ".mp4", ".mov"}:
                    video_paths.append(str(video_file))
                    labels.append(class_idx)

        return video_paths, labels


class HMDB51Dataset(VideoDataset):
    """
    HMDB-51 Action Recognition Dataset.

    Similar structure to UCF-101 with 51 action classes.
    """

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        split_id: int = 1,
        clip_length: int = DEFAULT_CLIP_LENGTH,
        resolution: int = DEFAULT_RESOLUTION,
        sampling_strategy: str = "uniform",
        transform: Optional[Callable] = None,
        splits_dir: Optional[str | Path] = None,
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.split_id = split_id

        video_paths, labels = self._load_split(splits_dir)

        if not transform:
            transform = (
                VideoTransform.train_transform(resolution)
                if split == "train"
                else VideoTransform.val_transform(resolution)
            )

        super().__init__(
            video_paths=video_paths,
            labels=labels,
            class_names=HMDB51_CLASSES,
            clip_length=clip_length,
            resolution=resolution,
            sampling_strategy=sampling_strategy,
            transform=transform,
        )

        logger.info(
            f"HMDB-51 {split} split {split_id}: "
            f"{len(self.video_paths)} videos, {self.num_classes} classes"
        )

    def _load_split(self, splits_dir: Optional[str | Path] = None) -> Tuple[List[str], List[int]]:
        """Load videos from directory structure."""
        video_paths = []
        labels = []
        class_to_idx = {cls: idx for idx, cls in enumerate(HMDB51_CLASSES)}

        for class_name in sorted(os.listdir(self.root_dir)):
            class_dir = self.root_dir / class_name
            if not class_dir.is_dir() or class_name not in class_to_idx:
                continue

            class_idx = class_to_idx[class_name]
            for video_file in sorted(class_dir.iterdir()):
                if video_file.suffix.lower() in {".avi", ".mp4", ".mov"}:
                    video_paths.append(str(video_file))
                    labels.append(class_idx)

        return video_paths, labels


def create_data_loaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    batch_size: int = 16,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders with optimal settings.

    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        batch_size: Batch size
        num_workers: Number of data loading workers
        pin_memory: Pin memory for GPU transfer

    Returns:
        (train_loader, val_loader) tuple
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    return train_loader, val_loader
