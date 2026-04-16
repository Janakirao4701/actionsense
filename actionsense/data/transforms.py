"""
ActionSense — Video Augmentation Transforms.

Video-specific augmentation pipeline compatible with (T, C, H, W) tensor format.
Includes MixUp, CutMix, and temporal augmentations for state-of-the-art training.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from config.constants import IMAGENET_MEAN, IMAGENET_STD, KINETICS_MEAN, KINETICS_STD


class VideoTransform:
    """Composable video transform pipeline."""

    def __init__(self, transforms: List):
        self.transforms = transforms

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            video = t(video)
        return video

    @classmethod
    def train_transform(
        cls,
        resolution: int = 224,
        mean: List[float] = IMAGENET_MEAN,
        std: List[float] = IMAGENET_STD,
    ) -> "VideoTransform":
        """Create training augmentation pipeline."""
        return cls([
            RandomResizedCrop(resolution, scale=(0.5, 1.0)),
            RandomHorizontalFlip(p=0.5),
            ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            TemporalJitter(max_shift=2),
            Normalize(mean, std),
            RandomErasing(p=0.25),
        ])

    @classmethod
    def val_transform(
        cls,
        resolution: int = 224,
        mean: List[float] = IMAGENET_MEAN,
        std: List[float] = IMAGENET_STD,
    ) -> "VideoTransform":
        """Create validation/test transform pipeline."""
        return cls([
            Resize(int(resolution * 1.14)),  # Resize to 256 for 224 crop
            CenterCrop(resolution),
            Normalize(mean, std),
        ])


class Resize:
    """Resize video frames to target short-side size."""

    def __init__(self, size: int):
        self.size = size

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        # video: (T, C, H, W)
        return F.interpolate(
            video, size=(self.size, self.size),
            mode="bilinear", align_corners=False,
        )


class CenterCrop:
    """Center crop video frames."""

    def __init__(self, size: int):
        self.size = size

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        _, _, h, w = video.shape
        y = (h - self.size) // 2
        x = (w - self.size) // 2
        return video[:, :, y:y + self.size, x:x + self.size]


class RandomResizedCrop:
    """Random resized crop for video frames (all frames get same crop)."""

    def __init__(self, size: int, scale: Tuple[float, float] = (0.5, 1.0)):
        self.size = size
        self.scale = scale

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        _, _, h, w = video.shape
        area = h * w
        target_area = random.uniform(self.scale[0], self.scale[1]) * area
        aspect_ratio = random.uniform(3.0 / 4.0, 4.0 / 3.0)

        new_w = int(round((target_area * aspect_ratio) ** 0.5))
        new_h = int(round((target_area / aspect_ratio) ** 0.5))

        new_w = min(new_w, w)
        new_h = min(new_h, h)

        y = random.randint(0, h - new_h)
        x = random.randint(0, w - new_w)

        video = video[:, :, y:y + new_h, x:x + new_w]

        return F.interpolate(
            video, size=(self.size, self.size),
            mode="bilinear", align_corners=False,
        )


class RandomHorizontalFlip:
    """Random horizontal flip (same for all frames)."""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        if random.random() < self.p:
            return video.flip(-1)  # Flip width dimension
        return video


class ColorJitter:
    """Random color jitter for video frames."""

    def __init__(
        self,
        brightness: float = 0.3,
        contrast: float = 0.3,
        saturation: float = 0.3,
        hue: float = 0.1,
    ):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        # Apply same jitter to all frames
        if self.brightness > 0:
            factor = 1.0 + random.uniform(-self.brightness, self.brightness)
            video = video * factor

        if self.contrast > 0:
            factor = 1.0 + random.uniform(-self.contrast, self.contrast)
            mean = video.mean(dim=(-2, -1), keepdim=True)
            video = (video - mean) * factor + mean

        if self.saturation > 0:
            factor = 1.0 + random.uniform(-self.saturation, self.saturation)
            gray = video.mean(dim=1, keepdim=True)
            video = video * factor + gray * (1 - factor)

        return video.clamp(0.0, 1.0)


class TemporalJitter:
    """Random temporal shift of frames."""

    def __init__(self, max_shift: int = 2):
        self.max_shift = max_shift

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        shift = random.randint(-self.max_shift, self.max_shift)
        if shift == 0:
            return video
        return torch.roll(video, shifts=shift, dims=0)


class Normalize:
    """Normalize video frames with mean and std."""

    def __init__(self, mean: List[float], std: List[float]):
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(video.device)
        std = self.std.to(video.device)
        return (video - mean) / std


class RandomErasing:
    """Random erasing augmentation (CutOut variant)."""

    def __init__(self, p: float = 0.25, scale: Tuple[float, float] = (0.02, 0.33)):
        self.p = p
        self.scale = scale

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return video

        _, _, h, w = video.shape
        area = h * w
        erase_area = random.uniform(self.scale[0], self.scale[1]) * area

        eh = int((erase_area) ** 0.5)
        ew = int((erase_area) ** 0.5)
        eh = min(eh, h - 1)
        ew = min(ew, w - 1)

        y = random.randint(0, h - eh)
        x = random.randint(0, w - ew)

        video[:, :, y:y + eh, x:x + ew] = 0.0
        return video


# ─── Advanced Augmentations (MixUp / CutMix) ──────────────

def mixup_data(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Apply MixUp augmentation.

    Args:
        x: Input batch (B, T, C, H, W) or (B, C, H, W)
        y: Labels (B,)
        alpha: Beta distribution parameter

    Returns:
        mixed_x, y_a, y_b, lam
    """
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]

    return mixed_x, y_a, y_b, lam


def cutmix_data(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Apply CutMix augmentation.

    Args:
        x: Input batch (B, C, H, W) or (B, T, C, H, W)
        y: Labels (B,)
        alpha: Beta distribution parameter

    Returns:
        mixed_x, y_a, y_b, lam
    """
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    # Get spatial dimensions
    if x.dim() == 5:  # (B, T, C, H, W)
        _, _, _, h, w = x.shape
    else:  # (B, C, H, W)
        _, _, h, w = x.shape

    # Compute cut region
    cut_ratio = (1.0 - lam) ** 0.5
    cut_h = int(h * cut_ratio)
    cut_w = int(w * cut_ratio)

    cy = random.randint(0, h)
    cx = random.randint(0, w)

    y1 = max(0, cy - cut_h // 2)
    y2 = min(h, cy + cut_h // 2)
    x1 = max(0, cx - cut_w // 2)
    x2 = min(w, cx + cut_w // 2)

    mixed_x = x.clone()
    if x.dim() == 5:
        mixed_x[:, :, :, y1:y2, x1:x2] = x[index, :, :, y1:y2, x1:x2]
    else:
        mixed_x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]

    # Adjust lambda based on actual cut area
    lam = 1 - (y2 - y1) * (x2 - x1) / (h * w)
    y_a, y_b = y, y[index]

    return mixed_x, y_a, y_b, lam
