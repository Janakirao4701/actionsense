"""
ActionSense — Device Management Utilities.

Handles GPU/CPU device selection, memory monitoring, and CUDA configuration.
"""

from __future__ import annotations

import os
import logging
from dataclasses import dataclass
from typing import Optional

import torch

logger = logging.getLogger(__name__)


@dataclass
class DeviceInfo:
    """Information about the compute device."""
    device: torch.device
    name: str
    type: str
    cuda_available: bool
    gpu_name: Optional[str] = None
    gpu_memory_total_gb: Optional[float] = None
    gpu_memory_free_gb: Optional[float] = None
    cuda_version: Optional[str] = None
    cudnn_version: Optional[str] = None
    num_gpus: int = 0


def get_optimal_device(preferred: str = "auto") -> torch.device:
    """
    Get the optimal compute device.

    Args:
        preferred: Device preference - 'auto', 'cuda', 'cpu', 'mps'

    Returns:
        torch.device configured for optimal performance
    """
    if preferred == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"🚀 Using CUDA device: {gpu_name}")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
            logger.info("🍎 Using Apple MPS device")
        else:
            device = torch.device("cpu")
            logger.info("💻 Using CPU device")
    elif preferred == "cuda":
        if not torch.cuda.is_available():
            logger.warning("⚠️ CUDA requested but not available, falling back to CPU")
            device = torch.device("cpu")
        else:
            device = torch.device("cuda")
    elif preferred == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            logger.warning("⚠️ MPS requested but not available, falling back to CPU")
            device = torch.device("cpu")
        else:
            device = torch.device("mps")
    else:
        device = torch.device("cpu")

    return device


def get_device_info(device: Optional[torch.device] = None) -> DeviceInfo:
    """Get comprehensive device information."""
    if device is None:
        device = get_optimal_device()

    info = DeviceInfo(
        device=device,
        name=str(device),
        type=device.type,
        cuda_available=torch.cuda.is_available(),
        num_gpus=torch.cuda.device_count() if torch.cuda.is_available() else 0,
    )

    if torch.cuda.is_available() and device.type == "cuda":
        info.gpu_name = torch.cuda.get_device_name(0)
        total_mem = torch.cuda.get_device_properties(0).total_mem
        info.gpu_memory_total_gb = round(total_mem / (1024**3), 2)

        free_mem = total_mem - torch.cuda.memory_allocated(0)
        info.gpu_memory_free_gb = round(free_mem / (1024**3), 2)

        info.cuda_version = torch.version.cuda
        info.cudnn_version = str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None

    return info


def configure_cuda_optimizations() -> None:
    """Apply CUDA performance optimizations."""
    if not torch.cuda.is_available():
        return

    # Enable cuDNN benchmark mode for consistent input sizes
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    # Enable TF32 for Ampere+ GPUs (significant speedup with negligible accuracy loss)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Set memory allocation strategy
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    logger.info("⚡ CUDA optimizations enabled (cuDNN benchmark, TF32, expandable segments)")


def get_gpu_memory_usage() -> dict:
    """Get current GPU memory usage statistics."""
    if not torch.cuda.is_available():
        return {"available": False}

    return {
        "available": True,
        "device_name": torch.cuda.get_device_name(0),
        "allocated_gb": round(torch.cuda.memory_allocated(0) / (1024**3), 3),
        "reserved_gb": round(torch.cuda.memory_reserved(0) / (1024**3), 3),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 3),
        "total_gb": round(torch.cuda.get_device_properties(0).total_mem / (1024**3), 2),
    }


def empty_cache() -> None:
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        logger.debug("GPU cache cleared")
