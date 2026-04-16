"""
ActionSense — Benchmark Dataset Download Scripts.

Automated download, extraction, and integrity verification for
UCF-101, HMDB-51, and Kinetics-400 datasets.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Optional

import ssl
import urllib3

import requests
from tqdm import tqdm

from config.constants import DATASET_REGISTRY

logger = logging.getLogger(__name__)

# Suppress only the InsecureRequestWarning when SSL fallback is used
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def download_file(
    url: str,
    dest_path: Path,
    chunk_size: int = 8192,
    desc: Optional[str] = None,
) -> Path:
    """
    Download a file with progress bar.

    Handles SSL certificate verification errors (common on Windows Store Python)
    by falling back to unverified HTTPS with a warning.

    Args:
        url: Download URL
        dest_path: Destination file path
        chunk_size: Download chunk size
        desc: Progress bar description

    Returns:
        Path to downloaded file
    """
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists():
        logger.info(f"✅ File already exists: {dest_path.name}")
        return dest_path

    logger.info(f"⬇️  Downloading: {desc or url}")

    # Try with SSL verification first, fallback to unverified
    verify_ssl = True
    try:
        response = requests.get(url, stream=True, timeout=30, verify=True)
        response.raise_for_status()
    except requests.exceptions.SSLError:
        logger.warning(
            "⚠️  SSL certificate verification failed. "
            "Retrying without verification (common on Windows Store Python). "
            "To fix permanently: pip install --upgrade certifi"
        )
        verify_ssl = False
        response = requests.get(url, stream=True, timeout=60, verify=False)
        response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))

    with (
        open(dest_path, "wb") as f,
        tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            desc=desc or dest_path.name,
            ncols=80,
        ) as pbar,
    ):
        for chunk in response.iter_content(chunk_size=chunk_size):
            f.write(chunk)
            pbar.update(len(chunk))

    logger.info(f"✅ Downloaded: {dest_path.name} ({dest_path.stat().st_size / 1024**2:.1f}MB)")
    return dest_path


def extract_archive(
    archive_path: Path,
    extract_dir: Path,
    archive_type: Optional[str] = None,
) -> Path:
    """
    Extract archive (zip, rar, tar.gz).

    Args:
        archive_path: Path to archive file
        extract_dir: Extraction directory
        archive_type: Force archive type ('zip', 'rar', 'tar.gz')

    Returns:
        Path to extraction directory
    """
    extract_dir.mkdir(parents=True, exist_ok=True)
    suffix = archive_type or archive_path.suffix.lower()

    logger.info(f"📦 Extracting: {archive_path.name} → {extract_dir}")

    if suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_dir)

    elif suffix == ".rar":
        # Requires 'unrar' to be installed
        try:
            subprocess.run(
                ["unrar", "x", "-o+", str(archive_path), str(extract_dir)],
                check=True,
                capture_output=True,
            )
        except FileNotFoundError:
            logger.error("❌ 'unrar' not found. Install it: pip install unrar")
            raise

    elif suffix in (".gz", ".tgz") or str(archive_path).endswith(".tar.gz"):
        import tarfile
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(extract_dir)

    else:
        raise ValueError(f"Unsupported archive format: {suffix}")

    logger.info(f"✅ Extracted: {archive_path.name}")
    return extract_dir


def download_ucf101(
    data_dir: str | Path,
    download_splits: bool = True,
) -> Path:
    """
    Download and extract UCF-101 dataset.

    Args:
        data_dir: Base data directory
        download_splits: Also download train/test split files

    Returns:
        Path to UCF-101 video directory
    """
    data_dir = Path(data_dir)
    dataset_dir = data_dir / "datasets" / "ucf101"
    video_dir = dataset_dir / "videos"
    splits_dir = dataset_dir / "splits"

    dataset_info = DATASET_REGISTRY["ucf101"]

    logger.info("=" * 60)
    logger.info(f"📥 Downloading UCF-101 Dataset (~{dataset_info['size_gb']}GB)")
    logger.info(f"   {dataset_info['total_clips']} clips, {dataset_info['num_classes']} classes")
    logger.info("=" * 60)

    # Download main dataset
    archive_path = dataset_dir / "UCF101.rar"
    if not video_dir.exists() or not any(video_dir.iterdir()):
        download_file(dataset_info["url"], archive_path, desc="UCF-101 Videos")
        extract_archive(archive_path, dataset_dir, archive_type=".rar")

        # Move extracted UCF-101 folder contents to videos dir
        extracted = dataset_dir / "UCF-101"
        if extracted.exists():
            if video_dir.exists():
                shutil.rmtree(video_dir)
            extracted.rename(video_dir)
    else:
        logger.info(f"✅ UCF-101 videos already present: {video_dir}")

    # Download train/test splits
    if download_splits:
        splits_archive = dataset_dir / "UCF101TrainTestSplits.zip"
        if not splits_dir.exists() or not any(splits_dir.iterdir()):
            download_file(
                dataset_info["splits_url"],
                splits_archive,
                desc="UCF-101 Splits",
            )
            extract_archive(splits_archive, splits_dir)
        else:
            logger.info(f"✅ UCF-101 splits already present: {splits_dir}")

    # Summary
    if video_dir.exists():
        num_classes = sum(1 for d in video_dir.iterdir() if d.is_dir())
        num_videos = sum(1 for d in video_dir.rglob("*") if d.is_file())
        logger.info(f"📊 UCF-101 Ready: {num_classes} classes, {num_videos} videos")

    return video_dir


def download_hmdb51(
    data_dir: str | Path,
    download_splits: bool = True,
) -> Path:
    """
    Download and extract HMDB-51 dataset.

    Args:
        data_dir: Base data directory
        download_splits: Also download split files

    Returns:
        Path to HMDB-51 video directory
    """
    data_dir = Path(data_dir)
    dataset_dir = data_dir / "datasets" / "hmdb51"
    video_dir = dataset_dir / "videos"
    splits_dir = dataset_dir / "splits"

    dataset_info = DATASET_REGISTRY["hmdb51"]

    logger.info("=" * 60)
    logger.info(f"📥 Downloading HMDB-51 Dataset (~{dataset_info['size_gb']}GB)")
    logger.info(f"   {dataset_info['total_clips']} clips, {dataset_info['num_classes']} classes")
    logger.info("=" * 60)

    # Download main dataset
    archive_path = dataset_dir / "hmdb51_org.rar"
    if not video_dir.exists() or not any(video_dir.iterdir()):
        download_file(dataset_info["url"], archive_path, desc="HMDB-51 Videos")
        extract_archive(archive_path, dataset_dir, archive_type=".rar")

        # Organize into class folders
        extracted = dataset_dir / "hmdb51_org"
        if extracted.exists():
            if video_dir.exists():
                shutil.rmtree(video_dir)
            extracted.rename(video_dir)
    else:
        logger.info(f"✅ HMDB-51 videos already present: {video_dir}")

    # Download splits
    if download_splits:
        splits_archive = dataset_dir / "test_train_splits.rar"
        if not splits_dir.exists():
            download_file(
                dataset_info["splits_url"],
                splits_archive,
                desc="HMDB-51 Splits",
            )
            extract_archive(splits_archive, splits_dir, archive_type=".rar")

    # Summary
    if video_dir.exists():
        num_classes = sum(1 for d in video_dir.iterdir() if d.is_dir())
        logger.info(f"📊 HMDB-51 Ready: {num_classes} classes")

    return video_dir


def verify_dataset_integrity(
    dataset_dir: Path,
    expected_classes: int,
    min_videos_per_class: int = 10,
) -> dict:
    """
    Verify dataset integrity and report statistics.

    Args:
        dataset_dir: Path to dataset video directory
        expected_classes: Expected number of classes
        min_videos_per_class: Minimum videos required per class

    Returns:
        Dictionary with verification results
    """
    if not dataset_dir.exists():
        return {"valid": False, "error": "Directory not found"}

    classes = sorted([d.name for d in dataset_dir.iterdir() if d.is_dir()])
    num_classes = len(classes)

    class_stats = {}
    issues = []

    for class_name in classes:
        class_dir = dataset_dir / class_name
        videos = [f for f in class_dir.iterdir() if f.suffix.lower() in {".avi", ".mp4", ".mov"}]
        class_stats[class_name] = len(videos)

        if len(videos) < min_videos_per_class:
            issues.append(f"{class_name}: only {len(videos)} videos (min: {min_videos_per_class})")

    total_videos = sum(class_stats.values())

    result = {
        "valid": num_classes >= expected_classes and len(issues) == 0,
        "num_classes": num_classes,
        "expected_classes": expected_classes,
        "total_videos": total_videos,
        "min_videos_per_class": min(class_stats.values()) if class_stats else 0,
        "max_videos_per_class": max(class_stats.values()) if class_stats else 0,
        "avg_videos_per_class": total_videos / num_classes if num_classes > 0 else 0,
        "issues": issues,
    }

    if result["valid"]:
        logger.info(f"✅ Dataset valid: {num_classes} classes, {total_videos} videos")
    else:
        logger.warning(f"⚠️ Dataset issues: {issues}")

    return result
