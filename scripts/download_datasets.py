"""
ActionSense — Dataset Download CLI Script.

Usage:
    python scripts/download_datasets.py --dataset ucf101
    python scripts/download_datasets.py --dataset hmdb51
    python scripts/download_datasets.py --dataset all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def parse_args():
    parser = argparse.ArgumentParser(description="ActionSense — Download benchmark datasets")
    parser.add_argument("--dataset", type=str, default="ucf101",
                        choices=["ucf101", "hmdb51", "all"],
                        help="Dataset to download (default: ucf101)")
    parser.add_argument("--data-dir", type=str, default="./data",
                        help="Data root directory (default: ./data)")
    parser.add_argument("--verify", action="store_true",
                        help="Verify dataset integrity after download")
    return parser.parse_args()


def main():
    args = parse_args()

    from actionsense.utils.logging import setup_logging
    setup_logging(level="INFO")

    from actionsense.data.download import download_ucf101, download_hmdb51, verify_dataset_integrity

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset in ("ucf101", "all"):
        print("\n" + "="*60)
        print("📥 Downloading UCF-101 Dataset")
        print("="*60)
        video_dir = download_ucf101(data_dir)

        if args.verify and video_dir.exists():
            result = verify_dataset_integrity(video_dir, expected_classes=101)
            print(f"\n✅ Verification: {'PASSED' if result['valid'] else 'FAILED'}")
            print(f"   Classes: {result['num_classes']}/{result['expected_classes']}")
            print(f"   Videos: {result['total_videos']}")

    if args.dataset in ("hmdb51", "all"):
        print("\n" + "="*60)
        print("📥 Downloading HMDB-51 Dataset")
        print("="*60)
        video_dir = download_hmdb51(data_dir)

        if args.verify and video_dir.exists():
            result = verify_dataset_integrity(video_dir, expected_classes=51)
            print(f"\n✅ Verification: {'PASSED' if result['valid'] else 'FAILED'}")

    print("\n🎉 Download complete!")


if __name__ == "__main__":
    main()
