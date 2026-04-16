"""
ActionSense — Evaluation CLI Script.

Usage:
    python scripts/evaluate.py --checkpoint data/checkpoints/best_model.pth --dataset ucf101
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def parse_args():
    parser = argparse.ArgumentParser(description="ActionSense — Evaluate a trained model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--arch", type=str, default="cnn_lstm", help="Model architecture")
    parser.add_argument("--dataset", type=str, default="ucf101", choices=["ucf101", "hmdb51"])
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-dir", type=str, default="./data/evaluation")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main():
    args = parse_args()

    from actionsense.utils.logging import setup_logging
    setup_logging(level="INFO")
    from actionsense.utils.logging import get_logger
    logger = get_logger("evaluate")

    from actionsense.utils.device import get_optimal_device
    from actionsense.models.registry import get_model
    from actionsense.data.dataset import UCF101Dataset, HMDB51Dataset, create_data_loaders
    from actionsense.training.evaluator import evaluate_model, save_evaluation_report
    from config.constants import UCF101_CLASSES, HMDB51_CLASSES

    import torch

    device = get_optimal_device(args.device)
    data_dir = Path(args.data_dir)

    # Select dataset config
    if args.dataset == "ucf101":
        class_names = UCF101_CLASSES
        num_classes = 101
        video_dir = data_dir / "datasets" / "ucf101" / "videos"
        DatasetClass = UCF101Dataset
    else:
        class_names = HMDB51_CLASSES
        num_classes = 51
        video_dir = data_dir / "datasets" / "hmdb51" / "videos"
        DatasetClass = HMDB51Dataset

    # Load model
    model = get_model(args.arch, num_classes=num_classes)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model = model.to(device)

    logger.info(f"📂 Loaded checkpoint: {args.checkpoint}")

    # Create dataset
    val_dataset = DatasetClass(video_dir, split="test")
    _, val_loader = create_data_loaders(val_dataset, val_dataset, batch_size=args.batch_size)

    # Evaluate
    metrics = evaluate_model(model, val_loader, device, class_names=class_names, num_classes=num_classes)

    # Save report
    saved = save_evaluation_report(
        metrics, output_dir=args.output_dir,
        class_names=class_names, model_name=args.arch,
    )

    print(f"\n{'='*50}")
    print(f"📊 Evaluation Results — {args.arch} on {args.dataset}")
    print(f"{'='*50}")
    print(f"  Top-1 Accuracy:  {metrics.top1_accuracy:.4f}")
    print(f"  Top-5 Accuracy:  {metrics.top5_accuracy:.4f}")
    print(f"  F1 (macro):      {metrics.f1_macro:.4f}")
    print(f"  Precision:       {metrics.precision_macro:.4f}")
    print(f"  Recall:          {metrics.recall_macro:.4f}")
    print(f"  Total Samples:   {metrics.total_samples}")
    print(f"{'='*50}")
    print(f"\n📄 Reports saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
