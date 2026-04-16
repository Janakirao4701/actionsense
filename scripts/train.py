"""
ActionSense — Training CLI Script.

Usage:
    python scripts/train.py --model cnn_lstm --dataset ucf101 --epochs 50
    python scripts/train.py --model video_transformer --backbone resnet50 --lr 0.0001
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def parse_args():
    parser = argparse.ArgumentParser(
        description="ActionSense — Train an action recognition model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model
    parser.add_argument("--model", type=str, default="cnn_lstm",
                        choices=["cnn_lstm", "resnet3d", "r2plus1d", "video_transformer"],
                        help="Model architecture (default: cnn_lstm)")
    parser.add_argument("--backbone", type=str, default="resnet50",
                        help="CNN backbone for CNN+LSTM (default: resnet50)")
    parser.add_argument("--num-classes", type=int, default=101,
                        help="Number of action classes (default: 101)")
    parser.add_argument("--pretrained", action="store_true", default=True,
                        help="Use pretrained backbone weights")

    # Dataset
    parser.add_argument("--dataset", type=str, default="ucf101",
                        choices=["ucf101", "hmdb51"],
                        help="Dataset to train on (default: ucf101)")
    parser.add_argument("--data-dir", type=str, default="./data",
                        help="Data root directory")
    parser.add_argument("--clip-length", type=int, default=16,
                        help="Number of frames per clip (default: 16)")
    parser.add_argument("--resolution", type=int, default=224,
                        help="Input resolution (default: 224)")

    # Training
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50)")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate (default: 0.001)")
    parser.add_argument("--optimizer", type=str, default="adamw",
                        choices=["adamw", "adam", "sgd"], help="Optimizer (default: adamw)")
    parser.add_argument("--scheduler", type=str, default="cosine",
                        choices=["cosine", "step", "plateau", "none"],
                        help="LR scheduler (default: cosine)")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--label-smoothing", type=float, default=0.1)

    # Augmentation
    parser.add_argument("--no-mixup", action="store_true", help="Disable MixUp augmentation")
    parser.add_argument("--no-cutmix", action="store_true", help="Disable CutMix augmentation")
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP (mixed precision)")

    # Infrastructure
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cuda", "cpu"], help="Device (default: auto)")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers (default: 4)")
    parser.add_argument("--output-dir", type=str, default="./data/checkpoints",
                        help="Output directory for checkpoints")
    parser.add_argument("--run-name", type=str, default=None, help="MLflow run name")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")

    return parser.parse_args()


def main():
    args = parse_args()

    # Setup logging
    from actionsense.utils.logging import setup_logging
    setup_logging(level="INFO", log_dir=Path(args.output_dir) / "logs")

    from actionsense.utils.logging import get_logger
    logger = get_logger("train")

    logger.info("=" * 60)
    logger.info("🚀 ActionSense Training Script")
    logger.info("=" * 60)

    # Device
    from actionsense.utils.device import get_optimal_device
    device = get_optimal_device(args.device)

    # Create model
    from actionsense.models.registry import get_model

    model_kwargs = {"num_classes": args.num_classes}
    if args.model == "cnn_lstm":
        model_kwargs["backbone"] = args.backbone
        model_kwargs["pretrained"] = args.pretrained
    elif args.model in ("resnet3d", "r2plus1d"):
        model_kwargs["pretrained"] = args.pretrained

    model = get_model(args.model, **model_kwargs)

    # Create datasets
    from actionsense.data.dataset import UCF101Dataset, HMDB51Dataset, create_data_loaders

    data_dir = Path(args.data_dir)

    if args.dataset == "ucf101":
        video_dir = data_dir / "datasets" / "ucf101" / "videos"
        train_dataset = UCF101Dataset(video_dir, split="train", clip_length=args.clip_length, resolution=args.resolution)
        val_dataset = UCF101Dataset(video_dir, split="test", clip_length=args.clip_length, resolution=args.resolution)
    else:
        video_dir = data_dir / "datasets" / "hmdb51" / "videos"
        train_dataset = HMDB51Dataset(video_dir, split="train", clip_length=args.clip_length, resolution=args.resolution)
        val_dataset = HMDB51Dataset(video_dir, split="test", clip_length=args.clip_length, resolution=args.resolution)

    train_loader, val_loader = create_data_loaders(
        train_dataset, val_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # Configure training
    training_config = {
        "optimizer": args.optimizer,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "scheduler": args.scheduler,
        "warmup_epochs": args.warmup_epochs,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "use_amp": not args.no_amp,
        "use_mixup": not args.no_mixup,
        "use_cutmix": not args.no_cutmix,
        "label_smoothing": args.label_smoothing,
    }

    # Create trainer
    from actionsense.training.trainer import ActionTrainer

    trainer = ActionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        device=device,
        output_dir=args.output_dir,
        experiment_name=f"actionsense_{args.dataset}",
        run_name=args.run_name,
    )

    # Train
    results = trainer.train(
        epochs=args.epochs,
        resume_from=args.resume,
    )

    logger.info(f"🏁 Training finished | Best accuracy: {results['best_val_top1']:.4f}")


if __name__ == "__main__":
    main()
