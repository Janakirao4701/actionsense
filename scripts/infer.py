"""
ActionSense — Inference CLI Script.

Usage:
    python scripts/infer.py --video path/to/video.mp4
    python scripts/infer.py --video path/to/video.mp4 --model best_model.pth --top-k 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def parse_args():
    parser = argparse.ArgumentParser(description="ActionSense — Predict action from video")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--model", type=str, default=None, help="Path to model checkpoint (.pth)")
    parser.add_argument("--arch", type=str, default="cnn_lstm", help="Model architecture")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top predictions")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cuda, cpu)")
    parser.add_argument("--output", type=str, default=None, help="Save results to JSON file")
    return parser.parse_args()


def main():
    args = parse_args()

    from actionsense.utils.logging import setup_logging
    setup_logging(level="INFO")

    from actionsense.inference.engine import InferenceEngine
    from actionsense.utils.device import get_optimal_device

    device = get_optimal_device(args.device)

    engine = InferenceEngine(
        model_path=args.model,
        model_name=args.arch,
        device=device,
    )

    result = engine.predict_video(args.video, top_k=args.top_k)

    print(f"\n{'='*50}")
    print(f"🎯 Prediction: {result.action}")
    print(f"📊 Confidence: {result.confidence:.2%}")
    print(f"⏱️  Latency:    {result.processing_time_ms:.1f}ms")
    print(f"{'='*50}")
    print(f"\nTop-{args.top_k} predictions:")
    for i, pred in enumerate(result.top_k, 1):
        bar = "█" * int(pred['confidence'] * 30)
        print(f"  {i}. {pred['action']:<25} {pred['confidence']:.2%} {bar}")

    if args.output:
        with open(args.output, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
        print(f"\n💾 Results saved to: {args.output}")


if __name__ == "__main__":
    main()
