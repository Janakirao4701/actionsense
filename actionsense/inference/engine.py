"""
ActionSense — Inference Engine.

Production inference pipeline: load model → preprocess → predict → postprocess.
Supports single-clip, batch, and streaming modes with ONNX acceleration.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast

from actionsense.data.preprocessing import VideoPreprocessor
from actionsense.models.registry import get_model
from actionsense.utils.device import get_optimal_device
from config.constants import UCF101_CLASSES

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Single prediction output."""
    action: str
    confidence: float
    action_index: int
    top_k: List[Dict[str, float]] = field(default_factory=list)
    processing_time_ms: float = 0.0
    frame_count: int = 0

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "confidence": round(self.confidence, 4),
            "action_index": self.action_index,
            "top_k": self.top_k,
            "processing_time_ms": round(self.processing_time_ms, 2),
            "frame_count": self.frame_count,
        }


class InferenceEngine:
    """
    Production inference engine for action recognition.

    Handles model loading, preprocessing, prediction, and postprocessing
    with support for PyTorch and ONNX runtime.
    """

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        model_name: str = "cnn_lstm",
        model_config: Optional[Dict] = None,
        class_names: Optional[List[str]] = None,
        device: Optional[torch.device] = None,
        clip_length: int = 16,
        resolution: int = 224,
        use_amp: bool = True,
    ):
        self.device = device or get_optimal_device()
        self.class_names = class_names or UCF101_CLASSES
        self.num_classes = len(self.class_names)
        self.use_amp = use_amp
        self.clip_length = clip_length
        self.resolution = resolution

        # Preprocessor
        self.preprocessor = VideoPreprocessor(
            clip_length=clip_length,
            resolution=resolution,
        )

        # Load model
        self.model = self._load_model(model_path, model_name, model_config)
        self.model.eval()

        # ONNX runtime (optional)
        self.onnx_session = None

        logger.info(
            f"🔮 InferenceEngine ready | Model: {model_name} | "
            f"Device: {self.device} | Classes: {self.num_classes}"
        )

    def _load_model(
        self,
        model_path: Optional[str | Path],
        model_name: str,
        model_config: Optional[Dict],
    ) -> nn.Module:
        """Load model from checkpoint or create new."""
        config = model_config or {}
        config.setdefault("num_classes", self.num_classes)

        model = get_model(model_name, **config)

        if model_path:
            path = Path(model_path)
            if path.suffix == ".onnx":
                self._load_onnx(path)
                return model  # Return PyTorch model as fallback

            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
            if "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            else:
                model.load_state_dict(checkpoint)
            logger.info(f"📂 Loaded checkpoint: {path}")

        model = model.to(self.device)

        # Try torch.compile for faster inference
        if hasattr(torch, "compile") and self.device.type == "cuda":
            try:
                model = torch.compile(model, mode="reduce-overhead")
                logger.info("⚡ Model compiled for inference")
            except Exception:
                pass

        return model

    def _load_onnx(self, path: Path) -> None:
        """Load ONNX model for accelerated inference."""
        try:
            import onnxruntime as ort

            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self.onnx_session = ort.InferenceSession(str(path), providers=providers)
            logger.info(f"📂 ONNX model loaded: {path}")
        except ImportError:
            logger.warning("onnxruntime not available, using PyTorch")

    @torch.no_grad()
    def predict_video(
        self,
        video_path: str | Path,
        top_k: int = 5,
    ) -> PredictionResult:
        """
        Predict action from a video file.

        Args:
            video_path: Path to video file
            top_k: Number of top predictions to return

        Returns:
            PredictionResult with action label and confidence
        """
        start_time = time.perf_counter()

        # Preprocess
        tensor = self.preprocessor.preprocess_video(video_path)
        tensor = tensor.to(self.device)

        # Predict
        result = self._predict_tensor(tensor, top_k)
        result.processing_time_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            f"🎯 {result.action} ({result.confidence:.2%}) | "
            f"{result.processing_time_ms:.1f}ms"
        )

        return result

    @torch.no_grad()
    def predict_frames(
        self,
        frames: np.ndarray,
        top_k: int = 5,
    ) -> PredictionResult:
        """
        Predict action from pre-extracted frames.

        Args:
            frames: Video frames (T, H, W, C) RGB uint8
            top_k: Number of top predictions

        Returns:
            PredictionResult
        """
        start_time = time.perf_counter()

        tensor = self.preprocessor.preprocess_frames(frames)
        tensor = tensor.to(self.device)

        result = self._predict_tensor(tensor, top_k)
        result.processing_time_ms = (time.perf_counter() - start_time) * 1000
        result.frame_count = len(frames)

        return result

    @torch.no_grad()
    def predict_tensor(
        self,
        tensor: torch.Tensor,
        top_k: int = 5,
    ) -> PredictionResult:
        """
        Predict from preprocessed tensor.

        Args:
            tensor: Preprocessed tensor (1, T, C, H, W) or (T, C, H, W)

        Returns:
            PredictionResult
        """
        start_time = time.perf_counter()

        if tensor.dim() == 4:
            tensor = tensor.unsqueeze(0)
        tensor = tensor.to(self.device)

        result = self._predict_tensor(tensor, top_k)
        result.processing_time_ms = (time.perf_counter() - start_time) * 1000
        return result

    def _predict_tensor(self, tensor: torch.Tensor, top_k: int) -> PredictionResult:
        """Internal prediction from tensor."""
        # ONNX inference
        if self.onnx_session:
            return self._predict_onnx(tensor, top_k)

        # PyTorch inference
        with autocast(device_type=self.device.type, enabled=self.use_amp):
            logits = self.model(tensor)

        probs = torch.softmax(logits, dim=1)
        top_probs, top_indices = probs.topk(min(top_k, self.num_classes), dim=1)

        pred_idx = top_indices[0, 0].item()
        pred_conf = top_probs[0, 0].item()

        top_k_results = [
            {"action": self.class_names[idx.item()], "confidence": round(prob.item(), 4)}
            for prob, idx in zip(top_probs[0], top_indices[0])
        ]

        return PredictionResult(
            action=self.class_names[pred_idx],
            confidence=pred_conf,
            action_index=pred_idx,
            top_k=top_k_results,
        )

    def _predict_onnx(self, tensor: torch.Tensor, top_k: int) -> PredictionResult:
        """ONNX Runtime inference."""
        input_name = self.onnx_session.get_inputs()[0].name
        input_data = tensor.cpu().numpy()

        outputs = self.onnx_session.run(None, {input_name: input_data})
        logits = outputs[0]

        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        top_indices = np.argsort(probs[0])[::-1][:top_k]

        pred_idx = top_indices[0]
        pred_conf = float(probs[0, pred_idx])

        top_k_results = [
            {"action": self.class_names[idx], "confidence": round(float(probs[0, idx]), 4)}
            for idx in top_indices
        ]

        return PredictionResult(
            action=self.class_names[pred_idx],
            confidence=pred_conf,
            action_index=int(pred_idx),
            top_k=top_k_results,
        )

    @torch.no_grad()
    def predict_batch(
        self,
        video_paths: List[str | Path],
        top_k: int = 5,
    ) -> List[PredictionResult]:
        """
        Batch predict actions from multiple videos.

        Args:
            video_paths: List of video file paths
            top_k: Number of top predictions per video

        Returns:
            List of PredictionResult
        """
        results = []
        for path in video_paths:
            try:
                result = self.predict_video(path, top_k)
                results.append(result)
            except Exception as e:
                logger.error(f"Error predicting {path}: {e}")
                results.append(PredictionResult(
                    action="error",
                    confidence=0.0,
                    action_index=-1,
                ))
        return results

    def export_onnx(
        self,
        output_path: str | Path,
        opset_version: int = 17,
    ) -> Path:
        """
        Export model to ONNX format.

        Args:
            output_path: Output ONNX file path
            opset_version: ONNX opset version

        Returns:
            Path to exported ONNX model
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        dummy_input = torch.randn(
            1, self.clip_length, 3, self.resolution, self.resolution,
            device=self.device,
        )

        # Unwrap compiled model if needed
        model = self.model
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod

        model.eval()
        torch.onnx.export(
            model,
            dummy_input,
            str(output_path),
            opset_version=opset_version,
            input_names=["video"],
            output_names=["logits"],
            dynamic_axes={
                "video": {0: "batch_size"},
                "logits": {0: "batch_size"},
            },
        )

        logger.info(f"📦 ONNX model exported: {output_path}")
        return output_path
