"""
ActionSense — Prediction Routes.

POST /predict endpoint for video action classification.
"""

from __future__ import annotations

import base64
import logging
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from actionsense.api.auth import TokenData, get_current_user
from actionsense.api.schemas import PredictRequest, PredictResponse, PredictionItem
from config.settings import get_settings

logger = logging.getLogger(__name__)

router = APIRouter()

# Lazy-loaded inference engine
_inference_engine = None


def _get_engine():
    """Get or create the inference engine singleton."""
    global _inference_engine
    if _inference_engine is None:
        from actionsense.inference.engine import InferenceEngine
        _inference_engine = InferenceEngine()
    return _inference_engine


@router.post(
    "/predict",
    response_model=PredictResponse,
    summary="Classify action in video",
    description="Submit a video file for action classification. Returns the predicted action with confidence scores.",
)
async def predict_action(
    file: UploadFile = File(..., description="Video file (MP4, AVI, MOV)"),
    top_k: int = 5,
    user: TokenData = Depends(get_current_user),
):
    """
    Predict human action from an uploaded video file.

    Returns top-K predicted actions with confidence scores.
    """
    settings = get_settings()

    # Validate file type
    if file.content_type and not file.content_type.startswith("video/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid content type: {file.content_type}. Expected video/*",
        )

    # Save uploaded file temporarily
    suffix = Path(file.filename or "video.mp4").suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        content = await file.read()

        # Check file size
        if len(content) > settings.max_video_size_mb * 1024 * 1024:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File too large. Max: {settings.max_video_size_mb}MB",
            )

        tmp.write(content)
        tmp_path = tmp.name

    try:
        engine = _get_engine()
        result = engine.predict_video(tmp_path, top_k=top_k)

        return PredictResponse(
            action=result.action,
            confidence=result.confidence,
            action_index=result.action_index,
            top_k=[PredictionItem(**item) for item in result.top_k],
            processing_time_ms=result.processing_time_ms,
            model_id="default",
        )

    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}",
        )
    finally:
        # Clean up temp file
        Path(tmp_path).unlink(missing_ok=True)


@router.post(
    "/predict/batch",
    response_model=list[PredictResponse],
    summary="Batch classify multiple videos",
)
async def predict_batch(
    files: list[UploadFile] = File(..., description="Multiple video files"),
    top_k: int = 5,
    user: TokenData = Depends(get_current_user),
):
    """Batch predict actions from multiple video files."""
    results = []

    for file in files:
        suffix = Path(file.filename or "video.mp4").suffix
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        try:
            engine = _get_engine()
            result = engine.predict_video(tmp_path, top_k=top_k)
            results.append(PredictResponse(
                action=result.action,
                confidence=result.confidence,
                action_index=result.action_index,
                top_k=[PredictionItem(**item) for item in result.top_k],
                processing_time_ms=result.processing_time_ms,
                model_id="default",
            ))
        except Exception as e:
            results.append(PredictResponse(
                action="error",
                confidence=0.0,
                action_index=-1,
                processing_time_ms=0.0,
                model_id="default",
            ))
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    return results
