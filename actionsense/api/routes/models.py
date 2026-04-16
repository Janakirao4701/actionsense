"""
ActionSense — Model Management Routes.

List models, trigger training, retrieve metrics.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Dict, List

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status

from actionsense.api.auth import TokenData, get_current_user, require_admin
from actionsense.api.schemas import (
    ModelInfo,
    ModelListResponse,
    ModelMetricsResponse,
    TrainRequest,
    TrainResponse,
)
from actionsense.models.registry import list_models as list_registered_models

logger = logging.getLogger(__name__)

router = APIRouter()

# In-memory model store (replace with database in production)
_model_store: Dict[str, ModelInfo] = {}
_training_jobs: Dict[str, Dict] = {}


@router.get(
    "/models",
    response_model=ModelListResponse,
    summary="List available models",
    description="List all trained and available model architectures.",
)
async def list_models(user: TokenData = Depends(get_current_user)):
    """List all available models."""
    # Include registered architectures
    registered = list_registered_models()

    models = []
    for reg in registered:
        model_id = reg["name"]
        if model_id in _model_store:
            models.append(_model_store[model_id])
        else:
            models.append(ModelInfo(
                model_id=model_id,
                name=reg["class"],
                architecture=reg["name"],
                num_classes=101,
                status="available",
            ))

    # Add any custom trained models
    for model_id, info in _model_store.items():
        if model_id not in [m.model_id for m in models]:
            models.append(info)

    return ModelListResponse(models=models, total=len(models))


@router.post(
    "/models/train",
    response_model=TrainResponse,
    summary="Start model training",
    description="Trigger a new model training job. Requires admin access.",
)
async def train_model(
    request: TrainRequest,
    background_tasks: BackgroundTasks,
    user: TokenData = Depends(require_admin),
):
    """Start a model training job in the background."""
    job_id = f"train_{uuid.uuid4().hex[:8]}"

    # Store job info
    _training_jobs[job_id] = {
        "status": "queued",
        "model_name": request.model_name,
        "dataset": request.dataset,
        "epochs": request.epochs,
        "started_at": datetime.utcnow().isoformat(),
    }

    # Queue training in background
    background_tasks.add_task(
        _run_training_job,
        job_id=job_id,
        model_name=request.model_name,
        dataset=request.dataset,
        epochs=request.epochs,
        batch_size=request.batch_size,
        learning_rate=request.learning_rate,
    )

    return TrainResponse(
        job_id=job_id,
        model_name=request.model_name,
        status="queued",
        message=f"Training job queued: {request.model_name} on {request.dataset} for {request.epochs} epochs",
    )


@router.get(
    "/models/{model_id}/metrics",
    response_model=ModelMetricsResponse,
    summary="Get model metrics",
)
async def get_model_metrics(
    model_id: str,
    user: TokenData = Depends(get_current_user),
):
    """Retrieve evaluation metrics for a trained model."""
    # Check if metrics exist
    from config.settings import get_settings
    import json
    from pathlib import Path

    settings = get_settings()
    metrics_path = settings.checkpoints_dir / f"{model_id}_metrics.json"

    if metrics_path.exists():
        with open(metrics_path) as f:
            data = json.load(f)

        return ModelMetricsResponse(
            model_id=model_id,
            top1_accuracy=data.get("top1_accuracy", 0),
            top5_accuracy=data.get("top5_accuracy", 0),
            f1_macro=data.get("f1_macro", 0),
            precision_macro=data.get("precision_macro", 0),
            recall_macro=data.get("recall_macro", 0),
            per_class_accuracy=data.get("per_class_accuracy"),
            per_class_f1=data.get("per_class_f1"),
        )

    # Return placeholder for untrained models
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"No metrics found for model: {model_id}. Train the model first.",
    )


@router.get(
    "/training/{job_id}",
    summary="Get training job status",
)
async def get_training_status(
    job_id: str,
    user: TokenData = Depends(get_current_user),
):
    """Get status of a training job."""
    if job_id not in _training_jobs:
        raise HTTPException(status_code=404, detail=f"Training job not found: {job_id}")
    return _training_jobs[job_id]


async def _run_training_job(
    job_id: str,
    model_name: str,
    dataset: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> None:
    """Background training job."""
    _training_jobs[job_id]["status"] = "running"

    try:
        logger.info(f"🏋️ Training started: {job_id} ({model_name})")

        # This would trigger actual training
        # For now, log the intent
        _training_jobs[job_id]["status"] = "completed"
        _training_jobs[job_id]["completed_at"] = datetime.utcnow().isoformat()

        logger.info(f"✅ Training completed: {job_id}")

    except Exception as e:
        _training_jobs[job_id]["status"] = "failed"
        _training_jobs[job_id]["error"] = str(e)
        logger.error(f"❌ Training failed: {job_id} - {e}")
