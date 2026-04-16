"""
ActionSense — Pydantic Request/Response Schemas.

All API data models with validation, serialization, and OpenAPI docs.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ─── Auth Schemas ──────────────────────────────────────────

class UserRole(str, Enum):
    ADMIN = "admin"
    OPERATOR = "operator"
    VIEWER = "viewer"


class TokenRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    password: str = Field(..., min_length=6)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    role: UserRole


# ─── Prediction Schemas ────────────────────────────────────

class PredictRequest(BaseModel):
    video_url: Optional[str] = Field(None, description="URL to video file")
    frames_base64: Optional[str] = Field(None, description="Base64-encoded video frames")
    top_k: int = Field(5, ge=1, le=20, description="Number of top predictions")
    model_id: Optional[str] = Field(None, description="Specific model version to use")


class PredictionItem(BaseModel):
    action: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    action: str = Field(..., description="Top predicted action class")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Prediction confidence")
    action_index: int = Field(..., description="Class index")
    top_k: List[PredictionItem] = Field(default_factory=list)
    processing_time_ms: float = Field(..., description="Inference time in milliseconds")
    model_id: str = Field("default", description="Model used for prediction")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ─── Stream Schemas ────────────────────────────────────────

class StreamStartRequest(BaseModel):
    source_url: str = Field(..., description="RTSP stream URL or video path")
    model_id: Optional[str] = Field(None, description="Model to use")
    clip_length: int = Field(16, ge=8, le=64)
    stride: int = Field(8, ge=1, le=32)
    alert_actions: Optional[List[str]] = Field(None, description="Action classes to alert on")


class StreamStartResponse(BaseModel):
    stream_id: str
    source: str
    status: str = "active"
    message: str


class StreamStatusResponse(BaseModel):
    stream_id: str
    source: str
    is_active: bool
    frames_processed: int
    predictions_made: int
    fps: float
    last_prediction: Optional[PredictResponse] = None


# ─── Model Schemas ─────────────────────────────────────────

class ModelInfo(BaseModel):
    model_id: str
    name: str
    architecture: str
    num_classes: int
    dataset: str = "ucf101"
    accuracy: Optional[float] = None
    created_at: Optional[datetime] = None
    status: str = "ready"


class ModelListResponse(BaseModel):
    models: List[ModelInfo]
    total: int


class TrainRequest(BaseModel):
    model_name: str = Field(..., description="Architecture name (cnn_lstm, resnet3d, video_transformer)")
    dataset: str = Field("ucf101", description="Dataset to train on")
    epochs: int = Field(50, ge=1, le=500)
    batch_size: int = Field(16, ge=1, le=128)
    learning_rate: float = Field(0.001, gt=0, lt=1)
    backbone: Optional[str] = Field(None, description="Pretrained backbone name")
    run_name: Optional[str] = None


class TrainResponse(BaseModel):
    job_id: str
    model_name: str
    status: str = "started"
    message: str


class ModelMetricsResponse(BaseModel):
    model_id: str
    top1_accuracy: float
    top5_accuracy: float
    f1_macro: float
    precision_macro: float
    recall_macro: float
    per_class_accuracy: Optional[Dict[str, float]] = None
    per_class_f1: Optional[Dict[str, float]] = None
    confusion_matrix: Optional[List[List[int]]] = None
    evaluated_at: Optional[datetime] = None


# ─── Dataset Schemas ───────────────────────────────────────

class DatasetUploadResponse(BaseModel):
    dataset_id: str
    name: str
    num_videos: int
    num_classes: int
    status: str = "uploaded"
    message: str


# ─── Health Schemas ────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str
    uptime_seconds: float
    gpu_available: bool
    gpu_name: Optional[str] = None
    gpu_memory_used_gb: Optional[float] = None
    gpu_memory_total_gb: Optional[float] = None
    active_streams: int = 0
    models_loaded: int = 0


# ─── Error Schemas ─────────────────────────────────────────

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    status_code: int
    timestamp: datetime = Field(default_factory=datetime.utcnow)
