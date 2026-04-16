"""
ActionSense — Centralized Configuration via Pydantic Settings.

Loads configuration from environment variables and .env files.
All settings are validated and typed at startup.
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class DeviceType(str, Enum):
    CUDA = "cuda"
    CPU = "cpu"
    MPS = "mps"
    AUTO = "auto"


# ─── Resolve project root ──────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class AppSettings(BaseSettings):
    """Core application settings."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ──
    app_name: str = "ActionSense"
    app_env: Environment = Environment.DEVELOPMENT
    debug: bool = True
    log_level: str = "INFO"
    version: str = "1.0.0"

    # ── API Server ──
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4
    cors_origins: List[str] = ["http://localhost:3000", "http://localhost:8000"]

    # ── Authentication ──
    jwt_secret_key: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 30

    # ── Database ──
    database_url: str = "postgresql://actionsense:password@localhost:5432/actionsense"
    redis_url: str = "redis://localhost:6379/0"

    # ── Storage ──
    data_dir: Path = PROJECT_ROOT / "data"
    datasets_dir: Path = PROJECT_ROOT / "data" / "datasets"
    models_dir: Path = PROJECT_ROOT / "data" / "models"
    checkpoints_dir: Path = PROJECT_ROOT / "data" / "checkpoints"
    uploads_dir: Path = PROJECT_ROOT / "data" / "uploads"
    logs_dir: Path = PROJECT_ROOT / "logs"

    # ── Training ──
    default_device: DeviceType = DeviceType.CUDA
    default_batch_size: int = 16
    default_num_workers: int = 4
    default_epochs: int = 50
    default_learning_rate: float = 0.001
    mixed_precision: bool = True

    # ── MLflow ──
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "actionsense"

    # ── Video Processing ──
    max_video_size_mb: int = 500
    supported_formats: List[str] = ["mp4", "avi", "mov", "mkv", "webm"]
    default_fps: int = 30
    default_resolution: int = 224
    clip_length: int = 16

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors(cls, v: str | List[str]) -> List[str]:
        if isinstance(v, str):
            import json
            return json.loads(v)
        return v

    @field_validator("supported_formats", mode="before")
    @classmethod
    def parse_formats(cls, v: str | List[str]) -> List[str]:
        if isinstance(v, str):
            return [f.strip() for f in v.split(",")]
        return v

    def ensure_directories(self) -> None:
        """Create all required directories if they don't exist."""
        for path_field in [
            self.data_dir, self.datasets_dir, self.models_dir,
            self.checkpoints_dir, self.uploads_dir, self.logs_dir,
        ]:
            path_field.mkdir(parents=True, exist_ok=True)

    @property
    def is_production(self) -> bool:
        return self.app_env == Environment.PRODUCTION

    @property
    def is_debug(self) -> bool:
        return self.debug and not self.is_production


class ModelConfig(BaseSettings):
    """Model-specific configuration."""

    model_config = SettingsConfigDict(extra="ignore")

    # Architecture defaults
    num_classes: int = 101
    clip_length: int = 16
    input_resolution: int = 224
    in_channels: int = 3

    # CNN + LSTM
    cnn_backbone: str = "resnet50"
    lstm_hidden_size: int = 512
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.3

    # 3D CNN
    resnet3d_depth: int = 18
    resnet3d_pretrained: bool = True

    # Transformer
    transformer_dim: int = 768
    transformer_depth: int = 12
    transformer_heads: int = 12
    transformer_mlp_ratio: float = 4.0
    transformer_patch_size: int = 16
    transformer_dropout: float = 0.1


class TrainingConfig(BaseSettings):
    """Training hyperparameters."""

    model_config = SettingsConfigDict(extra="ignore")

    # Optimizer
    optimizer: str = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    momentum: float = 0.9
    betas: tuple = (0.9, 0.999)

    # Scheduler
    scheduler: str = "cosine"
    warmup_epochs: int = 5
    min_lr: float = 1e-6

    # Training
    epochs: int = 50
    batch_size: int = 16
    num_workers: int = 4
    gradient_clip_max_norm: float = 1.0
    accumulation_steps: int = 1

    # Mixed Precision
    use_amp: bool = True

    # Checkpointing
    save_every_n_epochs: int = 5
    keep_top_k_checkpoints: int = 3

    # Early Stopping
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 1e-4

    # Data Augmentation
    use_mixup: bool = True
    mixup_alpha: float = 0.2
    use_cutmix: bool = True
    cutmix_alpha: float = 1.0
    label_smoothing: float = 0.1

    # Regularization
    dropout: float = 0.3
    drop_path_rate: float = 0.1
    stochastic_depth_rate: float = 0.1


# ─── Singleton Settings Instance ───────────────────────────
_settings: Optional[AppSettings] = None
_model_config: Optional[ModelConfig] = None
_training_config: Optional[TrainingConfig] = None


def get_settings() -> AppSettings:
    """Get or create the singleton settings instance."""
    global _settings
    if _settings is None:
        _settings = AppSettings()
    return _settings


def get_model_config(**overrides) -> ModelConfig:
    """Get model configuration with optional overrides."""
    global _model_config
    if overrides or _model_config is None:
        _model_config = ModelConfig(**overrides)
    return _model_config


def get_training_config(**overrides) -> TrainingConfig:
    """Get training configuration with optional overrides."""
    global _training_config
    if overrides or _training_config is None:
        _training_config = TrainingConfig(**overrides)
    return _training_config
