"""
ActionSense — Health Check Route.

System health and readiness endpoint (no auth required).
"""

from __future__ import annotations

from fastapi import APIRouter

from actionsense.api.schemas import HealthResponse
from actionsense.utils.device import get_gpu_memory_usage
from config.settings import get_settings

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="System health check",
    description="Returns system health including GPU status and uptime. No auth required.",
)
async def health_check():
    """Check system health and GPU status."""
    from actionsense.api.main import get_uptime

    settings = get_settings()
    gpu_info = get_gpu_memory_usage()

    return HealthResponse(
        status="healthy",
        version=settings.version,
        uptime_seconds=round(get_uptime(), 1),
        gpu_available=gpu_info.get("available", False),
        gpu_name=gpu_info.get("device_name"),
        gpu_memory_used_gb=gpu_info.get("allocated_gb"),
        gpu_memory_total_gb=gpu_info.get("total_gb"),
    )
