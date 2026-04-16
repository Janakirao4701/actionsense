"""
ActionSense — Streaming Routes.

Start/stop real-time RTSP stream inference sessions.
"""

from __future__ import annotations

import logging
import uuid
from typing import Dict

from fastapi import APIRouter, Depends, HTTPException, status

from actionsense.api.auth import TokenData, get_current_user, require_operator
from actionsense.api.schemas import StreamStartRequest, StreamStartResponse, StreamStatusResponse

logger = logging.getLogger(__name__)

router = APIRouter()

# In-memory stream manager (singleton per process)
_stream_manager = None


def _get_stream_manager():
    """Get or create stream inference manager."""
    global _stream_manager
    if _stream_manager is None:
        from actionsense.inference.engine import InferenceEngine
        from actionsense.inference.stream import StreamInference
        engine = InferenceEngine()
        _stream_manager = StreamInference(engine)
    return _stream_manager


@router.post(
    "/stream/start",
    response_model=StreamStartResponse,
    summary="Start stream inference",
    description="Begin real-time action recognition on an RTSP stream.",
)
async def start_stream(
    request: StreamStartRequest,
    user: TokenData = Depends(require_operator),
):
    """Start real-time inference on a video stream."""
    manager = _get_stream_manager()
    stream_id = f"stream_{uuid.uuid4().hex[:8]}"

    try:
        manager.start_stream(
            source=request.source_url,
            stream_id=stream_id,
        )

        return StreamStartResponse(
            stream_id=stream_id,
            source=request.source_url,
            status="active",
            message=f"Stream inference started: {stream_id}",
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.delete(
    "/stream/{stream_id}",
    summary="Stop stream inference",
    description="Stop an active stream inference session.",
)
async def stop_stream(
    stream_id: str,
    user: TokenData = Depends(require_operator),
):
    """Stop an active stream inference session."""
    manager = _get_stream_manager()

    try:
        manager.stop_stream(stream_id)
        return {"message": f"Stream stopped: {stream_id}"}
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@router.get(
    "/stream/{stream_id}",
    response_model=StreamStatusResponse,
    summary="Get stream status",
)
async def get_stream_status(
    stream_id: str,
    user: TokenData = Depends(get_current_user),
):
    """Get the status of an active stream."""
    manager = _get_stream_manager()

    try:
        s = manager.get_status(stream_id)
        return StreamStatusResponse(**s.to_dict())
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@router.get(
    "/streams",
    summary="List all streams",
)
async def list_streams(
    user: TokenData = Depends(get_current_user),
):
    """List all active and inactive stream sessions."""
    manager = _get_stream_manager()
    return {
        "streams": [s.to_dict() for s in manager.active_streams.values()],
        "total": len(manager.active_streams),
    }
