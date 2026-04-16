"""
ActionSense — Auth Routes.

Token generation endpoint.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from actionsense.api.auth import authenticate_user, create_access_token
from actionsense.api.schemas import TokenRequest, TokenResponse
from config.settings import get_settings

router = APIRouter()


@router.post(
    "/auth/token",
    response_model=TokenResponse,
    summary="Generate access token",
    description="Authenticate with username/password to receive a JWT Bearer token.",
)
async def login(request: TokenRequest):
    """Generate JWT access token."""
    user = authenticate_user(request.username, request.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    settings = get_settings()
    token = create_access_token(
        username=user["username"],
        role=user["role"],
    )

    return TokenResponse(
        access_token=token,
        token_type="bearer",
        expires_in=settings.jwt_access_token_expire_minutes * 60,
        role=user["role"],
    )
