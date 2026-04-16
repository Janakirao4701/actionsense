"""
ActionSense — FastAPI Application Entry Point.

Main application with versioned routing, CORS, middleware, and lifecycle events.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from actionsense.api.routes import health, models, predict, stream
from config.constants import API_V1_PREFIX
from config.settings import get_settings

logger = logging.getLogger(__name__)

# ─── Application startup / shutdown ────────────────────────
_start_time: float = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle manager."""
    global _start_time
    _start_time = time.time()

    settings = get_settings()
    settings.ensure_directories()

    logger.info("=" * 60)
    logger.info("🚀 ActionSense API starting up...")
    logger.info(f"   Version: {settings.version}")
    logger.info(f"   Environment: {settings.app_env.value}")
    logger.info(f"   API: http://{settings.api_host}:{settings.api_port}")
    logger.info("=" * 60)

    yield

    logger.info("👋 ActionSense API shutting down...")


def get_uptime() -> float:
    """Get server uptime in seconds."""
    return time.time() - _start_time


# ─── Create FastAPI Application ────────────────────────────

def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="ActionSense API",
        description=(
            "**ActionSense** — A Data-Driven Approach to Human Action Recognition.\n\n"
            "Production-grade REST API for real-time human action classification "
            "from video streams and clips.\n\n"
            "### Features\n"
            "- 🎬 Video clip action classification\n"
            "- 📡 Real-time RTSP stream inference\n"
            "- 🧠 Multiple model architectures (CNN+LSTM, 3D-CNN, Transformer)\n"
            "- 📊 Model training and evaluation\n"
            "- 🔐 JWT Bearer authentication with RBAC\n"
        ),
        version=settings.version,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── CORS ──
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request timing middleware ──
    @app.middleware("http")
    async def add_timing_header(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - start) * 1000
        response.headers["X-Process-Time-Ms"] = f"{elapsed:.2f}"
        return response

    # ── Global error handler ──
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled error: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal Server Error",
                "detail": str(exc) if settings.is_debug else "An unexpected error occurred",
            },
        )

    # ── Register API routes ──
    app.include_router(health.router, prefix=API_V1_PREFIX, tags=["Health"])
    app.include_router(predict.router, prefix=API_V1_PREFIX, tags=["Prediction"])
    app.include_router(stream.router, prefix=API_V1_PREFIX, tags=["Streaming"])
    app.include_router(models.router, prefix=API_V1_PREFIX, tags=["Models"])

    # ── Auth endpoint (no prefix) ──
    from actionsense.api.routes import auth as auth_routes
    app.include_router(auth_routes.router, prefix=API_V1_PREFIX, tags=["Authentication"])

    # ── Serve dashboard static files ──
    dashboard_dir = Path(__file__).resolve().parent.parent.parent / "dashboard"
    if dashboard_dir.exists():
        app.mount("/dashboard", StaticFiles(directory=str(dashboard_dir), html=True), name="dashboard")

    # ── Root redirect ──
    @app.get("/", include_in_schema=False)
    async def root():
        return {
            "name": "ActionSense API",
            "version": settings.version,
            "docs": "/docs",
            "dashboard": "/dashboard",
        }

    return app


# ─── Application Instance ─────────────────────────────────
app = create_app()


def start_server() -> None:
    """Start the API server."""
    settings = get_settings()
    uvicorn.run(
        "actionsense.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        reload=settings.is_debug,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    start_server()
