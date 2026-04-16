# ═══════════════════════════════════════════════════════════
# ActionSense — Multi-Stage Dockerfile
# CUDA-enabled for GPU inference & training
# ═══════════════════════════════════════════════════════════

# Stage 1: Base image with CUDA and Python
FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip \
    libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender1 \
    ffmpeg curl unrar \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

WORKDIR /app

# Stage 2: Install dependencies
FROM base AS deps

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Stage 3: Application
FROM deps AS app

COPY . .

# Create data directories
RUN mkdir -p data/datasets data/models data/checkpoints data/uploads logs

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

# Default command: start API server
CMD ["python", "-m", "uvicorn", "actionsense.api.main:app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
