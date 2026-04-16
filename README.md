# 🎯 ActionSense — Human Action Recognition Platform

<p align="center">
  <strong>A Data-Driven Approach to Human Action Recognition</strong><br>
  <em>Production-grade deep learning for real-time video action classification</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.x-red.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/FastAPI-0.110+-green.svg" alt="FastAPI">
  <img src="https://img.shields.io/badge/CUDA-12.x-76B900.svg" alt="CUDA">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License">
</p>

---

## ✨ Features

| Category | Highlights |
|----------|-----------|
| **🧠 Models** | CNN+LSTM, ResNet3D, R(2+1)D, Video Transformer (TimeSformer) |
| **📦 Backbones** | ResNet-18/50/101, EfficientNet, ViT, Swin Transformer |
| **📊 Datasets** | UCF-101 (101 classes), HMDB-51 (51 classes), Kinetics-400 |
| **⚡ Training** | AMP, MixUp/CutMix, gradient accumulation, torch.compile |
| **🔮 Inference** | PyTorch & ONNX Runtime, batch & streaming modes |
| **📡 Streaming** | Real-time RTSP/webcam action recognition |
| **🌐 API** | FastAPI REST with JWT auth, RBAC, OpenAPI docs |
| **📈 Dashboard** | Premium dark-mode evaluation dashboard with Chart.js |
| **🐳 DevOps** | Docker + Docker Compose, MLflow integration |

---

## 📁 Project Structure

```
actionsense/
├── actionsense/             # Core Python package
│   ├── api/                 # FastAPI REST API
│   │   ├── routes/          # Endpoint handlers
│   │   ├── auth.py          # JWT authentication
│   │   ├── main.py          # App entry point
│   │   └── schemas.py       # Pydantic models
│   ├── data/                # Data pipeline
│   │   ├── dataset.py       # PyTorch datasets
│   │   ├── download.py      # Dataset downloaders
│   │   ├── preprocessing.py # Frame preprocessing
│   │   └── transforms.py    # Video augmentations
│   ├── features/            # Feature extraction
│   │   ├── optical_flow.py  # Farnebäck / TV-L1
│   │   ├── pose_estimation.py # MediaPipe Pose
│   │   └── descriptors.py   # HOG / Motion histograms
│   ├── inference/           # Inference engine
│   │   ├── engine.py        # Model inference
│   │   └── stream.py        # RTSP stream processing
│   ├── models/              # Neural network architectures
│   │   ├── cnn_lstm.py      # CNN + LSTM
│   │   ├── resnet3d.py      # 3D CNN (R3D, R2+1D)
│   │   ├── transformer.py   # Video Transformer
│   │   ├── backbones.py     # Pretrained backbone loader
│   │   └── registry.py      # Model factory
│   ├── training/            # Training pipeline
│   │   ├── trainer.py       # Training engine
│   │   ├── evaluator.py     # Evaluation & reports
│   │   ├── callbacks.py     # Checkpoint, early stopping
│   │   └── optimizer.py     # Optimizer & LR scheduler factory
│   └── utils/               # Utilities
│       ├── device.py        # GPU management
│       ├── logging.py       # Structured logging
│       ├── metrics.py       # Accuracy, F1, confusion matrix
│       └── video.py         # Video I/O utilities
├── config/                  # Configuration
│   ├── settings.py          # Pydantic settings
│   └── constants.py         # Action classes & constants
├── dashboard/               # Web evaluation dashboard
│   ├── index.html
│   ├── css/dashboard.css
│   └── js/
├── scripts/                 # CLI scripts
│   ├── train.py
│   ├── infer.py
│   ├── evaluate.py
│   └── download_datasets.py
├── tests/                   # Test suite
├── Dockerfile               # CUDA-enabled container
├── docker-compose.yml       # Full stack (API + DB + MLflow)
├── requirements.txt         # Pinned dependencies
└── pyproject.toml           # PEP 621 project metadata
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/your-org/actionsense.git
cd actionsense

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Environment Setup

```bash
copy .env.example .env
# Edit .env with your configuration (JWT secret, DB URL, etc.)
```

### 3. Download Dataset

```bash
python scripts/download_datasets.py --dataset ucf101
```

### 4. Train a Model

```bash
# CNN + LSTM (fastest to train)
python scripts/train.py --model cnn_lstm --dataset ucf101 --epochs 50

# 3D ResNet (higher accuracy)
python scripts/train.py --model resnet3d --epochs 30

# Video Transformer (state-of-the-art)
python scripts/train.py --model video_transformer --epochs 50 --lr 0.0001
```

### 5. Evaluate

```bash
python scripts/evaluate.py --checkpoint data/checkpoints/best_model.pth --arch cnn_lstm
```

### 6. Run Inference

```bash
# Single video
python scripts/infer.py --video path/to/video.mp4

# Start the API server
python -m actionsense.api.main
# → API: http://localhost:8000/docs
# → Dashboard: http://localhost:8000/dashboard
```

---

## 🐳 Docker Deployment

```bash
# Build and start all services
docker-compose up -d

# Services:
# → API:    http://localhost:8000
# → MLflow: http://localhost:5000
# → DB:     localhost:5432
```

---

## 🌐 REST API

### Authentication

```bash
# Get JWT token
curl -X POST http://localhost:8000/api/v1/auth/token \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "actionsense_admin"}'
```

### Predict Action

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -F "file=@video.mp4"
```

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/health` | System health check |
| `POST` | `/api/v1/auth/token` | Generate JWT token |
| `POST` | `/api/v1/predict` | Classify video action |
| `POST` | `/api/v1/predict/batch` | Batch classification |
| `POST` | `/api/v1/stream/start` | Start stream inference |
| `DELETE` | `/api/v1/stream/{id}` | Stop stream |
| `GET` | `/api/v1/models` | List available models |
| `POST` | `/api/v1/models/train` | Start training job |
| `GET` | `/api/v1/models/{id}/metrics` | Get model metrics |

Full interactive docs at **`/docs`** (Swagger) or **`/redoc`** (ReDoc).

---

## 📊 Model Architectures

### CNN + LSTM
Two-stream architecture: pretrained CNN backbone extracts spatial features per-frame, bidirectional LSTM models temporal dynamics, attention-weighted temporal pooling.

### ResNet3D / R(2+1)D
3D convolutional networks operating on spatiotemporal video volumes. R(2+1)D decomposes 3×3×3 convolutions into spatial + temporal for better efficiency.

### Video Transformer
TimeSformer-inspired architecture with 3D patch embedding, divided space-time attention, stochastic depth, and learned position embeddings.

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test suite
pytest tests/test_models.py -v
pytest tests/test_api.py -v
```

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.
