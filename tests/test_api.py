"""Tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient

from actionsense.api.main import app


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


@pytest.fixture
def auth_headers(client):
    """Get authenticated headers."""
    response = client.post("/api/v1/auth/token", json={
        "username": "admin",
        "password": "actionsense_admin",
    })
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


class TestHealthEndpoint:
    """Test health check endpoint."""

    def test_health_returns_200(self, client):
        response = client.get("/api/v1/health")
        assert response.status_code == 200

    def test_health_fields(self, client):
        data = client.get("/api/v1/health").json()
        assert "status" in data
        assert data["status"] == "healthy"
        assert "version" in data
        assert "gpu_available" in data


class TestAuthEndpoint:
    """Test authentication endpoints."""

    def test_login_success(self, client):
        response = client.post("/api/v1/auth/token", json={
            "username": "admin",
            "password": "actionsense_admin",
        })
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"

    def test_login_invalid(self, client):
        response = client.post("/api/v1/auth/token", json={
            "username": "bad",
            "password": "wrong",
        })
        assert response.status_code == 401

    def test_protected_without_token(self, client):
        response = client.get("/api/v1/models")
        assert response.status_code == 403


class TestModelsEndpoint:
    """Test model management endpoints."""

    def test_list_models(self, client, auth_headers):
        response = client.get("/api/v1/models", headers=auth_headers)
        assert response.status_code == 200
        data = response.json()
        assert "models" in data
        assert "total" in data
        assert data["total"] > 0

    def test_model_metrics_not_found(self, client, auth_headers):
        response = client.get("/api/v1/models/nonexistent/metrics", headers=auth_headers)
        assert response.status_code == 404


class TestRootEndpoint:
    """Test root endpoint."""

    def test_root(self, client):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "ActionSense API"
