"""Unit tests for the HospitalAgent FastAPI entry point."""

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_root_returns_200() -> None:
    """Verify the root endpoint responds with HTTP 200 OK."""
    response = client.get("/")
    assert response.status_code == 200


def test_root_returns_expected_json() -> None:
    """Verify the root endpoint returns the expected welcome payload."""
    response = client.get("/")
    assert response.json() == {
        "message": "Welcome to HospitalAgent API",
        "status": "running",
    }


def test_health_returns_200() -> None:
    """Verify the health endpoint responds with HTTP 200 OK."""
    response = client.get("/health")
    assert response.status_code == 200


def test_health_returns_expected_json() -> None:
    """Verify the health endpoint returns healthy status and application name."""
    response = client.get("/health")
    assert response.json() == {
        "status": "healthy",
        "application": "HospitalAgent API",
    }


def test_cors_allows_local_vite_origin() -> None:
    """Verify FastAPI allows requests from the local Vite dev server origin."""
    response = client.options(
        "/api/v1/overview",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"
