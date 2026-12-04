"""Minimal FastAPI entry point for HospitalAgent."""

from fastapi import FastAPI

from backend.config import settings

app = FastAPI(
    title=settings.app_name,
    description=settings.app_description,
    version=settings.app_version,
)


@app.get("/")
def read_root() -> dict[str, str]:
    """Return a welcome message and running status."""
    return {
        "message": "Welcome to HospitalAgent API",
        "status": "running",
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status and application name."""
    return {
        "status": "healthy",
        "application": settings.app_name,
    }

