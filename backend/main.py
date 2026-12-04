"""FastAPI entry point for HospitalAgent."""

from fastapi import FastAPI

from backend.config import settings
from backend.routes import (
    beds_router,
    equipment_router,
    inventory_router,
    overview_router,
    staff_router,
)

app = FastAPI(
    title=settings.app_name,
    description=settings.app_description,
    version=settings.app_version,
)

app.include_router(overview_router)
app.include_router(beds_router)
app.include_router(staff_router)
app.include_router(inventory_router)
app.include_router(equipment_router)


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

