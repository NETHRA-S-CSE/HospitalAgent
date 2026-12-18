"""FastAPI entry point for HospitalAgent."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.routes import (
    agents_router,
    approvals_router,
    auth_router,
    beds_router,
    equipment_router,
    forecasts_router,
    inventory_router,
    optimization_router,
    overview_router,
    simulations_router,
    staff_router,
    ws_router,
)

app = FastAPI(
    title=settings.app_name,
    description=settings.app_description,
    version=settings.app_version,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(overview_router)
app.include_router(beds_router)
app.include_router(staff_router)
app.include_router(inventory_router)
app.include_router(equipment_router)
app.include_router(forecasts_router)
app.include_router(optimization_router)
app.include_router(agents_router)
app.include_router(simulations_router)
app.include_router(approvals_router)
app.include_router(ws_router)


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

