"""FastAPI router exports for HospitalAgent."""

from backend.routes.agents import router as agents_router
from backend.routes.approvals import router as approvals_router
from backend.routes.auth import router as auth_router
from backend.routes.beds import router as beds_router
from backend.routes.equipment import router as equipment_router
from backend.routes.forecasts import router as forecasts_router
from backend.routes.inventory import router as inventory_router
from backend.routes.optimization import router as optimization_router
from backend.routes.overview import router as overview_router
from backend.routes.simulations import router as simulations_router
from backend.routes.staff import router as staff_router
from backend.routes.ws import router as ws_router

__all__ = [
    "agents_router",
    "approvals_router",
    "auth_router",
    "beds_router",
    "equipment_router",
    "forecasts_router",
    "inventory_router",
    "optimization_router",
    "overview_router",
    "simulations_router",
    "staff_router",
    "ws_router",
]
