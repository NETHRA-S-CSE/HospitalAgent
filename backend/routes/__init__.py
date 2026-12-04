"""FastAPI router exports for HospitalAgent."""

from backend.routes.beds import router as beds_router
from backend.routes.equipment import router as equipment_router
from backend.routes.inventory import router as inventory_router
from backend.routes.overview import router as overview_router
from backend.routes.staff import router as staff_router

__all__ = [
    "beds_router",
    "equipment_router",
    "inventory_router",
    "overview_router",
    "staff_router",
]
