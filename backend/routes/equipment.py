"""Provisional REST routes for HospitalAgent equipment resources."""

from fastapi import APIRouter, Depends, HTTPException, Query, status as http_status
from sqlalchemy.orm import Session

from backend.auth.dependencies import ALLOWED_ROLES, AuthenticatedUser, require_roles
from backend.database.connection import get_db
from backend.schemas.equipment import EquipmentRead, EquipmentStatus
from backend.services.equipment_service import get_equipment_by_id, list_equipment

router = APIRouter(prefix="/api/v1/equipment", tags=["Equipment (Provisional)"])


@router.get("", response_model=list[EquipmentRead])
def read_equipment(
    department_code: str | None = Query(default=None, description="Filter by department code"),
    status: EquipmentStatus | None = Query(default=None, description="Filter by equipment status"),
    _current_user: AuthenticatedUser = Depends(require_roles(*ALLOWED_ROLES)),
    db: Session = Depends(get_db),
) -> list[EquipmentRead]:
    """List hospital equipment items with optional filtering."""
    return list_equipment(db, department_code=department_code, status=status)


@router.get("/{equipment_id}", response_model=EquipmentRead)
def read_equipment_detail(
    equipment_id: int,
    _current_user: AuthenticatedUser = Depends(require_roles(*ALLOWED_ROLES)),
    db: Session = Depends(get_db),
) -> EquipmentRead:
    """Return details for a single equipment item by ID."""
    item = get_equipment_by_id(db, equipment_id)
    if item is None:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND,
            detail=f"Equipment item with id {equipment_id} was not found.",
        )
    return item
