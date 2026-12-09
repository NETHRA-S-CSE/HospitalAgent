"""Provisional REST routes for HospitalAgent bed resources."""

from fastapi import APIRouter, Depends, HTTPException, Query, status as http_status
from sqlalchemy.orm import Session

from backend.auth.dependencies import ALLOWED_ROLES, AuthenticatedUser, require_roles
from backend.database.connection import get_db
from backend.schemas.bed import BedRead, BedStatus
from backend.services.bed_service import get_bed_by_id, list_beds

router = APIRouter(prefix="/api/v1/beds", tags=["Beds (Provisional)"])


@router.get("", response_model=list[BedRead])
def read_beds(
    department_code: str | None = Query(default=None, description="Filter by department code (e.g., ICU, ER)"),
    status: BedStatus | None = Query(default=None, description="Filter by bed status"),
    ward_type: str | None = Query(default=None, description="Filter by ward type"),
    is_critical: bool | None = Query(default=None, description="Filter critical care beds"),
    _current_user: AuthenticatedUser = Depends(require_roles(*ALLOWED_ROLES)),
    db: Session = Depends(get_db),
) -> list[BedRead]:
    """List hospital beds with optional filtering."""
    return list_beds(
        db,
        department_code=department_code,
        status=status,
        ward_type=ward_type,
        is_critical=is_critical,
    )


@router.get("/{bed_id}", response_model=BedRead)
def read_bed_detail(
    bed_id: int,
    _current_user: AuthenticatedUser = Depends(require_roles(*ALLOWED_ROLES)),
    db: Session = Depends(get_db),
) -> BedRead:
    """Return details for a single bed by ID."""
    bed = get_bed_by_id(db, bed_id)
    if bed is None:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND,
            detail=f"Bed with id {bed_id} was not found.",
        )
    return bed
