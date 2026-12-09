"""Provisional REST routes for HospitalAgent staff resources."""

from fastapi import APIRouter, Depends, HTTPException, Query, status as http_status
from sqlalchemy.orm import Session

from backend.auth.dependencies import ALLOWED_ROLES, AuthenticatedUser, require_roles
from backend.database.connection import get_db
from backend.schemas.staff import StaffAvailabilityStatus, StaffRead, StaffShift
from backend.services.staff_service import get_staff_by_id, list_staff

router = APIRouter(prefix="/api/v1/staff", tags=["Staff (Provisional)"])


@router.get("", response_model=list[StaffRead])
def read_staff(
    department_code: str | None = Query(default=None, description="Filter by department code"),
    role: str | None = Query(default=None, description="Filter by staff role (e.g., doctor, nurse, support)"),
    availability_status: StaffAvailabilityStatus | None = Query(
        default=None, description="Filter by availability status"
    ),
    shift: StaffShift | None = Query(default=None, description="Filter by shift"),
    _current_user: AuthenticatedUser = Depends(require_roles(*ALLOWED_ROLES)),
    db: Session = Depends(get_db),
) -> list[StaffRead]:
    """List hospital staff members with optional filtering."""
    return list_staff(
        db,
        department_code=department_code,
        role=role,
        availability_status=availability_status,
        shift=shift,
    )


@router.get("/{staff_id}", response_model=StaffRead)
def read_staff_detail(
    staff_id: int,
    _current_user: AuthenticatedUser = Depends(require_roles(*ALLOWED_ROLES)),
    db: Session = Depends(get_db),
) -> StaffRead:
    """Return details for a single staff member by ID."""
    staff_member = get_staff_by_id(db, staff_id)
    if staff_member is None:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND,
            detail=f"Staff member with id {staff_id} was not found.",
        )
    return staff_member
