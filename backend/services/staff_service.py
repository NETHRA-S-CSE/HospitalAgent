"""Service layer for hospital staff queries."""

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from backend.database.models import StaffMember
from backend.services.common import apply_department_code_filter, get_record_by_id


def list_staff(
    db: Session,
    *,
    department_code: str | None = None,
    role: str | None = None,
    availability_status: str | None = None,
    shift: str | None = None,
) -> list[StaffMember]:
    """Return staff members ordered by employee_code, with optional filters."""
    stmt = (
        select(StaffMember)
        .options(joinedload(StaffMember.department))
        .order_by(StaffMember.employee_code.asc())
    )
    stmt = apply_department_code_filter(stmt, StaffMember, department_code)
    if role:
        stmt = stmt.where(StaffMember.role == role.strip().lower())
    if availability_status:
        stmt = stmt.where(
            StaffMember.availability_status == availability_status.strip().lower()
        )
    if shift:
        stmt = stmt.where(StaffMember.shift == shift.strip().lower())
    return list(db.scalars(stmt).all())


def get_staff_by_id(db: Session, staff_id: int) -> StaffMember | None:
    """Return a single staff member by ID or None if not found."""
    return get_record_by_id(db, StaffMember, staff_id, load_department=True)
