"""Service layer for hospital bed queries."""

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from backend.database.models import Bed
from backend.services.common import apply_department_code_filter, get_record_by_id


def list_beds(
    db: Session,
    *,
    department_code: str | None = None,
    status: str | None = None,
    ward_type: str | None = None,
    is_critical: bool | None = None,
) -> list[Bed]:
    """Return beds ordered by bed_number, optionally filtered by attributes."""
    stmt = select(Bed).options(joinedload(Bed.department)).order_by(Bed.bed_number.asc())
    stmt = apply_department_code_filter(stmt, Bed, department_code)
    if status:
        stmt = stmt.where(Bed.status == status.strip().lower())
    if ward_type:
        stmt = stmt.where(Bed.ward_type == ward_type.strip().lower())
    if is_critical is not None:
        stmt = stmt.where(Bed.is_critical == is_critical)
    return list(db.scalars(stmt).all())


def get_bed_by_id(db: Session, bed_id: int) -> Bed | None:
    """Return a single bed by ID or None if not found."""
    return get_record_by_id(db, Bed, bed_id, load_department=True)
