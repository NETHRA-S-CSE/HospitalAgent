"""Service layer for hospital equipment queries."""

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from backend.database.models import EquipmentItem
from backend.services.common import apply_department_code_filter, get_record_by_id


def list_equipment(
    db: Session,
    *,
    department_code: str | None = None,
    status: str | None = None,
) -> list[EquipmentItem]:
    """Return equipment items ordered by asset_tag, with optional filters."""
    stmt = (
        select(EquipmentItem)
        .options(joinedload(EquipmentItem.department))
        .order_by(EquipmentItem.asset_tag.asc())
    )
    stmt = apply_department_code_filter(stmt, EquipmentItem, department_code)
    if status:
        stmt = stmt.where(EquipmentItem.status == status.strip().lower())
    return list(db.scalars(stmt).all())


def get_equipment_by_id(db: Session, equipment_id: int) -> EquipmentItem | None:
    """Return a single equipment item by ID or None if not found."""
    return get_record_by_id(db, EquipmentItem, equipment_id, load_department=True)
