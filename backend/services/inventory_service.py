"""Service layer for medical inventory queries."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database.models import InventoryItem
from backend.services.common import get_record_by_id


def list_inventory(
    db: Session,
    *,
    category: str | None = None,
    low_stock_only: bool = False,
) -> list[InventoryItem]:
    """Return inventory items ordered by SKU, with optional category or low-stock filter."""
    stmt = select(InventoryItem).order_by(InventoryItem.sku.asc())
    if category:
        stmt = stmt.where(InventoryItem.category == category.strip().lower())
    if low_stock_only:
        stmt = stmt.where(InventoryItem.quantity <= InventoryItem.reorder_threshold)
    return list(db.scalars(stmt).all())


def get_inventory_item_by_id(db: Session, item_id: int) -> InventoryItem | None:
    """Return a single inventory item by ID or None if not found."""
    return get_record_by_id(db, InventoryItem, item_id)
