"""Provisional REST routes for HospitalAgent medical inventory resources."""

from fastapi import APIRouter, Depends, HTTPException, Query, status as http_status
from sqlalchemy.orm import Session

from backend.auth.dependencies import ALLOWED_ROLES, AuthenticatedUser, require_roles
from backend.database.connection import get_db
from backend.schemas.inventory import InventoryRead
from backend.services.inventory_service import get_inventory_item_by_id, list_inventory

router = APIRouter(prefix="/api/v1/inventory", tags=["Inventory (Provisional)"])


@router.get("", response_model=list[InventoryRead])
def read_inventory(
    category: str | None = Query(default=None, description="Filter by supply category"),
    low_stock_only: bool = Query(
        default=False,
        description="Return only items at or below reorder threshold",
    ),
    _current_user: AuthenticatedUser = Depends(require_roles(*ALLOWED_ROLES)),
    db: Session = Depends(get_db),
) -> list[InventoryRead]:
    """List medical inventory items with optional category or low-stock filter."""
    return list_inventory(db, category=category, low_stock_only=low_stock_only)


@router.get("/{item_id}", response_model=InventoryRead)
def read_inventory_detail(
    item_id: int,
    _current_user: AuthenticatedUser = Depends(require_roles(*ALLOWED_ROLES)),
    db: Session = Depends(get_db),
) -> InventoryRead:
    """Return details for a single inventory item by ID."""
    item = get_inventory_item_by_id(db, item_id)
    if item is None:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND,
            detail=f"Inventory item with id {item_id} was not found.",
        )
    return item
