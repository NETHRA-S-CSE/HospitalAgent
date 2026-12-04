"""Pydantic v2 schemas for HospitalAgent medical inventory (provisional)."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, computed_field


class InventoryBase(BaseModel):
    """Shared fields for medical inventory payloads."""

    sku: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=160)
    category: str = Field(..., min_length=1, max_length=64)
    quantity: int = Field(default=0, ge=0)
    reorder_threshold: int = Field(default=10, ge=0)
    unit: str = Field(default="units", min_length=1, max_length=32)


class InventoryCreate(InventoryBase):
    """Schema for creating an inventory item."""


class InventoryUpdate(BaseModel):
    """Schema for partially updating an inventory item."""

    name: str | None = Field(default=None, min_length=1, max_length=160)
    category: str | None = Field(default=None, min_length=1, max_length=64)
    quantity: int | None = Field(default=None, ge=0)
    reorder_threshold: int | None = Field(default=None, ge=0)
    unit: str | None = Field(default=None, min_length=1, max_length=32)


class InventoryRead(BaseModel):
    """Response schema for a medical inventory item."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    sku: str
    name: str
    category: str
    quantity: int
    reorder_threshold: int
    unit: str
    updated_at: datetime

    @computed_field
    @property
    def is_low_stock(self) -> bool:
        """Indicate whether current stock is at or below the reorder threshold."""
        return self.quantity <= self.reorder_threshold
