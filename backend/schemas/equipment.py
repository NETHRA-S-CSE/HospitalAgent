"""Pydantic v2 schemas for HospitalAgent equipment (provisional)."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.department import DepartmentSummary

EquipmentStatus = Literal["available", "in_use", "maintenance", "reserved"]


class EquipmentBase(BaseModel):
    """Shared fields for hospital equipment payloads."""

    asset_tag: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=160)
    department_id: int | None = Field(default=None, gt=0)
    status: EquipmentStatus = "available"
    utilization_pct: float = Field(default=0.0, ge=0.0, le=100.0)


class EquipmentCreate(EquipmentBase):
    """Schema for creating an equipment record."""


class EquipmentUpdate(BaseModel):
    """Schema for partially updating an equipment record."""

    name: str | None = Field(default=None, min_length=1, max_length=160)
    department_id: int | None = Field(default=None, gt=0)
    status: EquipmentStatus | None = None
    utilization_pct: float | None = Field(default=None, ge=0.0, le=100.0)


class EquipmentRead(BaseModel):
    """Response schema for a hospital equipment item."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    asset_tag: str
    name: str
    department_id: int | None = None
    status: str
    utilization_pct: float
    updated_at: datetime
    department: DepartmentSummary | None = None
