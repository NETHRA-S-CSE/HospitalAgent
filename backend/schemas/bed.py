"""Pydantic v2 schemas for HospitalAgent beds (provisional)."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.department import DepartmentSummary

BedStatus = Literal["available", "occupied", "reserved", "maintenance"]


class BedBase(BaseModel):
    """Shared fields for hospital bed payloads."""

    bed_number: str = Field(..., min_length=1, max_length=32)
    department_id: int = Field(..., gt=0)
    ward_type: str = Field(default="general", min_length=1, max_length=64)
    status: BedStatus = "available"
    is_critical: bool = False


class BedCreate(BedBase):
    """Schema for creating a bed record."""


class BedUpdate(BaseModel):
    """Schema for partially updating a bed record."""

    department_id: int | None = Field(default=None, gt=0)
    ward_type: str | None = Field(default=None, min_length=1, max_length=64)
    status: BedStatus | None = None
    is_critical: bool | None = None


class BedRead(BaseModel):
    """Response schema for a hospital bed."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    bed_number: str
    department_id: int
    ward_type: str
    status: str
    is_critical: bool
    updated_at: datetime
    department: DepartmentSummary | None = None
