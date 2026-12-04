"""Pydantic v2 schemas for HospitalAgent staff members (provisional)."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.department import DepartmentSummary

StaffShift = Literal["day", "evening", "night"]
StaffAvailabilityStatus = Literal["available", "on_duty", "busy", "off_duty", "on_leave"]


class StaffBase(BaseModel):
    """Shared fields for hospital staff payloads."""

    employee_code: str = Field(..., min_length=1, max_length=32)
    full_name: str = Field(..., min_length=1, max_length=120)
    role: str = Field(..., min_length=1, max_length=64)
    department_id: int = Field(..., gt=0)
    shift: StaffShift = "day"
    availability_status: StaffAvailabilityStatus = "available"
    workload_score: float = Field(default=0.0, ge=0.0, le=100.0)


class StaffCreate(StaffBase):
    """Schema for creating a staff member record."""


class StaffUpdate(BaseModel):
    """Schema for partially updating a staff member record."""

    full_name: str | None = Field(default=None, min_length=1, max_length=120)
    role: str | None = Field(default=None, min_length=1, max_length=64)
    department_id: int | None = Field(default=None, gt=0)
    shift: StaffShift | None = None
    availability_status: StaffAvailabilityStatus | None = None
    workload_score: float | None = Field(default=None, ge=0.0, le=100.0)


class StaffRead(BaseModel):
    """Response schema for a staff member."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    employee_code: str
    full_name: str
    role: str
    department_id: int
    shift: str
    availability_status: str
    workload_score: float
    updated_at: datetime
    department: DepartmentSummary | None = None
