"""Pydantic v2 schemas for HospitalAgent departments (provisional)."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DepartmentBase(BaseModel):
    """Shared fields for hospital department payloads."""

    code: str = Field(..., min_length=1, max_length=32)
    name: str = Field(..., min_length=1, max_length=120)
    floor: str | None = Field(default=None, max_length=32)


class DepartmentCreate(DepartmentBase):
    """Schema for creating a hospital department."""


class DepartmentUpdate(BaseModel):
    """Schema for partially updating a hospital department."""

    name: str | None = Field(default=None, min_length=1, max_length=120)
    floor: str | None = Field(default=None, max_length=32)


class DepartmentSummary(BaseModel):
    """Lightweight department summary nested inside resource responses."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    code: str
    name: str
    floor: str | None = None


class DepartmentRead(DepartmentBase):
    """Response schema for a hospital department."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
