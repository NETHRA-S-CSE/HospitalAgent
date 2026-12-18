"""Pydantic v2 schemas for Stage 5 OR-Tools optimization request and proposal responses."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.approvals import ApprovalActionRead
from intelligence.optimization.schemas import (
    ConstraintViolation,
    EmergencyResourceRequest,
    EquipmentRequest,
    OptimizationDomain,
    OptimizationResult,
    PatientAllocationRequest,
    StaffShiftRequirement,
)


class OptimizationRunRequest(BaseModel):
    """Caller request to run Member 2 constrained OR-Tools optimization."""

    model_config = ConfigDict(extra="forbid")

    operation_type: OptimizationDomain = "bed"
    bed_requests: list[PatientAllocationRequest] = Field(default_factory=list)
    staff_shifts: list[StaffShiftRequirement] = Field(default_factory=list)
    equipment_requests: list[EquipmentRequest] = Field(default_factory=list)
    emergency_requests: list[EmergencyResourceRequest] = Field(default_factory=list)
    fulfillment_mode: Literal["strict", "partial"] = "strict"
    allow_synthetic_demo_policy: bool = False
    approved_policy: dict[str, Any] | None = None
    allow_cross_department_bed_transfer: bool = False
    allow_staff_cross_dept_reassignment: bool = False
    allow_equipment_transfers: bool = True
    persist_approval_proposal: bool = True
    requested_by_agent: str = Field(default="optimization_service", min_length=1, max_length=64)
    snapshot_timestamp: datetime | None = None
    reference_time: datetime | None = None
    strict_extensions: bool = False


class OptimizationRunResponse(BaseModel):
    """Structured response wrapping Member 2's non-executable OptimizationResult."""

    optimization_result: OptimizationResult
    policy_source: Literal["synthetic_test_policy", "caller_approved_policy"]
    is_demo_only: bool
    clinically_approved: bool
    validation_passed: bool
    validation_violations: list[ConstraintViolation] = Field(default_factory=list)
    approval_action: ApprovalActionRead | None = None
    executed: Literal[False] = False
    requires_human_approval: Literal[True] = True
    synthetic_only: Literal[True] = True
    is_clinically_validated: Literal[False] = False

