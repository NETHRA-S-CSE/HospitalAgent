"""Provisional internal computational Pydantic schemas for OR-Tools optimization.

These models define internal computational contracts for Member 2 optimization
modules (``intelligence/optimization/``). They align with provisional Member 3 ORM
identifiers and Member 1 agent payload expectations while remaining strictly distinct
from finalized shared API/database contracts (``contracts/api_contracts.json`` and
``contracts/data_schema.json`` remain pending team sign-off).

All optimization outputs represent hypothetical, non-executable allocation proposals
requiring authorized human approval and live backend constraint revalidation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _new_opt_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex[:12]}"


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Timestamps must be timezone-aware (UTC).")
    return dt.astimezone(timezone.utc)


def _norm_upper(val: str) -> str:
    cleaned = val.strip().upper()
    if not cleaned:
        raise ValueError("Identifier cannot be blank.")
    return cleaned


def _norm_lower(val: str) -> str:
    cleaned = val.strip().lower()
    if not cleaned:
        raise ValueError("Value cannot be blank.")
    return cleaned


SolverStatus = Literal[
    "OPTIMAL",
    "FEASIBLE",
    "INFEASIBLE",
    "MODEL_INVALID",
    "UNKNOWN",
]

FulfillmentStatus = Literal[
    "COMPLETE",
    "PARTIAL",
    "NONE",
    "INFEASIBLE",
    "MISSING_POLICY",
    "INVALID_INPUT",
    "SOLVER_TIMEOUT",
    "MODEL_INVALID",
]

OptimizationDomain = Literal[
    "bed",
    "staff",
    "equipment",
    "emergency",
    "multi_resource",
]


class OptimizationError(ValueError):
    """Base error for optimization validation and policy failures."""


class InvalidOptimizationInputError(OptimizationError):
    """Raised when caller-supplied operational snapshot or requests are malformed."""


class MissingOptimizationPolicyError(OptimizationError):
    """Raised when required operational policy configuration is absent."""


class StaleSnapshotError(OptimizationError):
    """Raised when a resource snapshot is stale relative to operational reference time."""


class TimeInterval(BaseModel):
    """UTC half-open/closed operational booking or maintenance window."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    start_time: datetime
    end_time: datetime
    reason: str = ""

    @field_validator("start_time", "end_time")
    @classmethod
    def _validate_tz(cls, v: datetime) -> datetime:
        return _ensure_utc(v)

    @model_validator(mode="after")
    def _validate_order(self) -> "TimeInterval":
        if self.end_time <= self.start_time:
            raise ValueError("end_time must be strictly after start_time.")
        return self


class DepartmentInfo(BaseModel):
    """Department operational metadata matching Member 3 ``departments``."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: int | None = None
    code: str = Field(min_length=1, max_length=32)
    name: str = ""
    floor: str | None = None
    ward_type: str = "general"
    bed_capacity: int = Field(ge=0)

    @field_validator("code")
    @classmethod
    def _clean_code(cls, v: str) -> str:
        return _norm_upper(v)

    @field_validator("ward_type")
    @classmethod
    def _clean_ward(cls, v: str) -> str:
        return _norm_lower(v)


class BedResource(BaseModel):
    """Operational bed resource matching ``beds`` table conventions."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: int | None = None
    bed_number: str = Field(min_length=1, max_length=32)
    department_id: int | None = None
    department_code: str = Field(min_length=1, max_length=32)
    ward_type: str = "general"
    status: Literal["available", "occupied", "reserved", "maintenance"] = "available"
    is_critical: bool = False
    reserved_for_request_id: str | None = None
    locked_for_request_id: str | None = None
    confirmed_available_from: datetime | None = None
    existing_bookings: list[TimeInterval] = Field(default_factory=list)
    updated_at: datetime | None = None

    @field_validator("bed_number")
    @classmethod
    def _clean_bed(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("bed_number cannot be blank.")
        return cleaned

    @field_validator("department_code")
    @classmethod
    def _clean_dept(cls, v: str) -> str:
        return _norm_upper(v)

    @field_validator("ward_type")
    @classmethod
    def _clean_ward(cls, v: str) -> str:
        return _norm_lower(v)

    @field_validator("confirmed_available_from", "updated_at")
    @classmethod
    def _clean_dt(cls, v: datetime | None) -> datetime | None:
        return _ensure_utc(v) if v is not None else None


class PatientAllocationRequest(BaseModel):
    """Pending eligible patient bed allocation request."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    request_id: str = Field(min_length=1, max_length=64)
    patient_id: str = Field(min_length=1, max_length=64)
    department_code: str = Field(min_length=1, max_length=32)
    required_ward_types: list[str] = Field(default_factory=list)
    requires_critical: bool = False
    priority_level: Literal["critical", "urgent", "standard", "scheduled"] = "standard"
    external_priority_weight: int | None = Field(default=None, ge=1)
    start_time: datetime
    end_time: datetime
    waiting_time_mins: float = Field(default=0.0, ge=0.0)
    locked_bed_number: str | None = None
    allowed_transfer_departments: list[str] = Field(default_factory=list)
    is_authorized_for_reserved_bed: bool = False

    @field_validator("department_code")
    @classmethod
    def _clean_dept(cls, v: str) -> str:
        return _norm_upper(v)

    @field_validator("required_ward_types")
    @classmethod
    def _clean_wards(cls, vals: list[str]) -> list[str]:
        return [_norm_lower(v) for v in vals]

    @field_validator("allowed_transfer_departments")
    @classmethod
    def _clean_transfers(cls, vals: list[str]) -> list[str]:
        return [_norm_upper(v) for v in vals]

    @field_validator("start_time", "end_time")
    @classmethod
    def _clean_dt(cls, v: datetime) -> datetime:
        return _ensure_utc(v)

    @model_validator(mode="after")
    def _check_times(self) -> "PatientAllocationRequest":
        if self.end_time <= self.start_time:
            raise ValueError("Request end_time must be strictly after start_time.")
        return self


class StaffResource(BaseModel):
    """Staff member operational record matching ``staff_members.csv`` conventions."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: int | None = None
    employee_code: str = Field(min_length=1, max_length=32)
    full_name: str = ""
    role: Literal["doctor", "nurse", "support"]
    department_id: int | None = None
    department_code: str = Field(min_length=1, max_length=32)
    home_shift: Literal["day", "evening", "night"] = "day"
    availability_status: Literal[
        "available", "on_duty", "busy", "off_duty", "on_leave"
    ] = "available"
    confirmed_available: bool = False
    confirmed_available_intervals: list[TimeInterval] = Field(default_factory=list)
    is_on_leave_or_absent: bool = False
    qualifications: list[str] = Field(default_factory=list)
    hours_worked_week_to_date: float = Field(default=0.0, ge=0.0)
    committed_hours_outside_horizon: float = Field(default=0.0, ge=0.0)
    max_weekly_hours: float | None = Field(default=None, ge=0.0)
    last_shift_end_utc: datetime | None = None
    existing_shift_intervals: list[TimeInterval] = Field(default_factory=list)
    workload_score: float = Field(default=0.0, ge=0.0, le=100.0)
    allowed_departments: list[str] = Field(default_factory=list)

    @field_validator("department_code")
    @classmethod
    def _clean_dept(cls, v: str) -> str:
        return _norm_upper(v)

    @field_validator("qualifications")
    @classmethod
    def _clean_quals(cls, vals: list[str]) -> list[str]:
        return [_norm_lower(v) for v in vals]

    @field_validator("allowed_departments")
    @classmethod
    def _clean_depts(cls, vals: list[str]) -> list[str]:
        return [_norm_upper(v) for v in vals]

    @field_validator("last_shift_end_utc")
    @classmethod
    def _clean_dt(cls, v: datetime | None) -> datetime | None:
        return _ensure_utc(v) if v is not None else None


class StaffShiftRequirement(BaseModel):
    """Required staffing slot / shift coverage demand."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    shift_id: str = Field(min_length=1, max_length=64)
    department_code: str = Field(min_length=1, max_length=32)
    role: Literal["doctor", "nurse", "support"]
    shift_category: Literal["day", "evening", "night"] = "day"
    start_time: datetime
    end_time: datetime
    required_count: int = Field(ge=1)
    required_qualifications: list[str] = Field(default_factory=list)
    allow_cross_dept_reassignment: bool = True
    locked_employee_codes: list[str] = Field(default_factory=list)
    external_priority_weight: int | None = Field(default=None, ge=1)

    @field_validator("department_code")
    @classmethod
    def _clean_dept(cls, v: str) -> str:
        return _norm_upper(v)

    @field_validator("required_qualifications")
    @classmethod
    def _clean_quals(cls, vals: list[str]) -> list[str]:
        return [_norm_lower(v) for v in vals]

    @field_validator("start_time", "end_time")
    @classmethod
    def _clean_dt(cls, v: datetime) -> datetime:
        return _ensure_utc(v)

    @model_validator(mode="after")
    def _check_times(self) -> "StaffShiftRequirement":
        if self.end_time <= self.start_time:
            raise ValueError("Shift end_time must be strictly after start_time.")
        return self

    @property
    def duration_hours(self) -> float:
        return (self.end_time - self.start_time).total_seconds() / 3600.0


class StaffAssignmentRequest(BaseModel):
    """Explicit 1-to-1 staff assignment request (optional alternative wrapper)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    request_id: str = Field(min_length=1, max_length=64)
    shift_id: str = Field(min_length=1, max_length=64)
    department_code: str = Field(min_length=1, max_length=32)
    role: Literal["doctor", "nurse", "support"]
    shift_category: Literal["day", "evening", "night"] = "day"
    start_time: datetime
    end_time: datetime
    required_qualifications: list[str] = Field(default_factory=list)
    locked_employee_code: str | None = None
    external_priority_weight: int | None = Field(default=None, ge=1)

    @field_validator("department_code")
    @classmethod
    def _clean_dept(cls, v: str) -> str:
        return _norm_upper(v)

    @field_validator("start_time", "end_time")
    @classmethod
    def _clean_dt(cls, v: datetime) -> datetime:
        return _ensure_utc(v)

    def to_shift_requirement(self) -> StaffShiftRequirement:
        """Convert a unit assignment request into a StaffShiftRequirement."""
        return StaffShiftRequirement(
            shift_id=self.shift_id,
            department_code=self.department_code,
            role=self.role,
            shift_category=self.shift_category,
            start_time=self.start_time,
            end_time=self.end_time,
            required_count=1,
            required_qualifications=self.required_qualifications,
            locked_employee_codes=[self.locked_employee_code] if self.locked_employee_code else [],
            external_priority_weight=self.external_priority_weight,
        )


class EquipmentResource(BaseModel):
    """Equipment unit operational state matching ``equipment_items.csv``."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: int | None = None
    asset_tag: str = Field(min_length=1, max_length=64)
    name: str = ""
    equipment_type: str = Field(min_length=1, max_length=64)
    department_id: int | None = None
    department_code: str = Field(min_length=1, max_length=32)
    is_portable: bool = True
    status: Literal["available", "in_use", "maintenance", "reserved"] = "available"
    utilization_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    supporting_patient_id: str | None = None
    reserved_for_request_id: str | None = None
    locked_for_request_id: str | None = None
    maintenance_intervals: list[TimeInterval] = Field(default_factory=list)
    existing_bookings: list[TimeInterval] = Field(default_factory=list)
    transfer_setup_mins: int = Field(default=0, ge=0)
    allowed_transfer_departments: list[str] = Field(default_factory=list)
    updated_at: datetime | None = None

    @field_validator("equipment_type")
    @classmethod
    def _clean_type(cls, v: str) -> str:
        return _norm_lower(v)

    @field_validator("department_code")
    @classmethod
    def _clean_dept(cls, v: str) -> str:
        return _norm_upper(v)

    @field_validator("allowed_transfer_departments")
    @classmethod
    def _clean_depts(cls, vals: list[str]) -> list[str]:
        return [_norm_upper(v) for v in vals]

    @field_validator("updated_at")
    @classmethod
    def _clean_dt(cls, v: datetime | None) -> datetime | None:
        return _ensure_utc(v) if v is not None else None


class EquipmentRequest(BaseModel):
    """Pending equipment allocation request."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    request_id: str = Field(min_length=1, max_length=64)
    department_code: str = Field(min_length=1, max_length=32)
    equipment_type: str = Field(min_length=1, max_length=64)
    start_time: datetime
    end_time: datetime
    required_quantity: int = Field(default=1, ge=1)
    external_priority_weight: int | None = Field(default=None, ge=1)
    allow_transfer: bool = True
    max_transfer_time_mins: int | None = Field(default=None, ge=0)
    locked_asset_tags: list[str] = Field(default_factory=list)
    is_authorized_for_reserved: bool = False

    @field_validator("department_code")
    @classmethod
    def _clean_dept(cls, v: str) -> str:
        return _norm_upper(v)

    @field_validator("equipment_type")
    @classmethod
    def _clean_type(cls, v: str) -> str:
        return _norm_lower(v)

    @field_validator("start_time", "end_time")
    @classmethod
    def _clean_dt(cls, v: datetime) -> datetime:
        return _ensure_utc(v)

    @model_validator(mode="after")
    def _check_times(self) -> "EquipmentRequest":
        if self.end_time <= self.start_time:
            raise ValueError("Equipment request end_time must be strictly after start_time.")
        return self


class EmergencyResourceRequest(BaseModel):
    """Coordinated multi-resource bundle request for an emergency case."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    request_id: str = Field(min_length=1, max_length=64)
    patient_id: str = Field(min_length=1, max_length=64)
    department_code: str = Field(min_length=1, max_length=32)
    start_time: datetime
    end_time: datetime
    priority_level: Literal["critical", "urgent", "standard", "scheduled"] = "critical"
    external_priority_weight: int | None = Field(default=None, ge=1)
    requires_bed: bool = True
    required_ward_types: list[str] = Field(default_factory=list)
    requires_critical_bed: bool = False
    required_staff_roles: dict[Literal["doctor", "nurse", "support"], int] = Field(default_factory=dict)
    required_qualifications: list[str] = Field(default_factory=list)
    required_equipment_types: dict[str, int] = Field(default_factory=dict)
    allow_partial_bundle: bool = False
    allow_cross_dept_resources: bool = False

    @field_validator("department_code")
    @classmethod
    def _clean_dept(cls, v: str) -> str:
        return _norm_upper(v)

    @field_validator("required_ward_types", "required_qualifications")
    @classmethod
    def _clean_lower_list(cls, vals: list[str]) -> list[str]:
        return [_norm_lower(v) for v in vals]

    @field_validator("required_equipment_types")
    @classmethod
    def _clean_eq_dict(cls, val: dict[str, int]) -> dict[str, int]:
        cleaned: dict[str, int] = {}
        for k, qty in val.items():
            if qty < 1:
                raise ValueError("Required equipment quantity must be >= 1.")
            cleaned[_norm_lower(k)] = int(qty)
        return cleaned

    @field_validator("required_staff_roles")
    @classmethod
    def _clean_staff_dict(
        cls, val: dict[Literal["doctor", "nurse", "support"], int]
    ) -> dict[Literal["doctor", "nurse", "support"], int]:
        for k, qty in val.items():
            if qty < 1:
                raise ValueError(f"Required count for staff role '{k}' must be >= 1.")
        return val

    @field_validator("start_time", "end_time")
    @classmethod
    def _clean_dt(cls, v: datetime) -> datetime:
        return _ensure_utc(v)

    @model_validator(mode="after")
    def _check_bundle_non_empty(self) -> "EmergencyResourceRequest":
        if self.end_time <= self.start_time:
            raise ValueError("Emergency request end_time must be strictly after start_time.")
        if (
            not self.requires_bed
            and not self.required_staff_roles
            and not self.required_equipment_types
        ):
            raise ValueError("Emergency request must require at least one bed, staff role, or equipment type.")
        return self


class ForecastPlanningContext(BaseModel):
    """Optional validated summary from Member 2 forecasting modules (planning indicator only)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    bed_forecasts: list[dict[str, Any]] = Field(default_factory=list)
    admission_forecasts: list[dict[str, Any]] = Field(default_factory=list)
    staff_forecasts: list[dict[str, Any]] = Field(default_factory=list)
    inventory_forecasts: list[dict[str, Any]] = Field(default_factory=list)
    additional_bed_reserve_by_dept: dict[str, int] = Field(default_factory=dict)
    planning_notes: list[str] = Field(default_factory=list)

    @field_validator("additional_bed_reserve_by_dept")
    @classmethod
    def _clean_reserve(cls, val: dict[str, int]) -> dict[str, int]:
        return {_norm_upper(k): max(0, int(v)) for k, v in val.items()}


class OperationalResourceSnapshot(BaseModel):
    """Point-in-time hospital resource snapshot injected by caller/backend."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    snapshot_id: str = Field(default_factory=lambda: _new_opt_id("snap"))
    snapshot_timestamp: datetime
    snapshot_version: str = "provisional_v1"
    max_snapshot_staleness_mins: float = Field(default=60.0, gt=0.0)
    departments: list[DepartmentInfo] = Field(default_factory=list)
    beds: list[BedResource] = Field(default_factory=list)
    staff: list[StaffResource] = Field(default_factory=list)
    equipment: list[EquipmentResource] = Field(default_factory=list)
    existing_bed_commitments: dict[str, list[TimeInterval]] = Field(default_factory=dict)
    existing_staff_commitments: dict[str, list[TimeInterval]] = Field(default_factory=dict)
    existing_equipment_commitments: dict[str, list[TimeInterval]] = Field(default_factory=dict)
    forecast_context: ForecastPlanningContext | None = None

    @field_validator("snapshot_timestamp")
    @classmethod
    def _clean_ts(cls, v: datetime) -> datetime:
        return _ensure_utc(v)


class ObjectiveWeightsConfig(BaseModel):
    """Explicit integer-scaled weights used in Stage 2 after Stage 1 locks primary fulfillment."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    fulfillment_weight: int = Field(default=100_000, ge=1)
    partial_component_weight: int = Field(default=2_000, ge=1)
    transfer_penalty: int = Field(default=150, ge=0)
    waiting_time_penalty_per_min: int = Field(default=2, ge=0)
    waiting_time_reward_per_min: int | None = Field(default=None, ge=0)
    max_waiting_time_cap_mins: int = Field(default=1_000_000, ge=1, le=10_000_000)
    reserve_shortfall_penalty: int = Field(default=120, ge=0)
    workload_imbalance_penalty: int = Field(default=25, ge=0)
    overtime_penalty_per_hour: int = Field(default=80, ge=0)
    preserve_locked_bonus: int = Field(default=50, ge=0)

    @property
    def effective_wait_aging_weight(self) -> int:
        """Return positive integer reward weight per waiting minute for Stage 2 aging fairness."""
        return (
            int(self.waiting_time_reward_per_min)
            if self.waiting_time_reward_per_min is not None
            else int(self.waiting_time_penalty_per_min)
        )


class OptimizationPolicyConfig(BaseModel):
    """Explicit operational optimization policy (never silently inventing clinical rules)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    policy_version: str | None = "synthetic_policy_v0.1"
    policy_source: Literal["synthetic_test_policy", "caller_approved_policy", "unconfigured"] = (
        "synthetic_test_policy"
    )
    fulfillment_mode: Literal["strict", "partial"] = "strict"
    # Bed policies
    bed_compatibility_rules: dict[str, list[str]] | None = None
    critical_bed_policy_configured: bool = False
    allow_cross_department_bed_transfer: bool = False
    min_reserve_beds_by_dept: dict[str, int] = Field(default_factory=dict)
    # Staff policies
    staffing_requirements_configured: bool = False
    max_weekly_hours: float | None = Field(default=None, gt=0.0)
    min_rest_hours_between_shifts: float | None = Field(default=None, ge=0.0)
    allow_staff_cross_dept_reassignment: bool = False
    # Equipment policies
    equipment_policy_configured: bool = True
    allow_equipment_transfers: bool = True
    max_transfer_time_mins: int = Field(default=60, ge=0)
    min_reserve_equipment_by_type: dict[str, int] = Field(default_factory=dict)
    # Emergency policies
    emergency_policy_configured: bool = False
    # Request ordering for baseline & objective weights
    baseline_ordering_policy: Literal[
        "external_priority_then_wait_then_id",
        "fifo_arrival_order",
    ] = "external_priority_then_wait_then_id"
    objective_weights: ObjectiveWeightsConfig = Field(default_factory=ObjectiveWeightsConfig)
    # Solver execution settings
    solver_time_limit_seconds: float = Field(default=5.0, gt=0.0, le=60.0)
    solver_num_workers: int = Field(default=1, ge=1, le=8)
    random_seed: int = Field(default=42, ge=0)

    @field_validator("min_reserve_beds_by_dept")
    @classmethod
    def _clean_bed_res(cls, val: dict[str, int]) -> dict[str, int]:
        return {_norm_upper(k): max(0, int(v)) for k, v in val.items()}

    @field_validator("min_reserve_equipment_by_type")
    @classmethod
    def _clean_eq_res(cls, val: dict[str, int]) -> dict[str, int]:
        return {_norm_lower(k): max(0, int(v)) for k, v in val.items()}


class AllocationProposal(BaseModel):
    """Single proposed resource assignment (never executed directly)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    assignment_id: str = Field(default_factory=lambda: _new_opt_id("prop"))
    resource_category: Literal["bed", "staff", "equipment"]
    request_id: str
    resource_id: str
    target_department_code: str
    source_department_code: str
    is_transfer: bool = False
    start_time: datetime
    end_time: datetime
    role: str | None = None
    equipment_type: str | None = None
    patient_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class UnallocatedRequest(BaseModel):
    """Unmet request with diagnostic context."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    request_id: str
    resource_category: Literal["bed", "staff", "equipment", "emergency"]
    requested_quantity: int = Field(default=1, ge=1)
    allocated_quantity: int = Field(default=0, ge=0)
    missing_resource_categories: list[str] = Field(default_factory=list)
    diagnostic_codes: list[str] = Field(default_factory=list)
    explanation: str = ""


class ConstraintViolation(BaseModel):
    """Structured violation emitted by historical checks or independent validator."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    violation_code: str
    severity: Literal["error", "warning", "historical"] = "error"
    resource_category: Literal["bed", "staff", "equipment", "emergency", "snapshot", "policy"]
    resource_id: str
    request_id: str | None = None
    message: str


class OptimizationResult(BaseModel):
    """Provisional structured output returned by all Member 2 optimizers."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    optimization_id: str = Field(default_factory=lambda: _new_opt_id("opt"))
    optimization_type: OptimizationDomain
    solver_engine: str = "ortools_cp_sat"
    solver_status: SolverStatus
    fulfillment_status: FulfillmentStatus
    snapshot_id: str
    snapshot_timestamp: datetime
    snapshot_version: str
    proposed_assignments: list[AllocationProposal] = Field(default_factory=list)
    unallocated_requests: list[UnallocatedRequest] = Field(default_factory=list)
    resource_utilization: dict[str, Any] = Field(default_factory=dict)
    constraint_violations: list[ConstraintViolation] = Field(default_factory=list)
    existing_historical_violations: list[ConstraintViolation] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)
    objective_value: float | None = None
    best_objective_bound: float | None = None
    optimality_gap: float | None = None
    execution_time_ms: float = Field(ge=0.0)
    validation_passed: bool = False
    requires_human_approval: Literal[True] = True
    backend_revalidation_required: Literal[True] = True
    executable: Literal[False] = False
    synthetic_only: Literal[True] = True
    is_clinically_validated: Literal[False] = False
    policy_version: str | None = None
    policy_source: str = "unconfigured"
    domain_details: dict[str, Any] = Field(default_factory=dict)
