"""Provisional internal computational Pydantic schemas for SimPy hospital simulation.

These schemas define inputs, exogenous event traces, discrete simulation state,
event logs, and metrics returned by ``intelligence/simulation/``. They reuse Member 2's
``intelligence/optimization/schemas.py`` operational resource types and remain distinct
from pending finalized shared contracts (``contracts/api_contracts.json`` /
``contracts/data_schema.json``). All simulation outputs are hypothetical and not
clinically validated.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from intelligence.optimization.schemas import (
    BedResource,
    ConstraintViolation,
    DepartmentInfo,
    EquipmentResource,
    OperationalResourceSnapshot,
    StaffResource,
)


def _new_sim_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex[:12]}"


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Simulation timestamps must be timezone-aware (UTC).")
    return dt.astimezone(timezone.utc)


AllocationStrategyName = Literal["rule_based", "optimized", "forecast_assisted"]
PatientJourneyStatus = Literal["waiting", "admitted", "discharged", "unfulfilled"]
CensoringStatus = Literal["uncensored", "right_censored_waiting", "right_censored_admitted"]


class InventorySkuState(BaseModel):
    """Centralized SKU inventory pool preserving native measurement unit."""

    model_config = ConfigDict(extra="forbid")

    sku: str
    name: str
    category: str
    unit: str
    opening_stock: int = Field(ge=0)
    current_stock: int = Field(ge=0)
    reorder_threshold: int = Field(ge=0)
    replenished_quantity: int = Field(default=0, ge=0)
    fulfilled_consumption: int = Field(default=0, ge=0)
    uncovered_consumption: int = Field(default=0, ge=0)
    stockout_events: int = Field(default=0, ge=0)
    reorder_alerts_triggered: int = Field(default=0, ge=0)


class InventoryConsumptionRule(BaseModel):
    """Explicitly configured synthetic per-occupied-bed and per-admission daily consumption."""

    model_config = ConfigDict(extra="forbid")

    sku: str
    unit: str
    per_occupied_bed_per_day: float = Field(ge=0.0)
    per_admission_rate: float = Field(ge=0.0)


class ExogenousSurgeWindow(BaseModel):
    """Pre-generated surge window applied deterministically across strategies."""

    model_config = ConfigDict(extra="forbid")

    window_id: str
    start_minute: float = Field(ge=0.0)
    end_minute: float = Field(gt=0.0)
    departments: list[str] = Field(default_factory=lambda: ["ER", "ICU"])
    arrival_multiplier: float = Field(default=1.65, gt=0.0)
    surge_level: Literal["normal", "elevated", "critical"] = "critical"


class ExogenousPatientArrival(BaseModel):
    """Deterministic pre-sampled patient request (LoS hidden from allocation policies)."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    patient_id: str
    department_code: str
    arrival_minute: float = Field(ge=0.0)
    priority_level: Literal["critical", "urgent", "standard", "scheduled"] = "standard"
    external_priority_weight: int = Field(ge=1)
    is_emergency: bool = False
    is_emergency_bundle: bool = False
    requires_bed: bool = True
    requires_critical_bed: bool = False
    required_ward_types: list[str] = Field(default_factory=list)
    required_staff_roles: dict[Literal["doctor", "nurse", "support"], int] = Field(default_factory=dict)
    required_qualifications: list[str] = Field(default_factory=list)
    required_equipment_types: dict[str, int] = Field(default_factory=dict)
    allow_partial_bundle: bool = False
    allow_cross_dept_resources: bool = False
    planned_los_mins: float = Field(gt=0.0)
    reveal_los_to_policy: bool = False
    source_tag: Literal["synthetic_poisson", "historical_replay", "scenario_injection"] = "synthetic_poisson"


class ExogenousStaffEvent(BaseModel):
    """Confirmed staff absence / return event applied during simulation."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    employee_code: str
    department_code: str
    start_minute: float = Field(ge=0.0)
    end_minute: float = Field(gt=0.0)
    event_kind: Literal["absence", "shift_override"] = "absence"
    reason: str = "synthetic_staff_absence"


class ExogenousEquipmentEvent(BaseModel):
    """Confirmed equipment failure & repair window."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    asset_tag: str
    equipment_type: str
    department_code: str
    failure_minute: float = Field(ge=0.0)
    repair_duration_mins: float = Field(gt=0.0)
    reason: str = "synthetic_equipment_failure"


class ExogenousInventoryEvent(BaseModel):
    """Confirmed future inventory delivery (never invented automatically on reorder alerts)."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    sku: str
    unit: str
    arrival_minute: float = Field(ge=0.0)
    quantity: int = Field(gt=0)
    reason: str = "confirmed_replenishment"


class ExogenousEventTrace(BaseModel):
    """Immutable seed-locked trace of all exogenous events shared by competing strategies."""

    model_config = ConfigDict(extra="forbid")

    scenario_name: str
    random_seed: int
    start_timestamp: datetime
    duration_hours: float = Field(gt=0.0)
    trace_fingerprint: str = ""
    arrivals: list[ExogenousPatientArrival] = Field(default_factory=list)
    surge_windows: list[ExogenousSurgeWindow] = Field(default_factory=list)
    staff_events: list[ExogenousStaffEvent] = Field(default_factory=list)
    equipment_events: list[ExogenousEquipmentEvent] = Field(default_factory=list)
    inventory_events: list[ExogenousInventoryEvent] = Field(default_factory=list)

    @field_validator("start_timestamp")
    @classmethod
    def _clean_ts(cls, v: datetime) -> datetime:
        return _ensure_utc(v)


class ScenarioConfig(BaseModel):
    """Parametric definition for a reproducible simulation scenario."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    scenario_name: str
    description: str
    duration_hours: float = Field(default=24.0, gt=0.0)
    arrival_rate_multipliers: dict[str, float] = Field(default_factory=dict)
    los_multipliers: dict[str, float] = Field(default_factory=dict)
    emergency_bundle_share: float = Field(default=0.18, ge=0.0, le=1.0)
    surge_windows: list[ExogenousSurgeWindow] = Field(default_factory=list)
    target_initial_bed_occupancy_pct: dict[str, float] = Field(default_factory=dict)
    staff_absence_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    explicit_staff_absences: list[ExogenousStaffEvent] = Field(default_factory=list)
    equipment_failure_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    explicit_equipment_failures: list[ExogenousEquipmentEvent] = Field(default_factory=list)
    equipment_failure_contingency: Literal["hold_until_repaired", "request_portable_substitute"] = "hold_until_repaired"
    inventory_initial_ratio: float = Field(default=1.0, gt=0.0)
    inventory_consumption_multiplier: float = Field(default=1.0, gt=0.0)
    explicit_replenishments: list[ExogenousInventoryEvent] = Field(default_factory=list)
    additional_synthetic_beds: list[BedResource] = Field(default_factory=list)
    additional_synthetic_staff: list[StaffResource] = Field(default_factory=list)
    additional_synthetic_equipment: list[EquipmentResource] = Field(default_factory=list)
    injected_arrivals: list[ExogenousPatientArrival] = Field(default_factory=list)
    use_historical_replay: bool = False
    is_hypothetical_what_if: bool = False
    policy_overrides: dict[str, Any] = Field(default_factory=dict)


class SimulationConfig(BaseModel):
    """Top-level configuration for a single digital twin simulation run."""

    model_config = ConfigDict(extra="forbid")

    scenario_name: str = "normal_operations"
    duration_hours: float = Field(default=24.0, gt=0.0)
    random_seed: int = Field(default=42, ge=0)
    start_timestamp: datetime | None = None
    allocation_strategy: AllocationStrategyName = "optimized"
    allocation_batch_mins: float = Field(default=0.0, ge=0.0)
    forecast_refresh_interval_mins: float = Field(default=240.0, gt=0.0)
    max_historical_replay_patients: int | None = None
    enable_event_logging: bool = True
    max_logged_events: int = Field(default=25_000, ge=100)
    synthetic_only: Literal[True] = True
    is_clinically_validated: Literal[False] = False

    @field_validator("start_timestamp")
    @classmethod
    def _clean_start(cls, v: datetime | None) -> datetime | None:
        return _ensure_utc(v) if v is not None else None


class SimulatedPatient(BaseModel):
    """Operational patient state inside the simulation (alias view of journey)."""

    model_config = ConfigDict(extra="forbid")

    patient_id: str
    request_id: str
    department_code: str
    priority_level: Literal["critical", "urgent", "standard", "scheduled"]
    status: PatientJourneyStatus
    arrival_minute: float
    admitted_minute: float | None = None
    discharge_minute: float | None = None


class PatientJourney(BaseModel):
    """Full lifecycle record for one patient request through the digital twin."""

    model_config = ConfigDict(extra="forbid")

    patient_id: str
    request_id: str
    department_code: str
    priority_level: Literal["critical", "urgent", "standard", "scheduled"]
    is_emergency: bool
    is_emergency_bundle: bool
    requires_bed: bool
    requires_critical_bed: bool
    required_staff_slots: int = 0
    arrival_minute: float
    admitted_minute: float | None = None
    discharge_minute: float | None = None
    planned_los_mins: float
    waiting_time_mins: float = Field(ge=0.0)
    status: PatientJourneyStatus
    censoring_status: CensoringStatus
    assigned_bed: str | None = None
    assigned_staff: list[str] = Field(default_factory=list)
    assigned_equipment: list[str] = Field(default_factory=list)
    allocation_attempts: int = 0
    transfers_count: int = 0
    diagnostic_notes: list[str] = Field(default_factory=list)


class ResourceEvent(BaseModel):
    """Structured discrete event logged in simulation history (zero confidential PII)."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    virtual_minute: float
    virtual_timestamp: datetime
    event_type: Literal[
        "patient_arrival",
        "queue_entry",
        "allocation_attempt",
        "admission",
        "resource_acquisition",
        "discharge",
        "resource_release",
        "staff_shift_start",
        "staff_shift_end",
        "staff_absence",
        "staff_return",
        "equipment_failure",
        "equipment_repair",
        "inventory_consumption",
        "inventory_replenishment",
        "emergency_surge_start",
        "emergency_surge_end",
    ]
    department_code: str | None = None
    request_id: str | None = None
    patient_id: str | None = None
    resource_id: str | None = None
    previous_state: str = ""
    updated_state: str = ""
    allocation_strategy: str = ""
    solver_status: str | None = None
    reason: str = ""


class HospitalState(BaseModel):
    """Serializable view of authoritative hospital state at start or completion."""

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    departments: list[DepartmentInfo]
    total_beds: int
    available_beds: int
    occupied_beds: int
    reserved_beds: int
    maintenance_beds: int
    total_staff: int
    confirmed_available_staff: int
    total_equipment: int
    available_equipment: int
    inventory_by_sku: dict[str, InventorySkuState]
    waiting_queue_count: int = 0
    active_admitted_count: int = 0
    snapshot: OperationalResourceSnapshot | None = None


class DepartmentSimulationMetrics(BaseModel):
    """Per-department operational and utilization KPIs."""

    model_config = ConfigDict(extra="forbid")

    department_code: str
    bed_capacity: int
    incoming_requests: int
    admitted_patients: int
    completed_journeys: int
    still_waiting_at_end: int
    unfulfilled_requests: int
    immediate_admission_rate: float
    admission_fulfillment_rate: float
    time_weighted_occupancy_pct: float
    final_occupied_beds: int
    final_available_beds: int
    mean_admitted_wait_mins: float | None = None
    max_queue_length: int = 0
    time_weighted_avg_queue_length: float = 0.0


class InventorySkuMetrics(BaseModel):
    """Per-SKU inventory stock trajectory preserving native units."""

    model_config = ConfigDict(extra="forbid")

    sku: str
    unit: str
    opening_stock: int
    replenished_quantity: int
    fulfilled_consumption: int
    uncovered_consumption: int
    closing_stock: int
    stockout_events: int
    reorder_alerts_triggered: int
    stock_conservation_verified: bool


class SimulationMetrics(BaseModel):
    """Comprehensive simulation flow, resource, inventory, and solver KPIs."""

    model_config = ConfigDict(extra="forbid")

    # Patient flow
    total_incoming_requests: int
    admitted_patients: int
    completed_patient_journeys: int
    patients_admitted_still_in_bed_at_end: int
    patients_waiting_at_end: int
    unfulfilled_requests: int
    immediate_admission_rate: float
    admission_fulfillment_rate: float
    # Wait times (admitted vs waiting censored kept strictly separate!)
    mean_admitted_waiting_time_mins: float | None = None
    median_admitted_waiting_time_mins: float | None = None
    p90_admitted_waiting_time_mins: float | None = None
    p95_admitted_waiting_time_mins: float | None = None
    max_admitted_waiting_time_mins: float | None = None
    mean_waiting_censored_elapsed_mins: float | None = None
    max_waiting_censored_elapsed_mins: float | None = None
    mean_all_arrival_restricted_waiting_time_mins: float | None = None
    total_accumulated_waiting_mins: float = 0.0
    queue_time_integral_mins: float = 0.0
    max_queue_length: int
    time_weighted_avg_queue_length: float
    # Resource metrics
    time_weighted_bed_utilization_pct: float
    staff_coverage_rate: float
    staff_mean_projected_weekly_hours: float
    staff_max_projected_weekly_hours: float
    staff_working_hour_violations_proposed: int
    staff_historical_violations_detected: int
    time_weighted_equipment_utilization_pct: float
    equipment_failures_count: int
    equipment_total_downtime_mins: float
    resource_transfer_count: int
    inventory_stockout_count: int
    inventory_uncovered_events: int
    # Optimization & validation metrics
    allocation_attempts: int
    successful_allocations: int
    partial_allocations: int
    infeasible_allocations: int
    solver_status_distribution: dict[str, int] = Field(default_factory=dict)
    mean_allocation_latency_ms: float
    median_allocation_latency_ms: float = 0.0
    p95_allocation_latency_ms: float
    mean_solver_only_latency_ms: float = 0.0
    latency_breakdown_ms: dict[str, float] = Field(default_factory=dict)
    independent_validation_failures: int
    hard_constraint_violations: int
    # Metric & denominator notes
    metric_definitions: dict[str, str] = Field(default_factory=dict)

    def without_timing(self) -> "SimulationMetrics":
        """Return a deterministic copy with wall-clock timing fields zeroed."""
        return self.model_copy(
            update={
                "mean_allocation_latency_ms": 0.0,
                "median_allocation_latency_ms": 0.0,
                "p95_allocation_latency_ms": 0.0,
                "mean_solver_only_latency_ms": 0.0,
                "latency_breakdown_ms": {},
            }
        )


class SimulationResult(BaseModel):
    """Complete structured output from a single SimPy digital twin run."""

    model_config = ConfigDict(extra="forbid")

    simulation_id: str = Field(default_factory=lambda: _new_sim_id("sim"))
    scenario_name: str
    allocation_strategy: AllocationStrategyName
    simulation_duration_hours: float
    random_seed: int
    simulation_start_timestamp: datetime
    simulation_end_timestamp: datetime
    input_dataset_fingerprint: str
    initial_snapshot_fingerprint: str
    exogenous_trace_fingerprint: str
    policy_version: str | None = None
    policy_source: str = "synthetic_test_policy"
    metrics: SimulationMetrics
    department_metrics: dict[str, DepartmentSimulationMetrics]
    resource_metrics: dict[str, Any]
    event_summary: dict[str, int]
    event_log: list[ResourceEvent] = Field(default_factory=list)
    unresolved_requests: list[PatientJourney] = Field(default_factory=list)
    completed_and_active_journeys_count: int = 0
    final_resource_state: HospitalState
    constraint_violations: list[ConstraintViolation] = Field(default_factory=list)
    execution_time_ms: float = Field(ge=0.0)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    requires_human_approval: Literal[True] = True
    executable: Literal[False] = False
    synthetic_only: Literal[True] = True
    is_clinically_validated: Literal[False] = False


class ScenarioComparisonResult(BaseModel):
    """Paired strategy comparison sharing identical snapshot & exogenous event trace."""

    model_config = ConfigDict(extra="forbid")

    scenario_name: str
    simulation_duration_hours: float
    random_seed: int
    input_dataset_fingerprint: str
    initial_snapshot_fingerprint: str
    exogenous_trace_fingerprint: str
    rule_based_result: SimulationResult
    optimized_result: SimulationResult
    forecast_assisted_result: SimulationResult | None = None
    comparison_summary: dict[str, Any]
    reproducibility_verified: bool = False
    synthetic_only: Literal[True] = True
    is_clinically_validated: Literal[False] = False
