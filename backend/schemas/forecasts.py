"""Pydantic v2 schemas for Stage 4 Member 2 forecasting API responses."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ForecastFreshnessMetadata(BaseModel):
    """Data freshness and provenance metadata for a forecast response."""

    model_config = ConfigDict(extra="allow")

    row_count: int
    latest_timestamp: str | None = None
    all_synthetic: bool = True
    data_sources: list[str] = Field(default_factory=list)


class BedForecastResponse(BaseModel):
    """Normalized bed occupancy and overflow forecast response."""

    model_config = ConfigDict(extra="allow")

    department: str
    department_code: str
    forecast_hours: int
    horizon_label: str
    issue_timestamp: str
    target_timestamp: str
    current_occupancy: int
    total_capacity: int
    available_beds: int
    reserved_beds: int
    maintenance_beds: int
    predicted_occupied_beds: int
    predicted_unmet_bed_demand: int
    overflow_event_threshold: float
    overflow_event_predicted: bool
    predicted_demand: int
    predicted_shortage: int
    predicted_additional_demand_proxy: int
    data_source: str
    model_version: str
    synthetic_only: bool = True
    is_clinically_validated: bool = False
    generated_at: str
    history_is_synthetic: bool = True
    history_row_count: int
    data_freshness: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class AdmissionForecastResponse(BaseModel):
    """Normalized department cumulative admission forecast response."""

    model_config = ConfigDict(extra="allow")

    department: str
    department_code: str
    forecast_hours: int
    horizon_label: str
    forecast_issued_at: str
    forecast_interval_start: str
    forecast_interval_end: str
    expected_admissions: float
    predicted_admissions: int
    expected_incoming_requests: float
    predicted_incoming_requests: int
    expected_overflow: float
    predicted_expected_overflow: int
    monotonicity_adjusted: bool
    model_version: str
    selected_architecture: str
    data_source: str
    synthetic_only: bool = True
    is_clinically_validated: bool = False
    generated_at: str
    history_is_synthetic: bool = True
    history_row_count: int
    data_freshness: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class StaffForecastResponse(BaseModel):
    """Normalized 8h-shift staff attendance & workload forecast response."""

    model_config = ConfigDict(extra="allow")

    department: str
    department_code: str
    role: str
    forecast_hours: int
    horizon_label: str
    forecast_issued_at: str
    historical_feature_cutoff: str
    target_shift_start: str
    target_shift_end: str
    target_shift_category: str
    is_ongoing_shift: bool
    target_shift_status: str
    scheduled_roster_count: int | None = None
    expected_available_staff: float
    predicted_available_staff: int
    expected_absent_staff: float
    predicted_absent_staff: int
    predicted_workload: float
    predicted_assignment_slots: int
    required_staff: int | None = None
    predicted_staff_shortage: int | None = None
    staffing_policy_status: str
    model_version: str
    selected_architecture: str
    data_source: str
    synthetic_only: bool = True
    is_clinically_validated: bool = False
    generated_at: str
    history_is_synthetic: bool = True
    history_row_count: int
    data_freshness: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class InventoryForecastResponse(BaseModel):
    """Normalized hospital-pool SKU consumption & stock alert response."""

    model_config = ConfigDict(extra="allow")

    scope: str
    sku: str
    item_name: str
    category: str
    unit: str
    forecast_days: int
    horizon_label: str
    forecast_issued_at: str
    forecast_interval_start: str
    forecast_interval_end: str
    total_expected_consumption: float
    total_predicted_consumption: int
    total_predicted_consumption_by_horizon: dict[Any, int]
    model_version: str
    selected_architecture: str
    data_source: str
    synthetic_only: bool = True
    is_clinically_validated: bool = False
    history_is_synthetic: bool = True
    history_row_count: int
    data_freshness: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)

