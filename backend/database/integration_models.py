"""Additive SQLAlchemy ORM models for HospitalAgent Stage 2 integration.

Keeps ``backend/database/models.py`` and existing operational tables untouched by
defining 1:1 resource extensions, operational commitments, agent run records,
asynchronous simulation jobs, and core forecasting history tables with strict
UTC timestamp normalization and ``is_synthetic`` provenance guards.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, validates

from backend.database.connection import Base


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def normalize_utc_datetime(value: datetime) -> datetime:
    """Validate an aware datetime and normalize it to UTC."""
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timezone-aware UTC datetime is required; naive datetimes are rejected.")
    return value.astimezone(timezone.utc)


class UTCDateTime(TypeDecorator):
    """DateTime(timezone=True) column that rejects naive datetimes and normalizes to UTC."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Any) -> datetime | None:
        if value is None:
            return None
        return normalize_utc_datetime(value)

    def process_result_value(self, value: datetime | None, dialect: Any) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


def _enforce_synthetic_provenance(data_source: str | None, is_synthetic: bool | None) -> bool:
    """Enforce ``is_synthetic=True`` for synthetic data sources."""
    source = (data_source or "synthetic_dataset").strip().lower()
    flag = True if is_synthetic is None else bool(is_synthetic)
    if "synthetic" in source and not flag:
        raise ValueError("Synthetic history records must preserve is_synthetic=True.")
    return flag


# ---------------------------------------------------------------------------
# 1:1 Additive Resource Extensions (preserve models.py tables untouched)
# ---------------------------------------------------------------------------


class DepartmentExtension(Base):
    """1:1 integration metadata for ``departments``."""

    __tablename__ = "department_extensions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    department_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("departments.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    ward_type: Mapped[str] = mapped_column(String(64), nullable=False, default="general")
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=_utc_now, onupdate=_utc_now
    )


class BedExtension(Base):
    """1:1 scheduling and reservation metadata for ``beds``."""

    __tablename__ = "bed_extensions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    bed_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("beds.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    reserved_for_request_id: Mapped[str | None] = mapped_column(
        String(64), nullable=True, index=True
    )
    locked_for_request_id: Mapped[str | None] = mapped_column(
        String(64), nullable=True, index=True
    )
    confirmed_available_from: Mapped[datetime | None] = mapped_column(
        UTCDateTime, nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=_utc_now, onupdate=_utc_now
    )


class StaffExtension(Base):
    """1:1 qualifications and working-hour tracking for ``staff_members``."""

    __tablename__ = "staff_extensions"
    __table_args__ = (
        CheckConstraint(
            "hours_worked_week_to_date >= 0.0",
            name="ck_staff_ext_hours_worked_non_neg",
        ),
        CheckConstraint(
            "committed_hours_outside_horizon >= 0.0",
            name="ck_staff_ext_committed_hours_non_neg",
        ),
        CheckConstraint(
            "max_weekly_hours IS NULL OR max_weekly_hours > 0.0",
            name="ck_staff_ext_max_weekly_hours_pos",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    staff_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("staff_members.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    qualifications: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    confirmed_available: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    hours_worked_week_to_date: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    committed_hours_outside_horizon: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0
    )
    max_weekly_hours: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_shift_end_utc: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    allowed_departments: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=_utc_now, onupdate=_utc_now
    )


class EquipmentExtension(Base):
    """1:1 equipment typing, portability, and transfer metadata for ``equipment_items``."""

    __tablename__ = "equipment_extensions"
    __table_args__ = (
        CheckConstraint(
            "transfer_setup_mins >= 0",
            name="ck_equipment_ext_transfer_setup_non_neg",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    equipment_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("equipment_items.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    equipment_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    is_portable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    supporting_patient_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reserved_for_request_id: Mapped[str | None] = mapped_column(
        String(64), nullable=True, index=True
    )
    locked_for_request_id: Mapped[str | None] = mapped_column(
        String(64), nullable=True, index=True
    )
    transfer_setup_mins: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    allowed_transfer_departments: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list
    )
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=_utc_now, onupdate=_utc_now
    )


# ---------------------------------------------------------------------------
# Commitments, Agent Runs & Async Simulation Jobs
# ---------------------------------------------------------------------------


class ResourceCommitment(Base):
    """Time-windowed booking, shift, or maintenance commitment across resources."""

    __tablename__ = "resource_commitments"
    __table_args__ = (
        CheckConstraint(
            "end_time > start_time",
            name="ck_resource_commitments_valid_interval",
        ),
        CheckConstraint(
            "resource_type IN ('bed', 'staff', 'equipment')",
            name="ck_resource_commitments_valid_type",
        ),
        CheckConstraint(
            "commitment_kind IN ('booking', 'shift', 'maintenance')",
            name="ck_resource_commitments_valid_kind",
        ),
        Index(
            "ix_resource_commitments_lookup",
            "resource_type",
            "resource_code",
            "start_time",
            "end_time",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    resource_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    resource_code: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    commitment_kind: Mapped[str] = mapped_column(
        String(32), nullable=False, default="booking"
    )
    department_code: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    start_time: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, index=True)
    end_time: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, index=True)
    approval_action_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("approval_actions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=_utc_now
    )


class AgentRunRecord(Base):
    """Persisted execution trace and findings from ready Member 1 components."""

    __tablename__ = "agent_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    agent_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    department_code: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    outcome: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    snapshot_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    traces_payload: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    findings_payload: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    approval_action_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("approval_actions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    requested_by: Mapped[str | None] = mapped_column(String(120), nullable=True)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=_utc_now, index=True
    )


class SimulationJobRecord(Base):
    """Asynchronous SimPy digital twin simulation job metadata and results."""

    __tablename__ = "simulation_jobs"
    __table_args__ = (
        CheckConstraint(
            "synthetic_only IS TRUE",
            name="ck_simulation_jobs_synthetic_only",
        ),
        CheckConstraint(
            "is_clinically_validated IS FALSE",
            name="ck_simulation_jobs_not_clinically_validated",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    job_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    scenario_name: Mapped[str] = mapped_column(String(120), nullable=False)
    allocation_strategy: Mapped[str] = mapped_column(
        String(64), nullable=False, default="optimized"
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="queued", index=True
    )
    requested_by: Mapped[str | None] = mapped_column(String(120), nullable=True)
    config_payload: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    result_payload: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    synthetic_only: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    is_clinically_validated: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=_utc_now, index=True
    )
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)


# ---------------------------------------------------------------------------
# Approved Core Forecasting History Tables (Stage 2 Scope)
# ---------------------------------------------------------------------------


class BedOccupancyHistory(Base):
    """Hourly UTC bed occupancy history (>=169h window for bed & admission forecasts)."""

    __tablename__ = "bed_occupancy_history"
    __table_args__ = (
        UniqueConstraint(
            "department_code",
            "timestamp",
            name="uq_bed_occ_hist_dept_ts",
        ),
        CheckConstraint(
            "total_capacity > 0",
            name="ck_bed_occ_hist_capacity_pos",
        ),
        CheckConstraint(
            "occupied_beds >= 0 AND available_beds >= 0 AND reserved_beds >= 0 AND maintenance_beds >= 0",
            name="ck_bed_occ_hist_counts_non_neg",
        ),
        CheckConstraint(
            "occupied_beds + available_beds + reserved_beds + maintenance_beds = total_capacity",
            name="ck_bed_occ_hist_sum_capacity",
        ),
        CheckConstraint(
            "(lower(data_source) NOT LIKE '%synthetic%') OR (is_synthetic IS TRUE)",
            name="ck_bed_occ_hist_synthetic_provenance",
        ),
        Index(
            "ix_bed_occ_hist_dept_ts",
            "department_code",
            "timestamp",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    timestamp: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, index=True)
    department_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("departments.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    department_code: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    total_capacity: Mapped[int] = mapped_column(Integer, nullable=False)
    occupied_beds: Mapped[int] = mapped_column(Integer, nullable=False)
    available_beds: Mapped[int] = mapped_column(Integer, nullable=False)
    reserved_beds: Mapped[int] = mapped_column(Integer, nullable=False)
    maintenance_beds: Mapped[int] = mapped_column(Integer, nullable=False)
    occupancy_rate_pct: Mapped[float] = mapped_column(Float, nullable=False)
    admissions_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    discharges_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    unmet_bed_demand: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    emergency_arrivals_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_weekend: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    surge_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    data_source: Mapped[str] = mapped_column(
        String(64), nullable=False, default="synthetic_dataset"
    )
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=_utc_now
    )

    @validates("data_source", "is_synthetic")
    def _validate_provenance(self, key: str, value: Any) -> Any:
        if key == "is_synthetic":
            _enforce_synthetic_provenance(getattr(self, "data_source", "synthetic_dataset"), value)
        elif key == "data_source":
            _enforce_synthetic_provenance(value, getattr(self, "is_synthetic", True))
        return value


class StaffShiftHistory(Base):
    """Completed 8-hour shift records (>=168h hourly context for staff forecasting)."""

    __tablename__ = "staff_shift_history"
    __table_args__ = (
        UniqueConstraint(
            "shift_start_utc",
            "employee_code",
            name="uq_staff_shift_hist_start_emp",
        ),
        CheckConstraint(
            "shift_end_utc > shift_start_utc",
            name="ck_staff_shift_hist_valid_window",
        ),
        CheckConstraint(
            "shift_duration_hours > 0.0",
            name="ck_staff_shift_hist_duration_pos",
        ),
        CheckConstraint(
            "workload_score >= 0.0 AND workload_score <= 100.0",
            name="ck_staff_shift_hist_workload_range",
        ),
        CheckConstraint(
            "patients_assigned >= 0",
            name="ck_staff_shift_hist_patients_non_neg",
        ),
        CheckConstraint(
            "(lower(data_source) NOT LIKE '%synthetic%') OR (is_synthetic IS TRUE)",
            name="ck_staff_shift_hist_synthetic_provenance",
        ),
        Index(
            "ix_staff_shift_hist_dept_role_end",
            "department_code",
            "role",
            "shift_end_utc",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    shift_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    department_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("departments.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    department_code: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    staff_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("staff_members.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    employee_code: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    shift: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    shift_start_utc: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, index=True)
    shift_end_utc: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, index=True)
    shift_duration_hours: Mapped[float] = mapped_column(Float, nullable=False, default=8.0)
    availability_status: Mapped[str] = mapped_column(String(32), nullable=False)
    is_absent: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    workload_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    patients_assigned: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    data_source: Mapped[str] = mapped_column(
        String(64), nullable=False, default="synthetic_dataset"
    )
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=_utc_now
    )

    @validates("data_source", "is_synthetic")
    def _validate_provenance(self, key: str, value: Any) -> Any:
        if key == "is_synthetic":
            _enforce_synthetic_provenance(getattr(self, "data_source", "synthetic_dataset"), value)
        elif key == "data_source":
            _enforce_synthetic_provenance(value, getattr(self, "is_synthetic", True))
        return value


class InventoryConsumptionHistory(Base):
    """Daily SKU consumption records per department (>=31d window for inventory forecast)."""

    __tablename__ = "inventory_consumption_history"
    __table_args__ = (
        UniqueConstraint(
            "date",
            "sku",
            "department_code",
            name="uq_inv_cons_hist_date_sku_dept",
        ),
        CheckConstraint(
            "opening_stock >= 0 AND quantity_consumed >= 0 AND restocked_quantity >= 0 AND closing_stock >= 0",
            name="ck_inv_cons_hist_counts_non_neg",
        ),
        CheckConstraint(
            "(lower(data_source) NOT LIKE '%synthetic%') OR (is_synthetic IS TRUE)",
            name="ck_inv_cons_hist_synthetic_provenance",
        ),
        Index(
            "ix_inv_cons_hist_sku_dept_date",
            "sku",
            "department_code",
            "date",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    department_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("departments.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    department_code: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    inventory_item_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("inventory_items.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    sku: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    opening_stock: Mapped[int] = mapped_column(Integer, nullable=False)
    quantity_consumed: Mapped[int] = mapped_column(Integer, nullable=False)
    restocked_quantity: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    closing_stock: Mapped[int] = mapped_column(Integer, nullable=False)
    unit: Mapped[str] = mapped_column(String(32), nullable=False)
    reorder_triggered: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    data_source: Mapped[str] = mapped_column(
        String(64), nullable=False, default="synthetic_dataset"
    )
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=_utc_now
    )

    @validates("data_source", "is_synthetic")
    def _validate_provenance(self, key: str, value: Any) -> Any:
        if key == "is_synthetic":
            _enforce_synthetic_provenance(getattr(self, "data_source", "synthetic_dataset"), value)
        elif key == "data_source":
            _enforce_synthetic_provenance(value, getattr(self, "is_synthetic", True))
        return value

