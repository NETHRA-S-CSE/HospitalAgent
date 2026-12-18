"""Forecasting integration service connecting PostgreSQL state/history to Member 2.

Queries live operational state and Stage 2 historical tables from PostgreSQL,
validates completeness and UTC consistency, constructs exact pandas DataFrames,
invokes Member 2's XGBoost forecasting functions with keyword-only arguments,
and preserves strict provenance and freshness metadata without fabricating
missing history or unsupported horizons.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database.integration_models import (
    BedOccupancyHistory,
    InventoryConsumptionHistory,
    StaffShiftHistory,
)
from backend.database.models import Department, InventoryItem
from backend.services.snapshot_builder_service import (
    SnapshotValidationError,
    build_hospital_snapshot_bundle,
    ensure_utc_datetime,
)
from intelligence.forecasting.admission_forecast import predict_admission_demand
from intelligence.forecasting.bed_forecast import (
    MAX_STALENESS_HOURS,
    SUPPORTED_HORIZONS as BED_SUPPORTED_HORIZONS,
    InsufficientHistoryError,
    InvalidDepartmentError,
    InvalidOperationalInputError,
    UnsupportedHorizonError,
    predict_bed_demand,
)
from intelligence.forecasting.inventory_forecast import (
    MAX_INVENTORY_STALENESS_DAYS,
    SUPPORTED_INVENTORY_HORIZONS,
    InvalidSKUError,
    predict_hospital_inventory_demand,
)
from intelligence.forecasting.staff_forecast import (
    MAX_SHIFT_STALENESS_HOURS,
    SUPPORTED_ROLES,
    SUPPORTED_SHIFT_HORIZONS,
    UnsupportedRoleError,
    predict_staff_demand,
)

MIN_HOURLY_BED_ROWS = 169
MIN_HOURLY_STAFF_CONTEXT_ROWS = 168
MIN_DAILY_INVENTORY_ROWS = 31


def _coerce_utc_row_ts(db: Session, value: datetime, field_name: str) -> datetime:
    bind = db.get_bind()
    dialect_name = bind.dialect.name if bind is not None else ""
    if dialect_name == "sqlite" and (value.tzinfo is None or value.utcoffset() is None):
        return value.replace(tzinfo=timezone.utc)
    return ensure_utc_datetime(value, field_name)


def _resolve_issue_timestamp(issue_timestamp: datetime | None) -> datetime:
    if issue_timestamp is None:
        return datetime.now(timezone.utc)
    return ensure_utc_datetime(issue_timestamp, "issue_timestamp")


def _department_id_map(db: Session) -> dict[str, int]:
    return {
        dept.code.strip().upper(): dept.id
        for dept in db.scalars(select(Department)).all()
    }


def read_bed_occupancy_history_df(
    db: Session,
    *,
    department_code: str | None = None,
    end_timestamp: datetime | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read UTC-normalized hourly bed occupancy history rows from PostgreSQL."""
    stmt = select(BedOccupancyHistory).order_by(
        BedOccupancyHistory.department_code.asc(),
        BedOccupancyHistory.timestamp.asc(),
    )
    if department_code:
        stmt = stmt.where(
            BedOccupancyHistory.department_code == department_code.strip().upper()
        )
    if end_timestamp is not None:
        end_utc = ensure_utc_datetime(end_timestamp, "end_timestamp")
        stmt = stmt.where(BedOccupancyHistory.timestamp <= end_utc)

    rows = list(db.scalars(stmt).all())
    if not rows:
        columns = [
            "record_id",
            "timestamp",
            "department_id",
            "department_code",
            "total_capacity",
            "occupied_beds",
            "available_beds",
            "reserved_beds",
            "maintenance_beds",
            "admissions_count",
            "discharges_count",
            "unmet_bed_demand",
            "emergency_arrivals_count",
            "occupancy_rate_pct",
            "is_weekend",
            "surge_active",
        ]
        return pd.DataFrame(columns=columns), {
            "row_count": 0,
            "latest_timestamp": None,
            "all_synthetic": True,
            "data_sources": [],
        }

    records: list[dict[str, Any]] = []
    sources: set[str] = set()
    all_synthetic = True
    latest_ts: datetime | None = None

    for row in rows:
        ts_utc = _coerce_utc_row_ts(db, row.timestamp, f"bed_occupancy_history[{row.id}].timestamp")
        latest_ts = ts_utc if latest_ts is None or ts_utc > latest_ts else latest_ts
        sources.add(row.data_source)
        if not row.is_synthetic:
            all_synthetic = False
        records.append(
            {
                "record_id": row.id,
                "timestamp": ts_utc.isoformat(),
                "department_id": row.department_id,
                "department_code": row.department_code.strip().upper(),
                "total_capacity": int(row.total_capacity),
                "occupied_beds": int(row.occupied_beds),
                "available_beds": int(row.available_beds),
                "reserved_beds": int(row.reserved_beds),
                "maintenance_beds": int(row.maintenance_beds),
                "admissions_count": int(row.admissions_count),
                "discharges_count": int(row.discharges_count),
                "unmet_bed_demand": int(row.unmet_bed_demand),
                "emergency_arrivals_count": int(row.emergency_arrivals_count),
                "occupancy_rate_pct": float(row.occupancy_rate_pct),
                "is_weekend": bool(row.is_weekend),
                "surge_active": bool(row.surge_active),
            }
        )

    return pd.DataFrame(records), {
        "row_count": len(records),
        "latest_timestamp": latest_ts.isoformat() if latest_ts else None,
        "all_synthetic": all_synthetic,
        "data_sources": sorted(sources),
    }


def read_staff_shift_history_df(
    db: Session,
    *,
    department_code: str,
    role: str,
    end_timestamp: datetime | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read UTC-normalized shift history rows for ``(department_code, role)``."""
    dept = department_code.strip().upper()
    role_norm = role.strip().lower()
    stmt = (
        select(StaffShiftHistory)
        .where(
            StaffShiftHistory.department_code == dept,
            StaffShiftHistory.role == role_norm,
        )
        .order_by(StaffShiftHistory.shift_start_utc.asc())
    )
    if end_timestamp is not None:
        end_utc = ensure_utc_datetime(end_timestamp, "end_timestamp")
        stmt = stmt.where(StaffShiftHistory.shift_end_utc <= end_utc)

    rows = list(db.scalars(stmt).all())
    if not rows:
        return pd.DataFrame(
            columns=[
                "shift_record_id",
                "shift_date",
                "department_id",
                "department_code",
                "staff_id",
                "employee_code",
                "role",
                "shift",
                "shift_start_utc",
                "shift_end_utc",
                "shift_duration_hours",
                "availability_status",
                "is_absent",
                "workload_score",
                "patients_assigned",
            ]
        ), {
            "row_count": 0,
            "latest_shift_end_utc": None,
            "all_synthetic": True,
            "data_sources": [],
        }

    records: list[dict[str, Any]] = []
    sources: set[str] = set()
    all_synthetic = True
    latest_end: datetime | None = None

    for row in rows:
        start_utc = _coerce_utc_row_ts(
            db, row.shift_start_utc, f"staff_shift_history[{row.id}].shift_start_utc"
        )
        end_utc = _coerce_utc_row_ts(
            db, row.shift_end_utc, f"staff_shift_history[{row.id}].shift_end_utc"
        )
        latest_end = end_utc if latest_end is None or end_utc > latest_end else latest_end
        sources.add(row.data_source)
        if not row.is_synthetic:
            all_synthetic = False
        records.append(
            {
                "shift_record_id": row.id,
                "shift_date": row.shift_date.isoformat(),
                "department_id": row.department_id,
                "department_code": row.department_code.strip().upper(),
                "staff_id": row.staff_id,
                "employee_code": row.employee_code,
                "role": row.role.strip().lower(),
                "shift": row.shift.strip().lower(),
                "shift_start_utc": start_utc.isoformat(),
                "shift_end_utc": end_utc.isoformat(),
                "shift_duration_hours": float(row.shift_duration_hours),
                "availability_status": row.availability_status,
                "is_absent": bool(row.is_absent),
                "workload_score": float(row.workload_score),
                "patients_assigned": int(row.patients_assigned),
            }
        )

    return pd.DataFrame(records), {
        "row_count": len(records),
        "latest_shift_end_utc": latest_end.isoformat() if latest_end else None,
        "all_synthetic": all_synthetic,
        "data_sources": sorted(sources),
    }


def read_inventory_consumption_history_df(
    db: Session,
    *,
    sku: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read daily SKU consumption history rows across departments from PostgreSQL."""
    sku_norm = sku.strip().upper()
    stmt = (
        select(InventoryConsumptionHistory)
        .where(InventoryConsumptionHistory.sku == sku_norm)
        .order_by(
            InventoryConsumptionHistory.department_code.asc(),
            InventoryConsumptionHistory.date.asc(),
        )
    )
    rows = list(db.scalars(stmt).all())
    if not rows:
        return pd.DataFrame(
            columns=[
                "consumption_id",
                "date",
                "inventory_item_id",
                "sku",
                "department_id",
                "department_code",
                "opening_stock",
                "quantity_consumed",
                "restocked_quantity",
                "closing_stock",
                "unit",
                "reorder_triggered",
            ]
        ), {
            "row_count": 0,
            "latest_date": None,
            "all_synthetic": True,
            "data_sources": [],
        }

    records: list[dict[str, Any]] = []
    sources: set[str] = set()
    all_synthetic = True
    latest_date: str | None = None

    for row in rows:
        d_iso = row.date.isoformat()
        latest_date = d_iso if latest_date is None or d_iso > latest_date else latest_date
        sources.add(row.data_source)
        if not row.is_synthetic:
            all_synthetic = False
        records.append(
            {
                "consumption_id": row.id,
                "date": d_iso,
                "inventory_item_id": row.inventory_item_id,
                "sku": row.sku.strip().upper(),
                "department_id": row.department_id,
                "department_code": row.department_code.strip().upper(),
                "opening_stock": int(row.opening_stock),
                "quantity_consumed": int(row.quantity_consumed),
                "restocked_quantity": int(row.restocked_quantity),
                "closing_stock": int(row.closing_stock),
                "unit": row.unit,
                "reorder_triggered": bool(row.reorder_triggered),
            }
        )

    return pd.DataFrame(records), {
        "row_count": len(records),
        "latest_date": latest_date,
        "all_synthetic": all_synthetic,
        "data_sources": sorted(sources),
    }


def _wrap_forecast_payload(
    raw_result: dict[str, Any],
    *,
    freshness: dict[str, Any],
    horizon_label: str,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Attach standard Member 3 provenance and freshness metadata without changing ML outputs."""
    out = dict(raw_result)
    out["horizon_label"] = horizon_label
    out["history_is_synthetic"] = bool(freshness.get("all_synthetic", True))
    out["history_row_count"] = int(freshness.get("row_count", 0))
    out["history_data_sources"] = list(freshness.get("data_sources", []))
    out["data_freshness"] = freshness
    out["warnings"] = list(warnings or [])
    return out


def generate_bed_forecast(
    db: Session,
    *,
    department_code: str,
    hours: int = 6,
    issue_timestamp: datetime | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Member 2 bed occupancy & overflow forecast strictly from PostgreSQL state/history."""
    dept = department_code.strip().upper()
    if hours not in BED_SUPPORTED_HORIZONS:
        raise UnsupportedHorizonError(
            f"Unsupported bed forecast horizon {hours}h. Supported: {BED_SUPPORTED_HORIZONS}."
        )
    if dept not in _department_id_map(db):
        raise InvalidDepartmentError(f"Unknown or unseeded department_code '{department_code}'.")

    issue_ts = _resolve_issue_timestamp(issue_timestamp)
    bundle = build_hospital_snapshot_bundle(
        db,
        snapshot_timestamp=issue_ts,
        reference_time=issue_ts,
    )
    op_state = bundle.department_bed_states.get(dept)
    if not op_state or int(op_state["total_capacity"]) <= 0:
        raise InvalidOperationalInputError(
            f"Department '{dept}' has no operational beds registered in PostgreSQL."
        )

    history_df, hist_meta = read_bed_occupancy_history_df(
        db, department_code=dept, end_timestamp=issue_ts
    )
    if hist_meta["row_count"] < MIN_HOURLY_BED_ROWS:
        raise InsufficientHistoryError(
            f"Insufficient bed_occupancy_history for '{dept}': found {hist_meta['row_count']} "
            f"UTC hourly rows, requires >= {MIN_HOURLY_BED_ROWS} consecutive hourly rows."
        )

    result = predict_bed_demand(
        department=dept,
        hours=hours,
        operational_state=op_state,
        history_df=history_df,
        issue_timestamp=issue_ts,
        model_dir=model_dir,
    )
    return _wrap_forecast_payload(
        result,
        freshness={
            **hist_meta,
            "snapshot_captured_at": op_state["captured_at"],
            "freshness_limit_hours": MAX_STALENESS_HOURS,
        },
        horizon_label=f"{hours}h",
    )


def generate_admission_forecast(
    db: Session,
    *,
    department_code: str,
    hours: int = 6,
    issue_timestamp: datetime | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Member 2 admission & incoming-request forecast strictly from PostgreSQL."""
    dept = department_code.strip().upper()
    if hours not in BED_SUPPORTED_HORIZONS:
        raise UnsupportedHorizonError(
            f"Unsupported admission forecast horizon {hours}h. Supported: {BED_SUPPORTED_HORIZONS}."
        )
    if dept not in _department_id_map(db):
        raise InvalidDepartmentError(f"Unknown or unseeded department_code '{department_code}'.")

    issue_ts = _resolve_issue_timestamp(issue_timestamp)
    bundle = build_hospital_snapshot_bundle(
        db,
        snapshot_timestamp=issue_ts,
        reference_time=issue_ts,
    )
    op_state = bundle.department_bed_states.get(dept)

    history_df, hist_meta = read_bed_occupancy_history_df(
        db, department_code=dept, end_timestamp=issue_ts
    )
    if hist_meta["row_count"] < MIN_HOURLY_BED_ROWS:
        raise InsufficientHistoryError(
            f"Insufficient bed_occupancy_history for admission forecast '{dept}': found "
            f"{hist_meta['row_count']} rows, requires >= {MIN_HOURLY_BED_ROWS} UTC hourly rows."
        )

    result = predict_admission_demand(
        department=dept,
        hours=hours,
        issue_timestamp=issue_ts,
        history_df=history_df,
        operational_state=op_state,
        model_dir=model_dir,
    )
    return _wrap_forecast_payload(
        result,
        freshness={
            **hist_meta,
            "snapshot_captured_at": op_state["captured_at"] if op_state else issue_ts.isoformat(),
            "freshness_limit_hours": MAX_STALENESS_HOURS,
        },
        horizon_label=f"{hours}h",
    )


def generate_staff_forecast(
    db: Session,
    *,
    department_code: str,
    role: str = "nurse",
    hours: int = 8,
    target_shift: str | None = None,
    issue_timestamp: datetime | None = None,
    staffing_policy: dict[str, Any] | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Member 2 8h-shift staff forecast strictly from PostgreSQL shift/bed history."""
    dept = department_code.strip().upper()
    role_norm = role.strip().lower()
    if role_norm not in SUPPORTED_ROLES:
        raise UnsupportedRoleError(
            f"Unsupported role '{role}'. Supported: {SUPPORTED_ROLES}."
        )
    if hours not in SUPPORTED_SHIFT_HORIZONS:
        raise UnsupportedHorizonError(
            f"Unsupported staff forecast horizon {hours}h. Supported: {SUPPORTED_SHIFT_HORIZONS}."
        )
    if dept not in _department_id_map(db):
        raise InvalidDepartmentError(f"Unknown or unseeded department_code '{department_code}'.")

    issue_ts = _resolve_issue_timestamp(issue_timestamp)
    bundle = build_hospital_snapshot_bundle(
        db,
        snapshot_timestamp=issue_ts,
        reference_time=issue_ts,
    )

    shift_df, shift_meta = read_staff_shift_history_df(
        db, department_code=dept, role=role_norm, end_timestamp=issue_ts
    )
    occ_df, occ_meta = read_bed_occupancy_history_df(
        db, department_code=dept, end_timestamp=issue_ts
    )
    if shift_meta["row_count"] == 0 or occ_meta["row_count"] < MIN_HOURLY_STAFF_CONTEXT_ROWS:
        raise InsufficientHistoryError(
            f"Insufficient history for staff forecast ({dept}, {role_norm}): "
            f"shift_rows={shift_meta['row_count']}, hourly_occ_rows={occ_meta['row_count']} "
            f"(requires completed shifts overlapping >= {MIN_HOURLY_STAFF_CONTEXT_ROWS}h occupancy history)."
        )

    dept_role_staff = [
        member
        for member in bundle.resource_snapshot.staff
        if member.department_code == dept and member.role == role_norm
    ]
    roster_by_shift: dict[str, int] = {"day": 0, "evening": 0, "night": 0}
    for member in dept_role_staff:
        roster_by_shift[member.home_shift] = roster_by_shift.get(member.home_shift, 0) + 1

    result = predict_staff_demand(
        department=dept,
        hours=hours,
        role=role_norm,
        target_shift=target_shift,
        issue_timestamp=issue_ts,
        shift_history_df=shift_df,
        hourly_occupancy_df=occ_df,
        operational_state={"roster_by_shift": roster_by_shift} if dept_role_staff else None,
        staffing_policy=staffing_policy,
        model_dir=model_dir,
    )
    warnings: list[str] = []
    if result.get("staffing_policy_status") == "policy_not_configured":
        warnings.append(
            "Staffing policy minimums not configured; predicted_staff_shortage is null."
        )

    return _wrap_forecast_payload(
        result,
        freshness={
            "row_count": shift_meta["row_count"],
            "hourly_occupancy_rows": occ_meta["row_count"],
            "latest_timestamp": shift_meta["latest_shift_end_utc"],
            "all_synthetic": bool(shift_meta["all_synthetic"] and occ_meta["all_synthetic"]),
            "data_sources": sorted(
                set(shift_meta["data_sources"]) | set(occ_meta["data_sources"])
            ),
            "freshness_limit_hours": MAX_SHIFT_STALENESS_HOURS,
        },
        horizon_label=f"{hours}h",
        warnings=warnings,
    )


def generate_inventory_forecast(
    db: Session,
    *,
    sku: str,
    days: int = 7,
    issue_timestamp: datetime | None = None,
    inventory_policy: dict[str, Any] | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Member 2 centralized-pool SKU consumption forecast strictly from PostgreSQL."""
    sku_norm = sku.strip().upper()
    if days not in SUPPORTED_INVENTORY_HORIZONS:
        raise UnsupportedHorizonError(
            f"Unsupported inventory forecast horizon {days}d. Supported: {SUPPORTED_INVENTORY_HORIZONS}."
        )

    item = db.scalar(select(InventoryItem).where(InventoryItem.sku == sku_norm))
    if item is None:
        raise InvalidSKUError(f"SKU '{sku}' was not found in inventory_items.")

    issue_ts = _resolve_issue_timestamp(issue_timestamp)
    cons_df, cons_meta = read_inventory_consumption_history_df(db, sku=sku_norm)
    occ_df, occ_meta = read_bed_occupancy_history_df(db, end_timestamp=issue_ts)

    if cons_meta["row_count"] == 0 or occ_df.empty:
        raise InsufficientHistoryError(
            f"Insufficient history for inventory forecast '{sku_norm}': "
            f"consumption_rows={cons_meta['row_count']}, occupancy_rows={occ_meta['row_count']} "
            f"(requires >= {MIN_DAILY_INVENTORY_ROWS} consecutive UTC daily rows)."
        )

    result = predict_hospital_inventory_demand(
        sku=sku_norm,
        days=days,
        issue_timestamp=issue_ts,
        consumption_history_df=cons_df,
        occupancy_history_df=occ_df,
        current_hospital_stock=int(item.quantity),
        reorder_threshold=int(item.reorder_threshold),
        unit=item.unit,
        inventory_policy=inventory_policy,
        model_dir=model_dir,
    )
    return _wrap_forecast_payload(
        result,
        freshness={
            "row_count": cons_meta["row_count"],
            "occupancy_rows": occ_meta["row_count"],
            "latest_timestamp": cons_meta["latest_date"],
            "all_synthetic": bool(cons_meta["all_synthetic"] and occ_meta["all_synthetic"]),
            "data_sources": sorted(
                set(cons_meta["data_sources"]) | set(occ_meta["data_sources"])
            ),
            "freshness_limit_days": MAX_INVENTORY_STALENESS_DAYS,
        },
        horizon_label=f"{days}d",
    )

