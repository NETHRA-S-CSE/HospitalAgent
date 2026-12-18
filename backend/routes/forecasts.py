"""Authenticated REST routes for Member 2 ML demand forecasting."""

from __future__ import annotations

from datetime import datetime
from typing import Callable, TypeVar

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.auth.dependencies import AuthenticatedUser, get_current_user
from backend.database.connection import get_db
from backend.schemas.forecasts import (
    AdmissionForecastResponse,
    BedForecastResponse,
    InventoryForecastResponse,
    StaffForecastResponse,
)
from backend.services.forecast_service import (
    generate_admission_forecast,
    generate_bed_forecast,
    generate_inventory_forecast,
    generate_staff_forecast,
)
from backend.services.snapshot_builder_service import SnapshotValidationError
from intelligence.forecasting.bed_forecast import (
    InsufficientHistoryError,
    InvalidCapacityError,
    InvalidDepartmentError,
    InvalidOperationalInputError,
    MissingModelArtifactError,
    StaleOperationalInputError,
    UnsupportedHorizonError,
)
from intelligence.forecasting.inventory_forecast import (
    InvalidInventoryPolicyError,
    InvalidInventoryUnitError,
    InvalidSKUError,
)
from intelligence.forecasting.staff_forecast import (
    InvalidStaffingPolicyError,
    UnsupportedRoleError,
)
from intelligence.optimization.schemas import StaleSnapshotError

T = TypeVar("T")

router = APIRouter(prefix="/api/v1/forecasts", tags=["Forecasts"])


def _execute_forecast(fn: Callable[[], T]) -> T:
    """Translate Member 2 / Snapshot validation errors into documented HTTP statuses."""
    try:
        return fn()
    except MissingModelArtifactError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"MODEL_ARTIFACT_MISSING: {exc}",
        ) from exc
    except (StaleOperationalInputError, StaleSnapshotError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"STALE_OPERATIONAL_STATE: {exc}",
        ) from exc
    except InsufficientHistoryError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"INSUFFICIENT_HISTORY: {exc}",
        ) from exc
    except UnsupportedHorizonError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"INVALID_HORIZON: {exc}",
        ) from exc
    except UnsupportedRoleError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"INVALID_ROLE: {exc}",
        ) from exc
    except InvalidCapacityError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"INVALID_STATE_SUM: {exc}",
        ) from exc
    except (InvalidStaffingPolicyError, InvalidInventoryPolicyError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"INVALID_POLICY: {exc}",
        ) from exc
    except (
        InvalidDepartmentError,
        InvalidSKUError,
        InvalidInventoryUnitError,
        InvalidOperationalInputError,
        SnapshotValidationError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"INVALID_INPUT: {exc}",
        ) from exc


@router.get("/beds", response_model=BedForecastResponse)
def get_bed_forecast(
    department_code: str = Query(default="ER", description="Department code (ER, MED, ICU, SURG, PED)"),
    hours: int = Query(default=6, description="Supported bed horizons: 1, 6, 12, 24"),
    issue_timestamp: datetime | None = Query(default=None, description="Optional UTC ISO-8601 issue timestamp"),
    _current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Return short-horizon (1h/6h/12h/24h) XGBoost bed occupancy & overflow forecast."""
    return _execute_forecast(
        lambda: generate_bed_forecast(
            db,
            department_code=department_code,
            hours=hours,
            issue_timestamp=issue_timestamp,
        )
    )


@router.get("/admissions", response_model=AdmissionForecastResponse)
def get_admission_forecast(
    department_code: str = Query(default="ER", description="Department code (ER, MED, ICU, SURG, PED)"),
    hours: int = Query(default=6, description="Supported admission horizons: 1, 6, 12, 24"),
    issue_timestamp: datetime | None = Query(default=None, description="Optional UTC ISO-8601 issue timestamp"),
    _current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Return cumulative (1h/6h/12h/24h) XGBoost admission & incoming-request forecast."""
    return _execute_forecast(
        lambda: generate_admission_forecast(
            db,
            department_code=department_code,
            hours=hours,
            issue_timestamp=issue_timestamp,
        )
    )


@router.get("/staff", response_model=StaffForecastResponse)
def get_staff_forecast(
    department_code: str = Query(default="ER", description="Department code (ER, MED, ICU, SURG, PED)"),
    role: str = Query(default="nurse", description="Staff role: doctor, nurse, support"),
    hours: int = Query(default=8, description="Supported shift horizons: 8, 16, 24"),
    target_shift: str | None = Query(default=None, description="Optional day, evening, or night"),
    issue_timestamp: datetime | None = Query(default=None, description="Optional UTC ISO-8601 issue timestamp"),
    _current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Return 8h-shift (8h/16h/24h) XGBoost staff attendance, workload, and slot forecast."""
    return _execute_forecast(
        lambda: generate_staff_forecast(
            db,
            department_code=department_code,
            role=role,
            hours=hours,
            target_shift=target_shift,
            issue_timestamp=issue_timestamp,
        )
    )


@router.get("/inventory", response_model=InventoryForecastResponse)
def get_inventory_forecast(
    sku: str = Query(default="SUP-GLV-001", description="Inventory SKU (e.g., SUP-GLV-001)"),
    days: int = Query(default=7, description="Supported inventory horizons in days: 1, 3, 7"),
    issue_timestamp: datetime | None = Query(default=None, description="Optional UTC ISO-8601 issue timestamp"),
    _current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Return centralized-pool (1d/3d/7d) XGBoost SKU consumption & reorder forecast."""
    return _execute_forecast(
        lambda: generate_inventory_forecast(
            db,
            sku=sku,
            days=days,
            issue_timestamp=issue_timestamp,
        )
    )
