"""Stage 4 isolated tests for backend forecast_service and /api/v1/forecasts/* routes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.auth.dependencies import AuthenticatedUser, get_current_user
from backend.database import auth_models  # noqa: F401
from backend.database import integration_models  # noqa: F401
from backend.database.connection import Base, get_db
from backend.database.integration_models import (
    BedOccupancyHistory,
    InventoryConsumptionHistory,
    StaffShiftHistory,
)
from backend.database.models import Bed, Department, InventoryItem
from backend.database.seed import seed_database
from backend.main import app


def _test_db_factory():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_conn, _conn_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)


@pytest.fixture()
def forecast_client():
    SessionLocal = _test_db_factory()
    with SessionLocal() as seed_session:
        seed_database(seed_session)

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    def _override_user() -> AuthenticatedUser:
        return AuthenticatedUser(
            user_id="user-forecast-test",
            email="coord@hospital.org",
            full_name="Forecast Coordinator",
            role="coordinator",
        )

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_current_user] = _override_user
    with TestClient(app) as client:
        yield client, SessionLocal
    app.dependency_overrides.clear()


def _seed_hourly_bed_history(session, *, dept_code: str, dept_id: int, end_ts: datetime, hours: int = 180) -> None:
    start_ts = end_ts - timedelta(hours=hours - 1)
    for offset in range(hours):
        ts = start_ts + timedelta(hours=offset)
        session.add(
            BedOccupancyHistory(
                timestamp=ts,
                department_id=dept_id,
                department_code=dept_code,
                total_capacity=20,
                occupied_beds=12,
                available_beds=6,
                reserved_beds=1,
                maintenance_beds=1,
                occupancy_rate_pct=60.0,
                admissions_count=2,
                discharges_count=1,
                unmet_bed_demand=0,
                emergency_arrivals_count=1,
                is_weekend=ts.weekday() >= 5,
                surge_active=False,
                data_source="synthetic_dataset",
                is_synthetic=True,
            )
        )


def test_forecasts_require_auth_and_fail_cleanly_when_history_missing(forecast_client) -> None:
    """Missing history returns 422 INSUFFICIENT_HISTORY; unauthenticated requests return 401."""
    client, _ = forecast_client

    for ep in (
        "/api/v1/forecasts/beds?department_code=ER&hours=6",
        "/api/v1/forecasts/admissions?department_code=ER&hours=6",
        "/api/v1/forecasts/staff?department_code=ER&role=nurse&hours=8",
        "/api/v1/forecasts/inventory?sku=SUP-GLV-001&days=7",
    ):
        resp = client.get(ep)
        assert resp.status_code == 422, f"Expected 422 for empty history on {ep}, got {resp.text}"
        assert "INSUFFICIENT_HISTORY" in resp.json()["detail"]

    # Auth required
    app.dependency_overrides.pop(get_current_user, None)
    unauth = client.get("/api/v1/forecasts/beds?department_code=ER&hours=6")
    assert unauth.status_code == 401


def test_forecasts_reject_unsupported_horizons_and_naive_timestamps(forecast_client) -> None:
    """Unsupported horizons (e.g., 7-day bed forecast) and naive timestamps fail with 422."""
    client, _ = forecast_client

    bad_bed = client.get("/api/v1/forecasts/beds?department_code=ER&hours=168")
    assert bad_bed.status_code == 422
    assert "INVALID_HORIZON" in bad_bed.json()["detail"]

    bad_staff = client.get("/api/v1/forecasts/staff?department_code=ER&role=nurse&hours=12")
    assert bad_staff.status_code == 422
    assert "INVALID_HORIZON" in bad_staff.json()["detail"]

    bad_inv = client.get("/api/v1/forecasts/inventory?sku=SUP-GLV-001&days=14")
    assert bad_inv.status_code == 422
    assert "INVALID_HORIZON" in bad_inv.json()["detail"]

    naive_ts = client.get("/api/v1/forecasts/beds?department_code=ER&hours=6&issue_timestamp=2026-12-18T09:00:00")
    assert naive_ts.status_code == 422
    assert "INVALID_INPUT" in naive_ts.json()["detail"]


def test_bed_and_admission_forecasts_with_utc_history(forecast_client) -> None:
    """Valid >=169h UTC bed history produces valid Member 2 XGBoost bed & admission forecasts."""
    client, SessionLocal = forecast_client
    issue_ts = datetime(2026, 12, 18, 9, 0, tzinfo=timezone.utc)

    with SessionLocal() as session:
        er = session.query(Department).filter_by(code="ER").one()
        _seed_hourly_bed_history(session, dept_code="ER", dept_id=er.id, end_ts=issue_ts, hours=175)
        session.commit()

    bed_resp = client.get(
        "/api/v1/forecasts/beds",
        params={"department_code": "ER", "hours": 6, "issue_timestamp": issue_ts.isoformat()},
    )
    assert bed_resp.status_code == 200, bed_resp.text
    bed_data = bed_resp.json()
    assert bed_data["department_code"] == "ER"
    assert bed_data["forecast_hours"] == 6
    assert bed_data["horizon_label"] == "6h"
    assert bed_data["total_capacity"] == 3  # ER seeded operational capacity (3 beds)
    assert 0 <= bed_data["predicted_occupied_beds"] <= 3
    assert bed_data["history_is_synthetic"] is True
    assert bed_data["synthetic_only"] is True
    assert bed_data["is_clinically_validated"] is False
    assert bed_data["history_row_count"] == 175

    adm_resp = client.get(
        "/api/v1/forecasts/admissions",
        params={"department_code": "ER", "hours": 12, "issue_timestamp": issue_ts.isoformat()},
    )
    assert adm_resp.status_code == 200, adm_resp.text
    adm_data = adm_resp.json()
    assert adm_data["department_code"] == "ER"
    assert adm_data["forecast_hours"] == 12
    assert adm_data["predicted_admissions"] <= adm_data["predicted_incoming_requests"]
    assert adm_data["synthetic_only"] is True

    # Stale timestamp (> 2h beyond latest history) returns 409 STALE_OPERATIONAL_STATE
    stale_ts = issue_ts + timedelta(hours=5)
    stale_resp = client.get(
        "/api/v1/forecasts/beds",
        params={"department_code": "ER", "hours": 6, "issue_timestamp": stale_ts.isoformat()},
    )
    assert stale_resp.status_code == 409
    assert "STALE_OPERATIONAL_STATE" in stale_resp.json()["detail"]


def test_staff_and_inventory_forecasts_with_utc_history(forecast_client) -> None:
    """Staff (8h/16h/24h) and centralized Inventory (1d/3d/7d) forecasts execute cleanly."""
    client, SessionLocal = forecast_client
    issue_ts = datetime(2026, 12, 18, 8, 0, tzinfo=timezone.utc)  # completed shift ended 07:00 UTC

    with SessionLocal() as session:
        depts = {d.code: d.id for d in session.query(Department).all()}
        for code, did in depts.items():
            # 36 days hourly so 35-day inventory history also has matching daily occupancy context
            _seed_hourly_bed_history(session, dept_code=code, dept_id=did, end_ts=issue_ts, hours=36 * 24)

        # Seed >= 25 prior completed 8h shifts for ER nurses ending cleanly at 2026-12-18 07:00 UTC
        latest_shift_end = datetime(2026, 12, 18, 7, 0, tzinfo=timezone.utc)
        for s_idx in range(24):
            end_s = latest_shift_end - timedelta(hours=8 * s_idx)
            start_s = end_s - timedelta(hours=8)
            hour_map = {7: "day", 15: "evening", 23: "night"}
            shift_cat = hour_map[start_s.hour]
            session.add(
                StaffShiftHistory(
                    shift_date=start_s.date(),
                    department_id=depts["ER"],
                    department_code="ER",
                    employee_code="NRS-201",
                    role="nurse",
                    shift=shift_cat,
                    shift_start_utc=start_s,
                    shift_end_utc=end_s,
                    shift_duration_hours=8.0,
                    availability_status="on_duty",
                    is_absent=False,
                    workload_score=70.0,
                    patients_assigned=3,
                    data_source="synthetic_dataset",
                    is_synthetic=True,
                )
            )

        inv = session.query(InventoryItem).filter_by(sku="SUP-GLV-001").one()
        start_day = issue_ts.date() - timedelta(days=34)
        for day_off in range(35):
            d_val = start_day + timedelta(days=day_off)
            for code, did in depts.items():
                session.add(
                    InventoryConsumptionHistory(
                        date=d_val,
                        department_id=did,
                        department_code=code,
                        inventory_item_id=inv.id,
                        sku="SUP-GLV-001",
                        opening_stock=450,
                        quantity_consumed=12,
                        restocked_quantity=0,
                        closing_stock=438,
                        unit="boxes",
                        reorder_triggered=False,
                        data_source="synthetic_dataset",
                        is_synthetic=True,
                    )
                )
        session.commit()

    staff_resp = client.get(
        "/api/v1/forecasts/staff",
        params={
            "department_code": "ER",
            "role": "nurse",
            "hours": 8,
            "issue_timestamp": issue_ts.isoformat(),
        },
    )
    assert staff_resp.status_code == 200, staff_resp.text
    staff_data = staff_resp.json()
    assert staff_data["department_code"] == "ER"
    assert staff_data["role"] == "nurse"
    assert staff_data["forecast_hours"] == 8
    assert staff_data["staffing_policy_status"] == "policy_not_configured"
    assert staff_data["predicted_staff_shortage"] is None

    inv_resp = client.get(
        "/api/v1/forecasts/inventory",
        params={"sku": "SUP-GLV-001", "days": 7, "issue_timestamp": issue_ts.isoformat()},
    )
    assert inv_resp.status_code == 200, inv_resp.text
    inv_data = inv_resp.json()
    assert inv_data["scope"] == "hospital_centralized_pool"
    assert inv_data["sku"] == "SUP-GLV-001"
    assert inv_data["forecast_days"] == 7
    assert inv_data["unit"] == "boxes"
    assert len(inv_data["by_department"]) == 5


def test_missing_model_artifact_maps_to_503(monkeypatch, forecast_client) -> None:
    """Missing .ubj/.joblib artifacts produce clear 503 MODEL_ARTIFACT_MISSING."""
    client, SessionLocal = forecast_client
    issue_ts = datetime(2026, 12, 18, 9, 0, tzinfo=timezone.utc)
    with SessionLocal() as session:
        er = session.query(Department).filter_by(code="ER").one()
        _seed_hourly_bed_history(session, dept_code="ER", dept_id=er.id, end_ts=issue_ts, hours=175)
        session.commit()

    monkeypatch.setattr(
        "intelligence.forecasting.bed_forecast.DEFAULT_MODEL_DIR",
        Path("/tmp/nonexistent_hospital_agent_models"),
    )
    resp = client.get(
        "/api/v1/forecasts/beds",
        params={"department_code": "ER", "hours": 6, "issue_timestamp": issue_ts.isoformat()},
    )
    assert resp.status_code == 503
    assert "MODEL_ARTIFACT_MISSING" in resp.json()["detail"]
