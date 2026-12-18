"""Stage 8 isolated tests for asynchronous SimPy digital twin service and routes."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock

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
    BedExtension,
    DepartmentExtension,
    EquipmentExtension,
    SimulationJobRecord,
    StaffExtension,
)
from backend.database.models import Bed, Department, EquipmentItem, StaffMember
from backend.database.seed import seed_database
from backend.main import app
from backend.services import simulation_service
from backend.services.ws_manager import ws_manager


@pytest.fixture()
def sim_client(monkeypatch: pytest.MonkeyPatch):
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
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    with TestingSession() as session:
        seed_database(session)
        depts = {d.code: d for d in session.query(Department).all()}
        ward_map = {"ER": "emergency", "MED": "general", "ICU": "icu", "SURG": "surgical", "PED": "pediatric"}
        for code, dept in depts.items():
            session.add(DepartmentExtension(department_id=dept.id, ward_type=ward_map[code]))
        for bed in session.query(Bed).all():
            session.add(BedExtension(bed_id=bed.id))
        for staff in session.query(StaffMember).all():
            session.add(
                StaffExtension(
                    staff_id=staff.id,
                    qualifications=["triage", "acls", "icu_cert"],
                    confirmed_available=(staff.availability_status != "on_leave"),
                    hours_worked_week_to_date=16.0,
                    max_weekly_hours=48.0,
                    last_shift_end_utc=datetime(2026, 12, 17, 15, 0, tzinfo=timezone.utc),
                    allowed_departments=list(depts.keys()),
                )
            )
        for eq in session.query(EquipmentItem).all():
            prefix = eq.asset_tag.split("-")[1]
            eq_type = {
                "VENT": "ventilator",
                "MON": "patient_monitor",
                "INF": "infusion_pump",
                "WCH": "wheelchair",
            }[prefix]
            session.add(
                EquipmentExtension(
                    equipment_id=eq.id,
                    equipment_type=eq_type,
                    is_portable=True,
                    transfer_setup_mins=10,
                    allowed_transfer_departments=list(depts.keys()),
                )
            )
        session.commit()

    def _override_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    current_role = {"role": "coordinator"}

    def _override_user() -> AuthenticatedUser:
        role = current_role["role"]
        return AuthenticatedUser(
            user_id=f"user-{role}",
            email=f"{role}@hospital.org",
            full_name=f"Stage 8 {role.title()}",
            role=role,
        )

    monkeypatch.setattr(ws_manager, "broadcast_json", AsyncMock())
    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_current_user] = _override_user

    with TestClient(app) as client:
        yield client, TestingSession, current_role
    app.dependency_overrides.clear()


def test_simulations_catalog_rbac_and_validation_guards(sim_client) -> None:
    """Enforce auth, RBAC (viewer 403), missing policy (422), and unknown scenario (404)."""
    client, _, current_role = sim_client

    saved = app.dependency_overrides.pop(get_current_user)
    try:
        assert client.get("/api/v1/simulations").status_code == 401
    finally:
        app.dependency_overrides[get_current_user] = saved

    cat = client.get("/api/v1/simulations")
    assert cat.status_code == 200
    body = cat.json()
    assert body["synthetic_only"] is True
    assert body["is_clinically_validated"] is False
    assert len(body["scenarios"]) == 10

    current_role["role"] = "viewer"
    assert (
        client.post(
            "/api/v1/simulations/run",
            json={"scenario_name": "normal_operations", "duration_hours": 2.0},
        ).status_code
        == 403
    )

    current_role["role"] = "coordinator"
    assert (
        client.post(
            "/api/v1/simulations/run",
            json={"scenario_name": "nonexistent_scenario", "duration_hours": 2.0},
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/v1/simulations/run",
            json={
                "scenario_name": "normal_operations",
                "duration_hours": 2.0,
                "policy_source": "caller_approved_policy",
            },
        ).status_code
        == 422
    )


def test_async_simpy_job_202_completion_and_duplicate_conflict(
    sim_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST returns 202 + job_id, background task completes SimPy on PG snapshot without DB mutation."""
    client, TestingSession, _ = sim_client

    # First verify duplicate queued/running job triggers 409 Conflict cleanly
    with TestingSession() as session:
        session.add(
            SimulationJobRecord(
                job_id="SIM-ACTIVE-1",
                scenario_name="emergency_surge",
                allocation_strategy="optimized",
                status="queued",
                requested_by="coordinator@hospital.org",
                config_payload={"snapshot_source": "postgresql", "compare_strategies": False},
                synthetic_only=True,
                is_clinically_validated=False,
            )
        )
        session.commit()

    dup = client.post(
        "/api/v1/simulations/run",
        json={
            "scenario_name": "emergency_surge",
            "duration_hours": 2.0,
            "allocation_strategy": "optimized",
            "snapshot_source": "postgresql",
            "compare_strategies": False,
        },
    )
    assert dup.status_code == 409

    # Run a fresh strategy comparison job asynchronously via FastAPI BackgroundTasks
    with TestingSession() as session:
        before_available = session.query(Bed).filter(Bed.status == "available").count()

    run_res = client.post(
        "/api/v1/simulations/run",
        json={
            "scenario_name": "normal_operations",
            "duration_hours": 3.0,
            "allocation_strategy": "optimized",
            "compare_strategies": True,
            "snapshot_source": "postgresql",
            "arrival_rate_multiplier": 1.25,
        },
    )
    assert run_res.status_code == 202
    job = run_res.json()
    assert job["executable"] is False
    assert job["synthetic_only"] is True
    assert job["is_clinically_validated"] is False

    # TestClient executes FastAPI BackgroundTasks immediately before returning from request context
    fetched = client.get(f"/api/v1/simulations/{job['job_id']}")
    assert fetched.status_code == 200
    done = fetched.json()
    assert done["status"] == "completed"
    assert done["result"]["mode"] == "strategy_comparison"
    assert "rule_based_baseline" in done["result"]
    assert "comparison_summary" in done["result"]
    assert done["result"]["metrics"]["total_incoming_requests"] >= 0
    assert done["result"]["executable"] is False

    # Operational database beds must remain completely untouched
    with TestingSession() as session:
        after_available = session.query(Bed).filter(Bed.status == "available").count()
        assert after_available == before_available


def test_simulation_failure_persists_sanitized_error(
    sim_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unhandled SimPy/execution error records status='failed' cleanly without crashing."""
    client, _, _ = sim_client

    def _boom(*args, **kwargs):
        raise RuntimeError("Simulated solver timeout in digital twin")

    monkeypatch.setattr(simulation_service, "run_scenario", _boom)

    res = client.post(
        "/api/v1/simulations/run",
        json={
            "scenario_name": "bed_shortage",
            "duration_hours": 2.0,
            "snapshot_source": "synthetic_dataset",
        },
    )
    assert res.status_code == 202
    job_id = res.json()["job_id"]

    status_res = client.get(f"/api/v1/simulations/{job_id}")
    assert status_res.status_code == 200
    assert status_res.json()["status"] == "failed"
    assert "Simulated solver timeout" in status_res.json()["error_message"]

