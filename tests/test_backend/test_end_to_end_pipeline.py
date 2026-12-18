"""Stage 8 End-to-End Integration Test across Agents -> ML/OR-Tools -> Approval -> DB -> SimPy."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.auth.dependencies import AuthenticatedUser, get_current_user
from backend.database import auth_models  # noqa: F401
from backend.database import connection as db_connection
from backend.database import integration_models  # noqa: F401
from backend.database.connection import Base, get_db
from backend.database.integration_models import (
    AgentRunRecord,
    BedExtension,
    BedOccupancyHistory,
    DepartmentExtension,
    EquipmentExtension,
    ResourceCommitment,
    SimulationJobRecord,
    StaffExtension,
    StaffShiftHistory,
)
from backend.database.models import (
    ApprovalAction,
    AuditLog,
    Bed,
    Department,
    EquipmentItem,
    StaffMember,
)
from backend.database.seed import seed_database
from backend.main import app
from backend.services.ws_manager import ws_manager


@pytest.fixture()
def e2e_client(monkeypatch: pytest.MonkeyPatch):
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

    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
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
                    last_shift_end_utc=now_utc - timedelta(hours=16),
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

        # Seed congested UTC bed occupancy & aligned 8h UTC shifts for ER
        er = depts["ER"]
        start_ts = now_utc - timedelta(hours=287)
        for offset in range(288):
            ts = start_ts + timedelta(hours=offset)
            session.add(
                BedOccupancyHistory(
                    timestamp=ts,
                    department_id=er.id,
                    department_code="ER",
                    total_capacity=20,
                    occupied_beds=19,
                    available_beds=1,
                    reserved_beds=0,
                    maintenance_beds=0,
                    occupancy_rate_pct=95.0,
                    admissions_count=5,
                    discharges_count=1,
                    unmet_bed_demand=3,
                    emergency_arrivals_count=5,
                    is_weekend=ts.weekday() >= 5,
                    surge_active=True,
                    data_source="synthetic_dataset",
                    is_synthetic=True,
                )
            )

        shifted_hour = (now_utc.hour - 7) % 24
        latest_shift_end = now_utc - timedelta(hours=(shifted_hour % 8))
        shift_names = {7: "day", 15: "evening", 23: "night"}
        for idx in range(30):
            s_end = latest_shift_end - timedelta(hours=idx * 8)
            s_start = s_end - timedelta(hours=8)
            for r_idx, role in enumerate(("doctor", "nurse", "support")):
                session.add(
                    StaffShiftHistory(
                        shift_date=s_start.date(),
                        shift_start_utc=s_start,
                        shift_end_utc=s_end,
                        department_id=er.id,
                        department_code="ER",
                        employee_code=f"ER-{role[:3].upper()}-{r_idx + 1}",
                        role=role,
                        shift=shift_names[s_start.hour],
                        shift_duration_hours=8.0,
                        availability_status="on_duty",
                        is_absent=False,
                        workload_score=88.0,
                        patients_assigned=6,
                        data_source="synthetic_dataset",
                        is_synthetic=True,
                    )
                )
        session.commit()

    def _override_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    current_user = {"role": "coordinator", "email": "coord@hospital.org", "id": "coord-1"}

    def _override_user() -> AuthenticatedUser:
        return AuthenticatedUser(
            user_id=current_user["id"],
            email=current_user["email"],
            full_name="E2E Tester",
            role=current_user["role"],
        )

    ws_spy = AsyncMock()
    monkeypatch.setattr(db_connection, "SessionLocal", TestingSession)
    monkeypatch.setattr(ws_manager, "broadcast_json", ws_spy)
    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_current_user] = _override_user

    with TestClient(app) as client:
        yield client, TestingSession, current_user, ws_spy
    app.dependency_overrides.clear()


def test_full_end_to_end_agent_optimization_approval_execution_and_digital_twin(e2e_client) -> None:
    """Exercise the full workflow:
    Agent Analysis (M1+M2) -> Staged Non-Executable Approval -> RBAC Guard ->
    Manager Approval & DB Revalidation -> Commitment Execution -> Audit Log ->
    Async Digital Twin SimPy Verification.
    """
    client, TestingSession, current_user, ws_spy = e2e_client

    # 1. Coordinator invokes Stage 7 BedAgent (ER surge with congested history -> stages bed proposal)
    analyze_res = client.post(
        "/api/v1/agents/analyze",
        json={
            "department_code": "ER",
            "agent_scope": "bed_agent",
            "event_type": "emergency_surge",
            "forecast_hours": 24,
            "description": "End-to-end verification of Member 1 -> Member 2 -> Approval -> DB pipeline",
            "use_groq_reasoning": False,
        },
    )
    assert analyze_res.status_code == 200
    analyze_body = analyze_res.json()
    assert analyze_body["executable"] is False
    assert len(analyze_body["runs"]) == 1
    assert analyze_body["runs"][0]["agent_name"] == "bed_agent"

    # Also test explicit Stage 5 Emergency optimization bundle to guarantee multi-resource approval path
    now = datetime.now(timezone.utc)
    start_utc = (now + timedelta(minutes=15)).isoformat()
    end_utc = (now + timedelta(hours=3)).isoformat()
    opt_res = client.post(
        "/api/v1/optimization/run",
        json={
            "operation_type": "emergency",
            "allow_synthetic_demo_policy": True,
            "fulfillment_mode": "strict",
            "snapshot_timestamp": now.isoformat(),
            "reference_time": now.isoformat(),
            "emergency_requests": [
                {
                    "request_id": "REQ-E2E-EMERG-1",
                    "patient_id": "PAT-E2E-1",
                    "department_code": "ER",
                    "start_time": start_utc,
                    "end_time": end_utc,
                    "requires_bed": True,
                    "required_ward_types": ["emergency"],
                    "required_staff_roles": {"support": 1},
                    "required_equipment_types": {"ventilator": 1},
                }
            ],
        },
    )
    assert opt_res.status_code == 200, opt_res.text
    opt_body = opt_res.json()
    approval_id = opt_body["approval_action"]["id"]
    assert opt_body["approval_action"]["status"] == "pending"
    assert opt_body["approval_action"]["proposed_payload"]["executable"] is False

    # 2. Coordinator is strictly blocked (403) from approving proposals
    denied = client.post(
        f"/api/v1/approvals/{approval_id}/decision",
        json={"decision": "approve", "review_note": "Coordinator self-approval attempt"},
    )
    assert denied.status_code == 403

    # 3. Authorized operations_manager approves -> Stage 6 revalidates & executes atomically
    current_user["role"] = "operations_manager"
    current_user["email"] = "ops-manager@hospital.org"
    current_user["id"] = "ops-1"

    decision_res = client.post(
        f"/api/v1/approvals/{approval_id}/decision",
        json={"decision": "approve", "review_note": "Revalidated ER emergency bundle"},
    )
    assert decision_res.status_code == 200
    decision_body = decision_res.json()
    assert decision_body["revalidation_passed"] is True
    assert decision_body["executed"] is True
    assert decision_body["approval"]["reviewed_by"] == "ops-manager@hospital.org"
    assert decision_body["audit_log"]["actor"] == "ops-manager@hospital.org"

    # 4. Duplicate approval attempt is blocked cleanly with 409 Conflict
    dup = client.post(
        f"/api/v1/approvals/{approval_id}/decision",
        json={"decision": "approve", "review_note": "Duplicate execution attempt"},
    )
    assert dup.status_code == 409

    # 5. Trigger Stage 8 Digital Twin Simulation on the updated live PostgreSQL/SQLite state
    sim_res = client.post(
        "/api/v1/simulations/run",
        json={
            "scenario_name": "emergency_surge",
            "duration_hours": 3.0,
            "allocation_strategy": "optimized",
            "snapshot_source": "postgresql",
        },
    )
    assert sim_res.status_code == 202
    job_id = sim_res.json()["job_id"]

    job_res = client.get(f"/api/v1/simulations/{job_id}")
    assert job_res.status_code == 200
    assert job_res.json()["status"] == "completed"
    assert job_res.json()["executable"] is False
    assert job_res.json()["is_clinically_validated"] is False

    # 6. Verify persistent state & audit logs
    with TestingSession() as session:
        assert session.query(AgentRunRecord).count() >= 1
        assert session.query(ResourceCommitment).filter(
            ResourceCommitment.approval_action_id == approval_id
        ).count() >= 1
        assert session.query(SimulationJobRecord).filter(
            SimulationJobRecord.job_id == job_id
        ).one().status == "completed"
        assert session.query(AuditLog).filter(
            AuditLog.action_type == "approval_approved"
        ).count() >= 1

    assert ws_spy.await_count >= 2
