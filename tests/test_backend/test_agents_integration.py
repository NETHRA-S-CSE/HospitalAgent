"""Stage 7 isolated tests for Member 1 agent orchestration adapters, persistence, and routes."""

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
from backend.database import integration_models  # noqa: F401
from backend.database.connection import Base, get_db
from backend.database.integration_models import (
    AgentRunRecord,
    BedExtension,
    BedOccupancyHistory,
    DepartmentExtension,
    EquipmentExtension,
    InventoryConsumptionHistory,
    StaffExtension,
    StaffShiftHistory,
)
from backend.database.models import (
    ApprovalAction,
    AuditLog,
    Bed,
    Department,
    EquipmentItem,
    InventoryItem,
    StaffMember,
)
from backend.database.seed import seed_database
from backend.main import app
from backend.services.ws_manager import ws_manager


@pytest.fixture()
def agent_client(monkeypatch: pytest.MonkeyPatch):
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
            full_name=f"Stage 7 {role.title()}",
            role=role,
        )

    monkeypatch.setattr(ws_manager, "broadcast_json", AsyncMock())
    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_current_user] = _override_user

    with TestClient(app) as client:
        yield client, TestingSession, current_role
    app.dependency_overrides.clear()


def _seed_congested_history(session, *, dept_code: str, dept_id: int, end_ts: datetime) -> None:
    """Seed UTC bed occupancy & staff shift history aligned with Member 2 requirements."""
    start_ts = end_ts - timedelta(hours=287)
    for offset in range(288):
        ts = start_ts + timedelta(hours=offset)
        session.add(
            BedOccupancyHistory(
                timestamp=ts,
                department_id=dept_id,
                department_code=dept_code,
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

    # Seed 30 completed 8h UTC shifts cleanly aligned to 07:00, 15:00, 23:00 UTC
    # finishing at the latest completed 8h boundary <= end_ts (required >= 22 by M2)
    shifted_hour = (end_ts.hour - 7) % 24
    latest_completed_shift_end = end_ts.replace(minute=0, second=0, microsecond=0) - timedelta(
        hours=(shifted_hour % 8)
    )
    shift_names = {7: "day", 15: "evening", 23: "night"}
    for shift_idx in range(30):
        s_end = latest_completed_shift_end - timedelta(hours=shift_idx * 8)
        s_start = s_end - timedelta(hours=8)
        shift_name = shift_names[s_start.hour]
        for role_idx, role in enumerate(("doctor", "nurse", "support")):
            session.add(
                StaffShiftHistory(
                    shift_date=s_start.date(),
                    shift_start_utc=s_start,
                    shift_end_utc=s_end,
                    department_id=dept_id,
                    department_code=dept_code,
                    employee_code=f"{dept_code[:2]}-{role[:3].upper()}-{role_idx + 1}",
                    role=role,
                    shift=shift_name,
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


def test_agent_activity_reports_explicit_capabilities_and_requires_auth(agent_client) -> None:
    """GET /api/v1/agents/activity enforces auth and separates ready vs deferred modules."""
    client, _, _ = agent_client

    saved_override = app.dependency_overrides.pop(get_current_user)
    try:
        unauth = client.get("/api/v1/agents/activity")
        assert unauth.status_code == 401
    finally:
        app.dependency_overrides[get_current_user] = saved_override

    res = client.get("/api/v1/agents/activity")
    assert res.status_code == 200
    body = res.json()
    assert body["synthetic_only"] is True
    assert body["recent_runs"] == []

    cap_map = {item["agent_key"]: item for item in body["capabilities"]}
    assert cap_map["emergency_capacity_assessor"]["status"] == "implemented_deterministic"
    for implemented_key in (
        "orchestrator",
        "bed_agent",
        "staff_agent",
        "emergency_agent",
        "equipment_agent",
        "inventory_agent",
        "patient_flow_agent",
        "policy_rag",
    ):
        assert cap_map[implemented_key]["status"] == "implemented"


def test_analyze_agents_rbac_and_insufficient_history_handling(agent_client) -> None:
    """Viewers get 403; coordinators execute real Member 1 nodes cleanly when history is absent."""
    client, TestingSession, current_role = agent_client

    current_role["role"] = "viewer"
    denied = client.post(
        "/api/v1/agents/analyze",
        json={"department_code": "ER", "agent_scope": "both", "forecast_hours": 24},
    )
    assert denied.status_code == 403

    current_role["role"] = "coordinator"
    res = client.post(
        "/api/v1/agents/analyze",
        json={
            "department_code": "ER",
            "agent_scope": "both",
            "event_type": "resource_check",
            "shift": "day",
            "forecast_hours": 24,
            "use_groq_reasoning": True,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["executable"] is False
    assert body["synthetic_only"] is True
    assert len(body["runs"]) == 2
    assert {r["agent_name"] for r in body["runs"]} == {"bed_agent", "staff_agent"}
    assert all(r["outcome"] == "insufficient_data" for r in body["runs"])
    assert body["staged_approval_ids"] == []

    with TestingSession() as session:
        assert session.query(AgentRunRecord).count() == 2
        audit = session.query(AuditLog).filter(AuditLog.action_type == "agent_analysis_executed").one()
        assert audit.actor == "coordinator@hospital.org"


def test_analyze_agents_with_utc_history_runs_member1_and_stages_approvals(agent_client) -> None:
    """With UTC history present, BedAgent & StaffAgent use M2 forecasts/optimizers and persist non-executable proposals."""
    client, TestingSession, current_role = agent_client
    current_role["role"] = "coordinator"

    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    with TestingSession() as session:
        er = session.query(Department).filter(Department.code == "ER").one()
        _seed_congested_history(session, dept_code="ER", dept_id=er.id, end_ts=now_utc)

    res = client.post(
        "/api/v1/agents/analyze",
        json={
            "department_code": "ER",
            "agent_scope": "both",
            "event_type": "emergency_surge",
            "shift": "day",
            "forecast_hours": 24,
            "description": "Synthetic ER surge check for Stage 7 verification",
            "use_groq_reasoning": False,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["executable"] is False
    assert len(body["runs"]) == 2

    by_agent = {r["agent_name"]: r for r in body["runs"]}
    assert by_agent["bed_agent"]["outcome"] in {
        "no_shortage",
        "shortage_detected",
        "synthetic_plan_review",
        "optimization_infeasible",
    }
    assert by_agent["staff_agent"]["outcome"] in {
        "no_shortage",
        "shortage_detected",
        "synthetic_plan_review",
        "optimization_infeasible",
    }
    assert len(by_agent["bed_agent"]["traces"]) >= 2
    assert len(by_agent["staff_agent"]["traces"]) >= 2
    assert by_agent["bed_agent"]["findings"][0]["department_code"] == "ER"

    # Activity GET returns persisted runs sorted newest-first
    activity = client.get("/api/v1/agents/activity")
    assert activity.status_code == 200
    assert len(activity.json()["recent_runs"]) == 2

    # If optimizer staged proposals, they remain pending and non-executable until Stage 6 approval
    with TestingSession() as session:
        staged = session.query(ApprovalAction).filter(ApprovalAction.id.in_(body["staged_approval_ids"])).all()
        for approval in staged:
            assert approval.status == "pending"
            assert approval.proposed_payload["executable"] is False
            assert approval.proposed_payload["requires_human_approval"] is True


def test_analyze_agents_rejects_mismatched_scope_or_unknown_department(agent_client) -> None:
    """Reject unknown department codes and domain/event mismatches cleanly with 422."""
    client, _, current_role = agent_client
    current_role["role"] = "coordinator"

    unknown_dept = client.post(
        "/api/v1/agents/analyze",
        json={"department_code": "ZZZ", "agent_scope": "bed_agent", "forecast_hours": 6},
    )
    assert unknown_dept.status_code == 422

    mismatch = client.post(
        "/api/v1/agents/analyze",
        json={
            "department_code": "ER",
            "agent_scope": "bed_agent",
            "event_type": "staff_shortage",
            "forecast_hours": 8,
        },
    )
    assert mismatch.status_code == 422


def _seed_inventory_history(session, *, days: int = 36, end_ts: datetime) -> None:
    """Seed consecutive UTC daily inventory & bed history required by Member 2 SKU models."""
    start_day = end_ts.date() - timedelta(days=days - 1)
    depts = list(session.query(Department).order_by(Department.code.asc()).all())
    items = list(session.query(InventoryItem).order_by(InventoryItem.id.asc()).all())
    existing_occ = {
        (c, (t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)))
        for c, t in session.query(BedOccupancyHistory.department_code, BedOccupancyHistory.timestamp).all()
    }
    for d in depts:
        for day_off in range(days):
            ts = datetime.combine(start_day + timedelta(days=day_off), datetime.min.time(), tzinfo=timezone.utc)
            if (d.code, ts) not in existing_occ:
                session.add(
                    BedOccupancyHistory(
                        timestamp=ts,
                        department_id=d.id,
                        department_code=d.code,
                        total_capacity=20,
                        occupied_beds=15,
                        available_beds=4,
                        reserved_beds=1,
                        maintenance_beds=0,
                        occupancy_rate_pct=75.0,
                        admissions_count=3,
                        discharges_count=2,
                        unmet_bed_demand=0,
                        emergency_arrivals_count=2,
                        is_weekend=ts.weekday() >= 5,
                        surge_active=False,
                        data_source="synthetic_dataset",
                        is_synthetic=True,
                    )
                )
    for day_off in range(days):
        d_val = start_day + timedelta(days=day_off)
        for item in items:
            for d in depts:
                session.add(
                    InventoryConsumptionHistory(
                        date=d_val,
                        department_id=d.id,
                        department_code=d.code,
                        inventory_item_id=item.id,
                        sku=item.sku,
                        opening_stock=max(100, item.reorder_threshold * 3),
                        quantity_consumed=8,
                        restocked_quantity=20 if day_off % 7 == 0 else 0,
                        closing_stock=max(20, item.quantity),
                        unit=item.unit,
                        reorder_triggered=item.quantity <= item.reorder_threshold,
                        data_source="synthetic_dataset",
                        is_synthetic=True,
                    )
                )
    session.commit()


def test_orchestrator_runs_emergency_equipment_inventory_flow_and_policy_rag(agent_client) -> None:
    """HospitalOrchestrator executes newly completed agents and retrieves ChromaDB Policy RAG citations."""
    client, TestingSession, current_role = agent_client
    current_role["role"] = "coordinator"

    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    with TestingSession() as session:
        er = session.query(Department).filter(Department.code == "ER").one()
        _seed_congested_history(session, dept_code="ER", dept_id=er.id, end_ts=now_utc)
        _seed_inventory_history(session, days=36, end_ts=now_utc)

    # 1. Orchestrator + EmergencySurge + Policy RAG
    emg_res = client.post(
        "/api/v1/agents/analyze",
        json={
            "department_code": "ER",
            "agent_scope": "orchestrator",
            "event_type": "emergency_surge",
            "shift": "day",
            "forecast_hours": 24,
            "expected_arrivals": 8,
            "include_policy_rag": True,
        },
    )
    assert emg_res.status_code == 200
    emg_body = emg_res.json()
    assert emg_body["executable"] is False
    assert emg_body["deferred_modules"] == []
    assert emg_body["disposition"] in {
        "further_planning_required",
        "no_action_needed",
        "optimization_infeasible",
        "insufficient_evidence",
    }
    assert len(emg_body["runs"]) == 1
    assert emg_body["runs"][0]["agent_name"] == "emergency_agent"
    assert emg_body["policy_explanation"] is not None
    assert len(emg_body["policy_explanation"]["results"]) >= 1

    # 2. Inventory Agent with M2 SKU XGBoost forecasts + Policy RAG
    inv_res = client.post(
        "/api/v1/agents/analyze",
        json={
            "department_code": "ER",
            "agent_scope": "inventory_agent",
            "event_type": "inventory_alert",
            "inventory_forecast_days": 3,
            "include_policy_rag": True,
        },
    )
    assert inv_res.status_code == 200
    inv_body = inv_res.json()
    assert inv_body["runs"][0]["agent_name"] == "inventory_agent"
    assert inv_body["runs"][0]["outcome"] in {"review_required", "no_shortage"}

    # 3. Equipment Agent over PostgreSQL equipment
    eq_res = client.post(
        "/api/v1/agents/analyze",
        json={
            "department_code": "ER",
            "agent_scope": "equipment_agent",
            "event_type": "equipment_alert",
            "include_policy_rag": True,
        },
    )
    assert eq_res.status_code == 200
    eq_body = eq_res.json()
    assert eq_body["runs"][0]["agent_name"] == "equipment_agent"

    # 4. Patient Flow Agent over PostgreSQL bed & occupancy evidence
    pf_res = client.post(
        "/api/v1/agents/analyze",
        json={
            "department_code": "ER",
            "agent_scope": "patient_flow_agent",
            "event_type": "patient_flow_alert",
            "include_policy_rag": True,
        },
    )
    assert pf_res.status_code == 200
    pf_body = pf_res.json()
    assert pf_body["runs"][0]["agent_name"] == "patient_flow_agent"
    assert pf_body["executable"] is False
