"""Stage 5 isolated tests for optimization_service, /api/v1/optimization/run, and staging."""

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
    BedExtension,
    DepartmentExtension,
    EquipmentExtension,
    StaffExtension,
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
def opt_client(monkeypatch: pytest.MonkeyPatch):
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
        # Seed Stage 2 extension rows so staff/equipment/departments can be exercised cleanly
        depts = {d.code: d for d in session.query(Department).all()}
        ward_map = {"ER": "emergency", "MED": "general", "ICU": "icu", "SURG": "surgical", "PED": "pediatric"}
        for code, d in depts.items():
            session.add(DepartmentExtension(department_id=d.id, ward_type=ward_map[code]))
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
                    allowed_departments=[depts[code].code for code in depts],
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

    user_holder = {
        "user": AuthenticatedUser(
            user_id="coord-opt-1",
            email="coord@hospital.org",
            full_name="Coordinator Opt",
            role="coordinator",
        )
    }

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_current_user] = lambda: user_holder["user"]
    monkeypatch.setattr(db_connection, "SessionLocal", TestingSession)
    mock_broadcast = AsyncMock()
    monkeypatch.setattr(ws_manager, "broadcast_json", mock_broadcast)

    with TestClient(app) as client:
        yield client, TestingSession, user_holder, mock_broadcast
    app.dependency_overrides.clear()


def test_optimization_requires_role_and_explicit_policy(opt_client) -> None:
    """Viewers get 403 and omitted policy without demo opt-in returns 422 MISSING_POLICY."""
    client, _, user_holder, _ = opt_client
    start = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    end = start + timedelta(hours=4)

    body = {
        "operation_type": "bed",
        "bed_requests": [
            {
                "request_id": "REQ-BED-1",
                "patient_id": "PAT-1",
                "department_code": "ER",
                "start_time": start.isoformat(),
                "end_time": end.isoformat(),
            }
        ],
    }

    # Viewer blocked (403)
    user_holder["user"] = AuthenticatedUser(
        user_id="viewer-1", email="v@hospital.org", full_name="Viewer", role="viewer"
    )
    assert client.post("/api/v1/optimization/run", json=body).status_code == 403

    # Coordinator without policy or allow_synthetic_demo_policy=True fails closed
    user_holder["user"] = AuthenticatedUser(
        user_id="coord-opt-1", email="coord@hospital.org", full_name="Coord", role="coordinator"
    )
    no_policy_resp = client.post("/api/v1/optimization/run", json=body)
    assert no_policy_resp.status_code == 422
    assert "MISSING_POLICY" in no_policy_resp.json()["detail"]


def test_bed_optimization_stages_pending_proposal_without_executing(opt_client) -> None:
    """Feasible OR-Tools bed plan creates ApprovalAction + AuditLog and keeps bed available."""
    client, TestingSession, _, mock_broadcast = opt_client
    snap_ts = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
    start = datetime(2026, 12, 18, 11, 0, tzinfo=timezone.utc)
    end = start + timedelta(hours=4)

    resp = client.post(
        "/api/v1/optimization/run",
        json={
            "operation_type": "bed",
            "allow_synthetic_demo_policy": True,
            "fulfillment_mode": "strict",
            "snapshot_timestamp": snap_ts.isoformat(),
            "reference_time": snap_ts.isoformat(),
            "bed_requests": [
                {
                    "request_id": "REQ-ER-101",
                    "patient_id": "PAT-SYNTH-101",
                    "department_code": "ER",
                    "required_ward_types": ["emergency"],
                    "start_time": start.isoformat(),
                    "end_time": end.isoformat(),
                }
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    opt = data["optimization_result"]
    assert opt["solver_status"] == "OPTIMAL"
    assert opt["fulfillment_status"] == "COMPLETE"
    assert opt["executable"] is False
    assert opt["requires_human_approval"] is True
    assert data["executed"] is False
    assert data["is_demo_only"] is True
    assert data["clinically_approved"] is False
    assert data["validation_passed"] is True
    assert data["approval_action"] is not None
    assert data["approval_action"]["status"] == "pending"
    assert data["approval_action"]["action_type"] == "bed_allocation_batch_proposal"
    assert opt["proposed_assignments"][0]["resource_id"] == "ER-102"
    mock_broadcast.assert_awaited()

    # Physical bed in PostgreSQL MUST remain untouched until manager approves
    with TestingSession() as session:
        bed = session.query(Bed).filter_by(bed_number="ER-102").one()
        assert bed.status == "available"
        assert session.query(ApprovalAction).count() == 2  # seed + staged
        assert session.query(AuditLog).filter_by(action_type="optimization_proposal_staged").count() == 1


def test_infeasible_optimization_never_fabricates_resources_or_stages_approval(opt_client) -> None:
    """Infeasible critical-bed request returns INFEASIBLE honestly without staging approval."""
    client, TestingSession, _, _ = opt_client
    snap_ts = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
    start = datetime(2026, 12, 18, 11, 0, tzinfo=timezone.utc)
    end = start + timedelta(hours=4)

    resp = client.post(
        "/api/v1/optimization/run",
        json={
            "operation_type": "bed",
            "allow_synthetic_demo_policy": True,
            "fulfillment_mode": "strict",
            "snapshot_timestamp": snap_ts.isoformat(),
            "reference_time": snap_ts.isoformat(),
            "bed_requests": [
                {
                    "request_id": "REQ-MED-CRIT",
                    "patient_id": "PAT-MED-999",
                    "department_code": "MED",
                    "requires_critical": True,
                    "start_time": start.isoformat(),
                    "end_time": end.isoformat(),
                }
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["optimization_result"]["solver_status"] == "INFEASIBLE"
    assert data["optimization_result"]["proposed_assignments"] == []
    assert data["approval_action"] is None

    with TestingSession() as session:
        assert session.query(ApprovalAction).count() == 1  # only original seed


def test_multi_resource_and_stale_snapshot_handling(opt_client) -> None:
    """Multi-resource optimization stages combined bundle; stale snapshots return 409."""
    client, _, _, _ = opt_client
    snap_ts = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
    start = datetime(2026, 12, 18, 11, 0, tzinfo=timezone.utc)
    end = start + timedelta(hours=8)

    resp = client.post(
        "/api/v1/optimization/run",
        json={
            "operation_type": "multi_resource",
            "allow_synthetic_demo_policy": True,
            "snapshot_timestamp": snap_ts.isoformat(),
            "reference_time": snap_ts.isoformat(),
            "emergency_requests": [
                {
                    "request_id": "REQ-EMG-1",
                    "patient_id": "PAT-EMG-1",
                    "department_code": "ER",
                    "start_time": start.isoformat(),
                    "end_time": (start + timedelta(hours=3)).isoformat(),
                    "requires_bed": True,
                    "required_ward_types": ["emergency"],
                    "required_staff_roles": {"support": 1},
                    "required_equipment_types": {"ventilator": 1},
                }
            ],
            "staff_shifts": [
                {
                    "shift_id": "SHF-MED-1",
                    "department_code": "MED",
                    "role": "doctor",
                    "shift_category": "day",
                    "start_time": start.isoformat(),
                    "end_time": end.isoformat(),
                    "required_count": 1,
                }
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["optimization_result"]["solver_status"] == "OPTIMAL"
    assert data["optimization_result"]["fulfillment_status"] == "COMPLETE"
    assert data["approval_action"]["action_type"] == "multi_resource_allocation_proposal"

    stale = client.post(
        "/api/v1/optimization/run",
        json={
            "operation_type": "bed",
            "allow_synthetic_demo_policy": True,
            "snapshot_timestamp": (snap_ts - timedelta(hours=2)).isoformat(),
            "reference_time": snap_ts.isoformat(),
            "bed_requests": [
                {
                    "request_id": "REQ-STALE",
                    "patient_id": "PAT-STALE",
                    "department_code": "ER",
                    "start_time": start.isoformat(),
                    "end_time": end.isoformat(),
                }
            ],
        },
    )
    assert stale.status_code == 409
    assert "STALE_SNAPSHOT" in stale.json()["detail"]

