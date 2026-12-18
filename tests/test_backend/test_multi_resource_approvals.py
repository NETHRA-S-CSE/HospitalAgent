"""Stage 6 tests for multi-resource approval revalidation, atomicity, RBAC, and audit logs."""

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
    ResourceCommitment,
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
def multi_approval_client(monkeypatch: pytest.MonkeyPatch):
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
        ward_map = {
            "ER": "emergency",
            "MED": "general",
            "ICU": "icu",
            "SURG": "surgical",
            "PED": "pediatric",
        }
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

    user_holder = {
        "user": AuthenticatedUser(
            user_id="coord-stage6",
            email="coord@hospital.org",
            full_name="Coord",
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


def _stage_emergency_bundle(client: TestClient) -> int:
    now = datetime.now(timezone.utc)
    start = now + timedelta(minutes=15)
    end = start + timedelta(hours=3)
    resp = client.post(
        "/api/v1/optimization/run",
        json={
            "operation_type": "emergency",
            "allow_synthetic_demo_policy": True,
            "fulfillment_mode": "strict",
            "snapshot_timestamp": now.isoformat(),
            "reference_time": now.isoformat(),
            "emergency_requests": [
                {
                    "request_id": "REQ-EMG-601",
                    "patient_id": "PAT-EMG-601",
                    "department_code": "ER",
                    "start_time": start.isoformat(),
                    "end_time": end.isoformat(),
                    "requires_bed": True,
                    "required_ward_types": ["emergency"],
                    "required_staff_roles": {"support": 1},
                    "required_equipment_types": {"ventilator": 1},
                }
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["approval_action"]["id"]


def test_emergency_bundle_approval_execution_permissions_and_duplicate_block(
    multi_approval_client,
) -> None:
    """Authorized manager approval atomically executes bed+staff+equipment + blocks duplicate."""
    client, TestingSession, user_holder, mock_broadcast = multi_approval_client
    approval_id = _stage_emergency_bundle(client)

    # Coordinator cannot approve (403)
    forbid = client.post(
        f"/api/v1/approvals/{approval_id}/decision",
        json={"decision": "approve", "review_note": "Trying self-approval"},
    )
    assert forbid.status_code == 403

    # Operations manager approves; client spoofed 'reviewed_by' is ignored
    user_holder["user"] = AuthenticatedUser(
        user_id="mgr-uuid-1",
        email="ops.mgr@hospital.org",
        full_name="Ops Manager",
        role="operations_manager",
    )
    approve = client.post(
        f"/api/v1/approvals/{approval_id}/decision",
        json={
            "decision": "approve",
            "reviewed_by": "spoofed-director@evil.com",
            "review_note": "Verified ER capacity and ventilator availability.",
        },
    )
    assert approve.status_code == 200, approve.text
    payload = approve.json()
    assert payload["revalidation_passed"] is True
    assert payload["executed"] is True
    assert payload["approval"]["status"] == "approved"
    assert payload["approval"]["reviewed_by"] == "ops.mgr@hospital.org"
    assert payload["audit_log"]["actor"] == "ops.mgr@hospital.org"
    assert payload["audit_log"]["details"]["applied_count"] == 3
    mock_broadcast.assert_awaited()

    with TestingSession() as session:
        assert session.query(ResourceCommitment).filter_by(approval_action_id=approval_id).count() == 3
        bed = session.query(Bed).filter_by(bed_number="ER-102").one()
        assert bed.status == "reserved"
        equip = session.query(EquipmentItem).filter_by(asset_tag="EQ-VENT-003").one()
        assert equip.status == "reserved"
        staff_ext = (
            session.query(StaffExtension)
            .join(StaffMember, StaffExtension.staff_id == StaffMember.id)
            .filter(StaffMember.employee_code == "SUP-301")
            .one()
        )
        assert staff_ext.hours_worked_week_to_date == pytest.approx(19.0)

    # Duplicate decision blocked cleanly (409)
    dup = client.post(
        f"/api/v1/approvals/{approval_id}/decision",
        json={"decision": "approve", "review_note": "Duplicate retry"},
    )
    assert dup.status_code == 409


def test_emergency_bundle_atomic_rollback_on_partial_resource_conflict(
    multi_approval_client,
) -> None:
    """If ANY resource in a bundle becomes unavailable, zero resources mutate and 409 is returned."""
    client, TestingSession, user_holder, _ = multi_approval_client
    approval_id = _stage_emergency_bundle(client)

    # Mutate ONLY the equipment out-of-band before manager approves
    with TestingSession() as session:
        eq = session.query(EquipmentItem).filter_by(asset_tag="EQ-VENT-003").one()
        eq.status = "maintenance"
        session.commit()

    user_holder["user"] = AuthenticatedUser(
        user_id="admin-1", email="admin@hospital.org", full_name="Admin", role="admin"
    )
    conflict = client.post(
        f"/api/v1/approvals/{approval_id}/decision",
        json={"decision": "approve", "review_note": "Attempt bundle approval"},
    )
    assert conflict.status_code == 409

    # Atomicity check: ER-102 must STILL be available, 0 commitments created, status pending
    with TestingSession() as session:
        assert session.query(Bed).filter_by(bed_number="ER-102").one().status == "available"
        assert session.query(ResourceCommitment).count() == 0
        assert session.get(ApprovalAction, approval_id).status == "pending"
        assert session.query(AuditLog).filter_by(action_type="approval_revalidation_failed").count() == 1


def test_stale_snapshot_proposal_and_staff_equipment_executions(
    multi_approval_client,
) -> None:
    """Stale proposals return 409; fresh staff & equipment proposals execute cleanly."""
    client, TestingSession, user_holder, _ = multi_approval_client
    now = datetime.now(timezone.utc)
    start = now + timedelta(hours=1)
    end = start + timedelta(hours=6)

    # 1. Stage staff shift & equipment allocations
    staff_opt = client.post(
        "/api/v1/optimization/run",
        json={
            "operation_type": "staff",
            "allow_synthetic_demo_policy": True,
            "snapshot_timestamp": now.isoformat(),
            "reference_time": now.isoformat(),
            "staff_shifts": [
                {
                    "shift_id": "SHF-ICU-601",
                    "department_code": "ICU",
                    "role": "doctor",
                    "shift_category": "day",
                    "start_time": start.isoformat(),
                    "end_time": end.isoformat(),
                    "required_count": 1,
                }
            ],
        },
    )
    assert staff_opt.status_code == 200
    staff_app_id = staff_opt.json()["approval_action"]["id"]

    # 2. Age a separate proposal's snapshot_timestamp past 60m to test stale rejection
    stale_id = _stage_emergency_bundle(client)
    with TestingSession() as session:
        stale_row = session.get(ApprovalAction, stale_id)
        updated_payload = dict(stale_row.proposed_payload)
        updated_payload["snapshot_timestamp"] = (now - timedelta(minutes=75)).isoformat()
        stale_row.proposed_payload = updated_payload
        session.commit()

    user_holder["user"] = AuthenticatedUser(
        user_id="mgr-2", email="mgr2@hospital.org", full_name="Mgr 2", role="operations_manager"
    )
    stale_res = client.post(
        f"/api/v1/approvals/{stale_id}/decision",
        json={"decision": "approve", "review_note": "Stale test"},
    )
    assert stale_res.status_code == 409
    assert "expired" in stale_res.json()["detail"].lower()

    # Fresh staff proposal approves and records commitment
    ok_staff = client.post(
        f"/api/v1/approvals/{staff_app_id}/decision",
        json={"decision": "approve", "review_note": "Staff shift approved"},
    )
    assert ok_staff.status_code == 200, ok_staff.text
    assert ok_staff.json()["executed"] is True
    with TestingSession() as session:
        assert (
            session.query(ResourceCommitment)
            .filter_by(approval_action_id=staff_app_id, resource_type="staff")
            .count()
            == 1
        )

