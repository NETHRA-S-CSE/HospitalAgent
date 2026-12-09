"""Automated tests for provisional Approval Center and Audit Log endpoints."""

from collections.abc import Generator
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.auth.dependencies import AuthenticatedUser, get_current_user
from backend.database import connection as db_connection
from backend.database.connection import Base, get_db
from backend.database.models import ApprovalAction, Bed
from backend.database.seed import seed_database
from backend.main import app
from backend.services.ws_manager import ws_manager


@pytest.fixture()
def approval_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, Session], None, None]:
    """Provide an isolated seeded SQLite DB + TestClient for approval workflow tests."""
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    session = TestingSessionLocal()
    seed_database(session)

    def override_get_db() -> Generator[Session, None, None]:
        yield session

    def override_current_user() -> AuthenticatedUser:
        return AuthenticatedUser(
            user_id="test-ops-mgr",
            email="ops-manager@hospital.org",
            full_name="Ops Manager",
            role="operations_manager",
        )

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = override_current_user
    monkeypatch.setattr(db_connection, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(ws_manager, "broadcast_json", AsyncMock())

    with TestClient(app) as client:
        yield client, session

    app.dependency_overrides.clear()
    session.close()
    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


def test_list_approvals_and_approve_executes_with_revalidation(
    approval_client: tuple[TestClient, Session],
) -> None:
    """Approving PLAN-SYNTH-001 revalidates MED-202, reserves it, and logs audit."""
    client, session = approval_client

    resp = client.get("/api/v1/approvals?status=pending")
    assert resp.status_code == 200
    approvals = resp.json()
    assert len(approvals) == 1
    assert approvals[0]["plan_reference"] == "PLAN-SYNTH-001"
    approval_id = approvals[0]["id"]

    decision_resp = client.post(
        f"/api/v1/approvals/{approval_id}/decision",
        json={
            "decision": "approve",
            "reviewed_by": "Ops Manager (Demo)",
            "review_note": "Approved overflow reservation after capacity check.",
        },
    )
    assert decision_resp.status_code == 200
    body = decision_resp.json()
    assert body["revalidation_passed"] is True
    assert body["executed"] is True
    assert body["approval"]["status"] == "approved"
    assert body["audit_log"]["action_type"] == "approval_approved"
    assert body["audit_log"]["entity_id"] == "PLAN-SYNTH-001"

    updated_bed = session.query(Bed).filter_by(bed_number="MED-202").one()
    assert updated_bed.status == "reserved"

    # Re-submitting decision on an already-reviewed proposal returns 409
    duplicate_resp = client.post(
        f"/api/v1/approvals/{approval_id}/decision",
        json={
            "decision": "reject",
            "reviewed_by": "Ops Manager",
            "review_note": "Duplicate decision attempt",
        },
    )
    assert duplicate_resp.status_code == 409


def test_reject_approval_records_audit_without_mutating_bed(
    approval_client: tuple[TestClient, Session],
) -> None:
    """Rejecting an approval marks it rejected and logs audit without changing bed state."""
    client, session = approval_client
    approval = session.query(ApprovalAction).filter_by(plan_reference="PLAN-SYNTH-001").one()

    resp = client.post(
        f"/api/v1/approvals/{approval.id}/decision",
        json={
            "decision": "reject",
            "reviewed_by": "Duty Officer",
            "review_note": "ER load stabilized; keep MED-202 available.",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["executed"] is False
    assert data["approval"]["status"] == "rejected"
    assert data["audit_log"]["action_type"] == "approval_rejected"

    bed = session.query(Bed).filter_by(bed_number="MED-202").one()
    assert bed.status == "available"

    audit_resp = client.get("/api/v1/audit-logs")
    assert audit_resp.status_code == 200
    assert len(audit_resp.json()) == 1


def test_revalidation_blocks_execution_when_bed_unavailable(
    approval_client: tuple[TestClient, Session],
) -> None:
    """If MED-202 became occupied before approval, revalidation rejects with HTTP 409."""
    client, session = approval_client
    bed = session.query(Bed).filter_by(bed_number="MED-202").one()
    bed.status = "occupied"
    session.commit()

    approval = session.query(ApprovalAction).filter_by(plan_reference="PLAN-SYNTH-001").one()
    resp = client.post(
        f"/api/v1/approvals/{approval.id}/decision",
        json={
            "decision": "approve",
            "reviewed_by": "Ops Manager",
            "review_note": "Attempt approval on stale bed state",
        },
    )
    assert resp.status_code == 409
    assert "Revalidation failed" in resp.json()["detail"]

    audit_resp = client.get("/api/v1/audit-logs")
    assert audit_resp.status_code == 200
    assert audit_resp.json()[0]["action_type"] == "approval_revalidation_failed"


def test_missing_approval_returns_404(
    approval_client: tuple[TestClient, Session],
) -> None:
    """Decision on unknown approval ID returns HTTP 404."""
    client, _ = approval_client
    resp = client.post(
        "/api/v1/approvals/999999/decision",
        json={
            "decision": "approve",
            "reviewed_by": "Ops Manager",
            "review_note": "Missing record test",
        },
    )
    assert resp.status_code == 404

