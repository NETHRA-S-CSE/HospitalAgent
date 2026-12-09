"""Automated tests for Supabase JWT verification, RBAC, bed booking, and approval security."""

from collections.abc import Generator
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend import config as backend_config
from backend.database import connection as db_connection
from backend.database.auth_models import UserRoleAssignment
from backend.database.connection import Base, get_db
from backend.database.models import ApprovalAction, AuditLog, Bed
from backend.database.seed import seed_database
from backend.main import app
from backend.services.ws_manager import ws_manager

TEST_JWT_SECRET = "test-supabase-hs256-secret-key-at-least-32-bytes"
TEST_SUPABASE_URL = "https://example-hospital.supabase.co"


def _make_jwt(
    *,
    sub: str,
    email: str | None,
    secret: str = TEST_JWT_SECRET,
    exp_delta_minutes: int = 30,
    aud: str = "authenticated",
    iss: str | None = f"{TEST_SUPABASE_URL}/auth/v1",
    user_metadata: dict | None = None,
) -> str:
    """Create a signed HS256 JWT mimicking a Supabase Auth token for isolated testing."""
    now = datetime.now(timezone.utc)
    payload: dict[str, object] = {
        "sub": sub,
        "email": email,
        "aud": aud,
        "exp": int((now + timedelta(minutes=exp_delta_minutes)).timestamp()),
        "iat": int(now.timestamp()),
    }
    if iss:
        payload["iss"] = iss
    if user_metadata:
        payload["user_metadata"] = user_metadata
    return jwt.encode(payload, secret, algorithm="HS256")


@pytest.fixture()
def auth_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[TestClient, Session], None, None]:
    """Isolated SQLite DB + TestClient configured for JWT verification without external network."""
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    session = TestingSessionLocal()
    seed_database(session)

    test_settings = backend_config.Settings(
        supabase_url=TEST_SUPABASE_URL,
        supabase_jwt_audience="authenticated",
        supabase_jwt_secret=TEST_JWT_SECRET,
        admin_bootstrap_emails=("admin@hospital.org",),
    )
    monkeypatch.setattr(backend_config, "settings", test_settings)

    def override_get_db() -> Generator[Session, None, None]:
        yield session

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(db_connection, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(ws_manager, "broadcast_json", AsyncMock())

    with TestClient(app) as client:
        yield client, session

    app.dependency_overrides.clear()
    session.close()
    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


def test_missing_expired_and_invalid_tokens_return_401(
    auth_client: tuple[TestClient, Session],
) -> None:
    """Protected routes reject missing, expired, invalid-signature, and alg=none tokens."""
    client, _ = auth_client

    for method, path in (
        ("GET", "/api/v1/auth/me"),
        ("GET", "/api/v1/overview"),
        ("GET", "/api/v1/beds"),
        ("GET", "/api/v1/approvals"),
        ("POST", "/api/v1/approvals/1/decision"),
        ("GET", "/api/v1/audit-logs"),
        ("GET", "/api/v1/admin/users"),
    ):
        resp = client.request(method, path)
        assert resp.status_code == 401, f"Expected 401 for {method} {path}, got {resp.status_code}"

    expired = _make_jwt(sub="user-1", email="coord@hospital.org", exp_delta_minutes=-5)
    assert (
        client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code
        == 401
    )

    wrong_sig = _make_jwt(
        sub="user-1",
        email="coord@hospital.org",
        secret="wrong-secret-key-not-matching-server-key",
    )
    assert (
        client.get("/api/v1/overview", headers={"Authorization": f"Bearer {wrong_sig}"}).status_code
        == 401
    )

    unsigned_none = jwt.encode(
        {"sub": "user-1", "aud": "authenticated", "exp": 9999999999},
        "",
        algorithm="none",
    )
    assert (
        client.get(
            "/api/v1/overview", headers={"Authorization": f"Bearer {unsigned_none}"}
        ).status_code
        == 401
    )


def test_signup_user_defaults_to_coordinator_and_ignores_spoofed_metadata(
    auth_client: tuple[TestClient, Session],
) -> None:
    """Self-registered users default to coordinator even if user_metadata tries to claim admin."""
    client, session = auth_client

    coord_token = _make_jwt(
        sub="supabase-uuid-coord-1",
        email="nurse.jane@hospital.org",
        user_metadata={"full_name": "Jane Doe", "role": "admin"},
    )
    me_resp = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {coord_token}"},
    )
    assert me_resp.status_code == 200
    profile = me_resp.json()
    assert profile["role"] == "coordinator"
    assert profile["capabilities"]["can_submit_bed_requests"] is True
    assert profile["capabilities"]["can_decide_approvals"] is False
    assert profile["capabilities"]["can_manage_roles"] is False

    # Cannot self-approve or access audit logs or admin user list
    assert (
        client.post(
            "/api/v1/approvals/1/decision",
            headers={"Authorization": f"Bearer {coord_token}"},
            json={"decision": "approve", "review_note": "Unauthorized self-approval attempt"},
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/api/v1/audit-logs",
            headers={"Authorization": f"Bearer {coord_token}"},
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {coord_token}"},
        ).status_code
        == 403
    )

    db_role = (
        session.query(UserRoleAssignment)
        .filter_by(supabase_user_id="supabase-uuid-coord-1")
        .one()
    )
    assert db_role.role == "coordinator"


def test_user_bed_booking_and_admin_approval_with_verified_actor_audit(
    auth_client: tuple[TestClient, Session],
) -> None:
    """Coordinator submits a bed request; Admin approves it with server-attributed audit actor."""
    client, session = auth_client

    coord_token = _make_jwt(sub="coord-uuid-1", email="coord1@hospital.org")
    other_coord_token = _make_jwt(sub="coord-uuid-2", email="coord2@hospital.org")
    admin_token = _make_jwt(sub="admin-uuid-1", email="admin@hospital.org")

    # 1. Coordinator views available beds and submits a request for one
    avail_resp = client.get(
        "/api/v1/beds?status=available",
        headers={"Authorization": f"Bearer {coord_token}"},
    )
    assert avail_resp.status_code == 200
    target_bed_number = avail_resp.json()[0]["bed_number"]

    booking_resp = client.post(
        "/api/v1/approvals",
        headers={"Authorization": f"Bearer {coord_token}"},
        json={
            "bed_number": target_bed_number,
            "target_status": "reserved",
            "priority": "urgent",
            "reason": "ER boarding patient step-down admission",
        },
    )
    assert booking_resp.status_code == 201
    created = booking_resp.json()
    assert created["status"] == "pending"
    assert created["proposed_payload"]["bed_number"] == target_bed_number
    assert created["proposed_payload"]["requested_by_user_id"] == "coord-uuid-1"

    # Bed stays available until Admin/Operations Manager approves
    target_bed = session.query(Bed).filter_by(bed_number=target_bed_number).one()
    assert target_bed.status == "available"

    # Coordinator 1 sees only their own request; Coordinator 2 sees none
    coord1_list = client.get(
        "/api/v1/approvals", headers={"Authorization": f"Bearer {coord_token}"}
    ).json()
    assert [item["plan_reference"] for item in coord1_list] == [created["plan_reference"]]

    coord2_list = client.get(
        "/api/v1/approvals", headers={"Authorization": f"Bearer {other_coord_token}"}
    ).json()
    assert coord2_list == []

    # 2. Admin sees ALL proposals and approves target_bed even if payload tries to spoof reviewed_by
    admin_list = client.get(
        "/api/v1/approvals", headers={"Authorization": f"Bearer {admin_token}"}
    ).json()
    assert any(item["plan_reference"] == created["plan_reference"] for item in admin_list)

    decision_resp = client.post(
        f"/api/v1/approvals/{created['id']}/decision",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={
            "decision": "approve",
            "reviewed_by": "Spoofed Name Should Be Ignored",
            "review_note": "Confirmed bed readiness on unit.",
        },
    )
    assert decision_resp.status_code == 200
    body = decision_resp.json()
    assert body["executed"] is True
    assert body["approval"]["reviewed_by"] == "admin@hospital.org"
    assert body["audit_log"]["actor"] == "admin@hospital.org"
    assert body["audit_log"]["details"]["actor_user_id"] == "admin-uuid-1"

    session.refresh(target_bed)
    assert target_bed.status == "reserved"


def test_viewer_and_admin_role_management_enforcement(
    auth_client: tuple[TestClient, Session],
) -> None:
    """Admin can assign viewer role; viewer is blocked from submitting or reading approvals."""
    client, session = auth_client

    admin_token = _make_jwt(sub="admin-uuid-1", email="admin@hospital.org")
    user_token = _make_jwt(sub="viewer-uuid-1", email="analyst@hospital.org")

    # Hydrate analyst user first
    assert (
        client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {user_token}"}).status_code
        == 200
    )
    # Hydrate admin user
    assert (
        client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {admin_token}"}).status_code
        == 200
    )

    # Admin demotes analyst to read-only `viewer`
    patch_resp = client.patch(
        "/api/v1/admin/users/viewer-uuid-1/role",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"role": "viewer", "is_active": True, "reason": "Read-only observer account"},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["role"] == "viewer"

    # Admin cannot revoke their own admin role
    self_demote = client.patch(
        "/api/v1/admin/users/admin-uuid-1/role",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"role": "viewer", "is_active": True, "reason": "Self-demote test"},
    )
    assert self_demote.status_code == 409

    # Viewer can read overview/beds, but gets 403 on booking requests and approval lists
    assert (
        client.get("/api/v1/overview", headers={"Authorization": f"Bearer {user_token}"}).status_code
        == 200
    )
    assert (
        client.post(
            "/api/v1/approvals",
            headers={"Authorization": f"Bearer {user_token}"},
            json={
                "bed_number": "MED-201",
                "target_status": "reserved",
                "priority": "routine",
                "reason": "Viewer should not be able to submit",
            },
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/api/v1/approvals", headers={"Authorization": f"Bearer {user_token}"}
        ).status_code
        == 403
    )

    # Audit log recorded the role update
    role_audits = session.query(AuditLog).filter_by(action_type="user_role_updated").all()
    assert len(role_audits) == 1
    assert role_audits[0].actor == "admin@hospital.org"


def test_websocket_requires_valid_token_before_streaming(
    auth_client: tuple[TestClient, Session],
) -> None:
    """WebSocket /ws/operations rejects invalid tokens and streams on valid first-frame auth."""
    client, _ = auth_client
    valid_token = _make_jwt(sub="ws-user-1", email="ws@hospital.org")

    with client.websocket_connect("/ws/operations") as ws:
        ws.send_json({"type": "auth", "token": valid_token})
        snapshot = ws.receive_json()
        assert snapshot["event"] == "overview_snapshot"
        assert snapshot["data"]["total_beds"] == 15

    # Invalid token closes with WS_1008_POLICY_VIOLATION
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/operations") as ws_bad:
            ws_bad.send_json({"type": "auth", "token": "not-a-valid-jwt"})
            ws_bad.receive_json()
