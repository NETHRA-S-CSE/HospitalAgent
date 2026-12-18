"""Milestone 13 security, RBAC boundary, and secret-hygiene verification tests."""

from __future__ import annotations

from pathlib import Path
import re

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.auth.dependencies import AuthenticatedUser, get_current_user
from backend.database import auth_models  # noqa: F401
from backend.database import integration_models  # noqa: F401
from backend.database.connection import Base, get_db
from backend.database.seed import seed_database
from backend.main import app


REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def rbac_client():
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

    def _override_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_all_protected_endpoints_reject_unauthenticated_requests(rbac_client: TestClient) -> None:
    """Every protected endpoint across Stages 4-8 must return 401 without a verified Bearer token."""
    endpoints = [
        ("GET", "/api/v1/auth/me", None),
        ("GET", "/api/v1/overview", None),
        ("GET", "/api/v1/forecasts/beds?department_code=ER&hours=6", None),
        ("POST", "/api/v1/optimization/run", {"operation_type": "bed", "bed_requests": []}),
        ("GET", "/api/v1/approvals", None),
        ("POST", "/api/v1/approvals/1/decision", {"decision": "approve", "review_note": "no auth"}),
        ("GET", "/api/v1/audit-logs", None),
        ("GET", "/api/v1/agents/activity", None),
        ("POST", "/api/v1/agents/analyze", {"department_code": "ER"}),
        ("GET", "/api/v1/simulations", None),
        ("POST", "/api/v1/simulations/run", {"scenario_name": "normal_operations"}),
        ("GET", "/api/v1/admin/users", None),
    ]
    for method, path, body in endpoints:
        resp = rbac_client.request(method, path, json=body)
        assert resp.status_code == 401, f"{method} {path} unexpectedly returned {resp.status_code}"


def test_role_permission_boundaries_across_viewer_and_coordinator(rbac_client: TestClient) -> None:
    """Enforce server-side RBAC matrix for viewer and coordinator across operational mutations."""
    current = {"role": "viewer"}
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id="sec-user",
        email="sec@hospital.org",
        full_name="Security Check",
        role=current["role"],
    )

    viewer_forbidden = [
        ("POST", "/api/v1/approvals", {"bed_number": "ER-102", "department_code": "ER", "priority": "urgent", "clinical_notes": "test"}),
        ("POST", "/api/v1/optimization/run", {"operation_type": "bed", "allow_synthetic_demo_policy": True, "bed_requests": []}),
        ("POST", "/api/v1/agents/analyze", {"department_code": "ER"}),
        ("POST", "/api/v1/simulations/run", {"scenario_name": "normal_operations"}),
        ("POST", "/api/v1/approvals/1/decision", {"decision": "approve", "review_note": "unauthorized"}),
        ("GET", "/api/v1/audit-logs", None),
        ("GET", "/api/v1/admin/users", None),
    ]
    for method, path, body in viewer_forbidden:
        resp = rbac_client.request(method, path, json=body)
        assert resp.status_code == 403, f"Viewer {method} {path} returned {resp.status_code}"

    current["role"] = "coordinator"
    coordinator_forbidden = [
        ("POST", "/api/v1/approvals/1/decision", {"decision": "approve", "review_note": "coordinator attempt"}),
        ("GET", "/api/v1/audit-logs", None),
        ("GET", "/api/v1/admin/users", None),
    ]
    for method, path, body in coordinator_forbidden:
        resp = rbac_client.request(method, path, json=body)
        assert resp.status_code == 403, f"Coordinator {method} {path} returned {resp.status_code}"


def test_frontend_and_examples_contain_zero_secrets_or_gemini_calls() -> None:
    """Ensure frontend source and .env.example files never expose server secrets or Gemini SDKs."""
    frontend_src = REPO_ROOT / "frontend" / "src"
    forbidden_patterns = (
        re.compile(r"VITE_SUPABASE_SERVICE_ROLE", re.IGNORECASE),
        re.compile(r"VITE_GROQ_API_KEY", re.IGNORECASE),
        re.compile(r"VITE_DATABASE_URL", re.IGNORECASE),
        re.compile(r"generativelanguage\.googleapis\.com", re.IGNORECASE),
        re.compile(r"google\.generativeai", re.IGNORECASE),
    )
    for path in frontend_src.rglob("*"):
        if path.is_file() and path.suffix in {".ts", ".tsx", ".js", ".jsx"}:
            text = path.read_text(encoding="utf-8", errors="replace")
            for pattern in forbidden_patterns:
                assert not pattern.search(text), f"Forbidden pattern {pattern.pattern} in {path}"

    fe_example = (REPO_ROOT / "frontend" / ".env.example").read_text(encoding="utf-8")
    assert "VITE_SUPABASE_SERVICE_ROLE" not in fe_example
    assert "GROQ_API_KEY" not in fe_example
    assert "DATABASE_URL" not in fe_example

    health = TestClient(app).get("/health")
    assert health.status_code == 200
    payload_text = health.text.lower()
    assert "password" not in payload_text
    assert "secret" not in payload_text
    assert "groq_api_key" not in payload_text

