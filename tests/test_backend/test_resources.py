"""Automated tests for Milestone 4 schemas, synthetic seed, services, and routes.

All tests run against an isolated in-memory SQLite database so the developer's
local PostgreSQL `hospital_agent` database is never modified by tests.
"""

from collections.abc import Generator
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.auth.dependencies import AuthenticatedUser, get_current_user
from backend.database import connection
from backend.database.connection import Base, get_db
from backend.database.models import Bed, Department, EquipmentItem, InventoryItem, StaffMember
from backend.database.seed import seed_database
from backend.main import app
from backend.schemas import BedCreate, EquipmentCreate, InventoryCreate, StaffCreate


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Provide an isolated in-memory SQLite session per test."""
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=test_engine)
        test_engine.dispose()


@pytest.fixture()
def client(db_session: Session) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to the isolated test session."""

    def override_get_db() -> Generator[Session, None, None]:
        yield db_session

    def override_current_user() -> AuthenticatedUser:
        return AuthenticatedUser(
            user_id="test-admin-user",
            email="test-admin@hospital.org",
            full_name="Test Admin",
            role="admin",
        )

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = override_current_user
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture()
def seeded_client(client: TestClient, db_session: Session) -> TestClient:
    """Provide a TestClient backed by an idempotently seeded test database."""
    seed_database(db_session)
    return client


def test_empty_database_overview_and_lists(client: TestClient) -> None:
    """Verify overview returns zeroed KPIs and resource lists return empty arrays."""
    overview = client.get("/api/v1/overview")
    assert overview.status_code == 200
    assert overview.json() == {
        "total_departments": 0,
        "total_beds": 0,
        "available_beds": 0,
        "occupied_beds": 0,
        "reserved_beds": 0,
        "maintenance_beds": 0,
        "bed_occupancy_rate_pct": 0.0,
        "total_staff": 0,
        "available_staff": 0,
        "total_inventory_items": 0,
        "low_stock_inventory_count": 0,
        "total_equipment": 0,
        "available_equipment": 0,
        "maintenance_equipment": 0,
        "pending_approvals": 0,
        "contract_status": "provisional",
    }

    for path in ("/api/v1/beds", "/api/v1/staff", "/api/v1/inventory", "/api/v1/equipment"):
        resp = client.get(path)
        assert resp.status_code == 200
        assert resp.json() == []


def test_seeded_overview_kpis(seeded_client: TestClient) -> None:
    """Verify overview KPIs are dynamically computed from seeded records."""
    resp = seeded_client.get("/api/v1/overview")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_departments"] == 5
    assert data["total_beds"] == 15
    assert data["available_beds"] == 6
    assert data["occupied_beds"] == 6
    assert data["reserved_beds"] == 2
    assert data["maintenance_beds"] == 1
    assert data["bed_occupancy_rate_pct"] == 40.0
    assert data["total_staff"] == 12
    assert data["available_staff"] == 7
    assert data["total_inventory_items"] == 8
    assert data["low_stock_inventory_count"] == 3
    assert data["total_equipment"] == 10
    assert data["available_equipment"] == 5
    assert data["maintenance_equipment"] == 1
    assert data["pending_approvals"] == 1
    assert data["contract_status"] == "provisional"


def test_beds_list_detail_and_filters(seeded_client: TestClient) -> None:
    """Verify bed list, detail, filtering, and 404/422 handling."""
    all_beds = seeded_client.get("/api/v1/beds")
    assert all_beds.status_code == 200
    beds_data = all_beds.json()
    assert len(beds_data) == 15

    first_id = beds_data[0]["id"]
    detail = seeded_client.get(f"/api/v1/beds/{first_id}")
    assert detail.status_code == 200
    assert detail.json()["bed_number"] == beds_data[0]["bed_number"]
    assert detail.json()["department"] is not None

    icu_beds = seeded_client.get("/api/v1/beds?department_code=icu&is_critical=true")
    assert icu_beds.status_code == 200
    assert len(icu_beds.json()) == 3
    assert all(b["department"]["code"] == "ICU" and b["is_critical"] for b in icu_beds.json())

    avail_beds = seeded_client.get("/api/v1/beds?status=available")
    assert avail_beds.status_code == 200
    assert len(avail_beds.json()) == 6

    assert seeded_client.get("/api/v1/beds/999999").status_code == 404
    assert seeded_client.get("/api/v1/beds?status=unknown_status").status_code == 422


def test_staff_list_detail_and_filters(seeded_client: TestClient) -> None:
    """Verify staff list, detail, filtering, and 404/422 handling."""
    all_staff = seeded_client.get("/api/v1/staff")
    assert all_staff.status_code == 200
    staff_data = all_staff.json()
    assert len(staff_data) == 12

    first_id = staff_data[0]["id"]
    detail = seeded_client.get(f"/api/v1/staff/{first_id}")
    assert detail.status_code == 200
    assert detail.json()["employee_code"] == staff_data[0]["employee_code"]

    nurses = seeded_client.get("/api/v1/staff?role=nurse&shift=day")
    assert nurses.status_code == 200
    assert len(nurses.json()) == 4

    assert seeded_client.get("/api/v1/staff/999999").status_code == 404
    assert seeded_client.get("/api/v1/staff?shift=midnight").status_code == 422


def test_inventory_list_detail_and_filters(seeded_client: TestClient) -> None:
    """Verify inventory list, detail, low-stock detection, and 404 handling."""
    all_items = seeded_client.get("/api/v1/inventory")
    assert all_items.status_code == 200
    items_data = all_items.json()
    assert len(items_data) == 8

    first_id = items_data[0]["id"]
    detail = seeded_client.get(f"/api/v1/inventory/{first_id}")
    assert detail.status_code == 200
    assert "is_low_stock" in detail.json()

    low_stock = seeded_client.get("/api/v1/inventory?low_stock_only=true")
    assert low_stock.status_code == 200
    assert len(low_stock.json()) == 3
    assert all(item["is_low_stock"] is True for item in low_stock.json())

    ppe_items = seeded_client.get("/api/v1/inventory?category=ppe")
    assert ppe_items.status_code == 200
    assert len(ppe_items.json()) == 2

    assert seeded_client.get("/api/v1/inventory/999999").status_code == 404


def test_equipment_list_detail_and_filters(seeded_client: TestClient) -> None:
    """Verify equipment list, detail, filtering, and 404/422 handling."""
    all_eq = seeded_client.get("/api/v1/equipment")
    assert all_eq.status_code == 200
    eq_data = all_eq.json()
    assert len(eq_data) == 10

    first_id = eq_data[0]["id"]
    detail = seeded_client.get(f"/api/v1/equipment/{first_id}")
    assert detail.status_code == 200
    assert detail.json()["asset_tag"] == eq_data[0]["asset_tag"]

    icu_avail = seeded_client.get("/api/v1/equipment?department_code=ICU&status=available")
    assert icu_avail.status_code == 200
    assert len(icu_avail.json()) == 1
    assert icu_avail.json()[0]["asset_tag"] == "EQ-VENT-002"

    assert seeded_client.get("/api/v1/equipment/999999").status_code == 404
    assert seeded_client.get("/api/v1/equipment?status=broken").status_code == 422


def test_seed_is_idempotent(db_session: Session) -> None:
    """Verify running seed_database twice does not insert duplicates."""
    first_counts = seed_database(db_session)
    assert first_counts == {
        "departments": 5,
        "beds": 15,
        "staff_members": 12,
        "inventory_items": 8,
        "equipment_items": 10,
        "approval_actions": 1,
    }

    second_counts = seed_database(db_session)
    assert second_counts == {
        "departments": 0,
        "beds": 0,
        "staff_members": 0,
        "inventory_items": 0,
        "equipment_items": 0,
        "approval_actions": 0,
    }

    assert db_session.query(Department).count() == 5
    assert db_session.query(Bed).count() == 15
    assert db_session.query(StaffMember).count() == 12
    assert db_session.query(InventoryItem).count() == 8
    assert db_session.query(EquipmentItem).count() == 10


def test_seed_rolls_back_on_error() -> None:
    """Verify seed_database rolls back the transaction if an error occurs."""
    failing_session = MagicMock(spec=Session)
    failing_session.scalars.side_effect = RuntimeError("Simulated DB failure")

    with pytest.raises(RuntimeError, match="Simulated DB failure"):
        seed_database(failing_session)

    failing_session.rollback.assert_called_once()
    failing_session.commit.assert_not_called()


def test_get_db_closes_session_on_success_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify get_db always closes the SQLAlchemy session in its finally block."""
    mock_session = MagicMock()
    monkeypatch.setattr(connection, "SessionLocal", lambda: mock_session)

    gen = connection.get_db()
    yielded = next(gen)
    assert yielded is mock_session
    with pytest.raises(StopIteration):
        next(gen)
    mock_session.close.assert_called_once()

    mock_session.reset_mock()
    gen_err = connection.get_db()
    next(gen_err)
    with pytest.raises(ValueError, match="boom"):
        gen_err.throw(ValueError("boom"))
    mock_session.close.assert_called_once()


def test_pydantic_schema_validation() -> None:
    """Verify Pydantic schemas reject invalid field values cleanly."""
    with pytest.raises(ValidationError):
        BedCreate(bed_number="B-1", department_id=1, status="invalid_status")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        InventoryCreate(sku="SKU-1", name="Gloves", category="ppe", quantity=-5)

    with pytest.raises(ValidationError):
        StaffCreate(
            employee_code="E-1",
            full_name="Test Staff",
            role="nurse",
            department_id=1,
            workload_score=150.0,
        )

    with pytest.raises(ValidationError):
        EquipmentCreate(asset_tag="EQ-9", name="Pump", utilization_pct=-1.0)
