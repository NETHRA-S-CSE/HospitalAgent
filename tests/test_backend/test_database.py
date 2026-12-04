"""Unit tests for Milestone 3 SQLAlchemy models and database configuration."""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.config import settings
from backend.database.connection import Base
from backend.database.models import (
    ApprovalAction,
    AuditLog,
    Bed,
    Department,
    EquipmentItem,
    InventoryItem,
    StaffMember,
)

EXPECTED_TABLES = {
    "departments",
    "beds",
    "staff_members",
    "inventory_items",
    "equipment_items",
    "approval_actions",
    "audit_logs",
}


def test_database_url_configured() -> None:
    """Verify settings exposes a non-empty database URL."""
    assert settings.database_url
    assert "hospital_agent" in settings.database_url


def test_expected_tables_registered_in_metadata() -> None:
    """Verify all provisional Milestone 3 tables are registered on Base.metadata."""
    assert EXPECTED_TABLES.issubset(set(Base.metadata.tables.keys()))


def test_models_roundtrip_in_memory_session() -> None:
    """Verify schema creation and basic ORM relationships in an isolated DB."""
    test_engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=test_engine)
    TestSession = sessionmaker(bind=test_engine)

    with TestSession() as session:
        dept = Department(code="ICU", name="Intensive Care Unit", floor="3")
        session.add(dept)
        session.flush()

        bed = Bed(bed_number="ICU-101", department_id=dept.id, ward_type="icu", is_critical=True)
        staff = StaffMember(
            employee_code="EMP-001",
            full_name="Dr. Asha Rao",
            role="intensivist",
            department_id=dept.id,
        )
        supply = InventoryItem(sku="MED-001", name="N95 Masks", category="PPE", quantity=120)
        equip = EquipmentItem(asset_tag="EQ-001", name="Ventilator V1", department_id=dept.id)
        approval = ApprovalAction(
            plan_reference="PLAN-001",
            requested_by_agent="bed_agent",
            action_type="bed_reassignment",
            summary="Allocate ICU-101 for incoming trauma patient",
            proposed_payload={"bed_number": "ICU-101"},
        )
        audit = AuditLog(
            actor="admin_user",
            action_type="plan_created",
            entity_type="approval_actions",
            entity_id="PLAN-001",
            details={"status": "pending"},
        )
        session.add_all([bed, staff, supply, equip, approval, audit])
        session.commit()

        saved_dept = session.query(Department).filter_by(code="ICU").one()
        assert len(saved_dept.beds) == 1
        assert saved_dept.beds[0].bed_number == "ICU-101"
        assert len(saved_dept.staff_members) == 1
        assert len(saved_dept.equipment_items) == 1
