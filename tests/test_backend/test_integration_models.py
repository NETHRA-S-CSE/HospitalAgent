"""Unit tests for Stage 2 integration ORM models, UTC normalization, and provenance."""

from datetime import date, datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.database import auth_models  # noqa: F401
from backend.database import integration_models  # noqa: F401
from backend.database.connection import Base
from backend.database.integration_models import (
    AgentRunRecord,
    BedExtension,
    BedOccupancyHistory,
    DepartmentExtension,
    EquipmentExtension,
    InventoryConsumptionHistory,
    ResourceCommitment,
    SimulationJobRecord,
    StaffExtension,
    StaffShiftHistory,
)
from backend.database.models import Bed, Department, EquipmentItem, InventoryItem, StaffMember

IST_TZ = timezone(timedelta(hours=5, minutes=30))

EXPECTED_STAGE2_TABLES = {
    "department_extensions",
    "bed_extensions",
    "staff_extensions",
    "equipment_extensions",
    "resource_commitments",
    "agent_runs",
    "simulation_jobs",
    "bed_occupancy_history",
    "staff_shift_history",
    "inventory_consumption_history",
}


def _sqlite_session():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_conn, _conn_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine)


def test_stage2_tables_registered_on_metadata() -> None:
    """All Stage 2 integration and history tables register without modifying models.py."""
    registered = set(Base.metadata.tables.keys())
    assert EXPECTED_STAGE2_TABLES.issubset(registered)


def test_utc_datetime_rejects_naive_and_normalizes_aware_offset() -> None:
    """UTCDateTime rejects naive datetimes and normalizes non-UTC offsets to UTC."""
    SessionFactory = _sqlite_session()

    with SessionFactory() as session:
        dept = Department(code="ER", name="Emergency", floor="1")
        session.add(dept)
        session.flush()

        # Naive datetime must be rejected at bind
        bad_ext = BedExtension(
            bed_id=999,
            confirmed_available_from=datetime(2026, 12, 18, 9, 0),
        )
        session.add(bad_ext)
        with pytest.raises(Exception):
            session.flush()
        session.rollback()

        dept = Department(code="ER", name="Emergency", floor="1")
        session.add(dept)
        session.flush()
        bed = Bed(bed_number="ER-101", department_id=dept.id, ward_type="emergency")
        session.add(bed)
        session.flush()

        aware_ist = datetime(2026, 12, 18, 14, 30, tzinfo=IST_TZ)  # 09:00 UTC
        bed_ext = BedExtension(
            bed_id=bed.id,
            reserved_for_request_id="REQ-001",
            confirmed_available_from=aware_ist,
        )
        session.add(bed_ext)
        session.commit()

        loaded = session.query(BedExtension).filter_by(bed_id=bed.id).one()
        assert loaded.confirmed_available_from is not None
        assert loaded.confirmed_available_from.tzinfo == timezone.utc
        assert loaded.confirmed_available_from.hour == 9
        assert loaded.confirmed_available_from.minute == 0


def test_synthetic_history_enforces_is_synthetic_true() -> None:
    """Synthetic history records cannot be persisted with is_synthetic=False."""
    with pytest.raises(ValueError, match="is_synthetic=True"):
        BedOccupancyHistory(
            timestamp=datetime(2026, 12, 7, 23, 0, tzinfo=timezone.utc),
            department_id=1,
            department_code="ER",
            total_capacity=20,
            occupied_beds=15,
            available_beds=5,
            reserved_beds=0,
            maintenance_beds=0,
            occupancy_rate_pct=75.0,
            data_source="synthetic_dataset",
            is_synthetic=False,
        )


def test_extensions_history_and_commitments_roundtrip() -> None:
    """Roundtrip 1:1 extensions, resource commitments, jobs, and 3 core history tables."""
    SessionFactory = _sqlite_session()

    with SessionFactory() as session:
        dept = Department(code="ICU", name="ICU", floor="3")
        session.add(dept)
        session.flush()

        staff = StaffMember(
            employee_code="NRS-202",
            full_name="Nurse Synthetic Staff 2",
            role="nurse",
            department_id=dept.id,
            shift="day",
        )
        equip = EquipmentItem(
            asset_tag="EQ-VENT-001",
            name="ICU Ventilator A1",
            department_id=dept.id,
        )
        inv = InventoryItem(
            sku="SUP-GLV-001",
            name="Nitrile Gloves",
            category="ppe",
            quantity=450,
            reorder_threshold=150,
            unit="boxes",
        )
        session.add_all([staff, equip, inv])
        session.flush()

        session.add_all(
            [
                DepartmentExtension(department_id=dept.id, ward_type="icu"),
                StaffExtension(
                    staff_id=staff.id,
                    qualifications=["icu_cert", "acls"],
                    confirmed_available=True,
                    hours_worked_week_to_date=24.0,
                    max_weekly_hours=48.0,
                    last_shift_end_utc=datetime(2026, 12, 17, 15, 0, tzinfo=timezone.utc),
                    allowed_departments=["ICU", "ER"],
                ),
                EquipmentExtension(
                    equipment_id=equip.id,
                    equipment_type="ventilator",
                    is_portable=False,
                    transfer_setup_mins=0,
                    allowed_transfer_departments=["ICU"],
                ),
                ResourceCommitment(
                    resource_type="staff",
                    resource_code="NRS-202",
                    request_id="REQ-100",
                    commitment_kind="shift",
                    department_code="ICU",
                    start_time=datetime(2026, 12, 18, 7, 0, tzinfo=timezone.utc),
                    end_time=datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc),
                ),
                AgentRunRecord(
                    run_id="RUN-001",
                    agent_name="bed_agent",
                    department_code="ICU",
                    event_type="bed_shortage",
                    outcome="no_shortage",
                ),
                SimulationJobRecord(
                    job_id="JOB-001",
                    scenario_name="normal_operations",
                    status="queued",
                ),
                BedOccupancyHistory(
                    timestamp=datetime(2026, 12, 7, 23, 0, tzinfo=timezone.utc),
                    department_id=dept.id,
                    department_code="ICU",
                    total_capacity=16,
                    occupied_beds=12,
                    available_beds=4,
                    reserved_beds=0,
                    maintenance_beds=0,
                    occupancy_rate_pct=75.0,
                ),
                StaffShiftHistory(
                    shift_date=date(2026, 12, 7),
                    department_id=dept.id,
                    department_code="ICU",
                    staff_id=staff.id,
                    employee_code="NRS-202",
                    role="nurse",
                    shift="day",
                    shift_start_utc=datetime(2026, 12, 7, 7, 0, tzinfo=timezone.utc),
                    shift_end_utc=datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc),
                    shift_duration_hours=8.0,
                    availability_status="on_duty",
                    is_absent=False,
                    workload_score=74.0,
                    patients_assigned=3,
                ),
                InventoryConsumptionHistory(
                    date=date(2026, 12, 7),
                    department_id=dept.id,
                    department_code="ICU",
                    inventory_item_id=inv.id,
                    sku="SUP-GLV-001",
                    opening_stock=500,
                    quantity_consumed=50,
                    restocked_quantity=0,
                    closing_stock=450,
                    unit="boxes",
                ),
            ]
        )
        session.commit()
        assert session.query(BedOccupancyHistory).count() == 1
        assert session.query(StaffShiftHistory).count() == 1
        assert session.query(InventoryConsumptionHistory).count() == 1

