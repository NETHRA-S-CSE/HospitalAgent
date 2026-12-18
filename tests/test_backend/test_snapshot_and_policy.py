"""Stage 3 isolated tests for snapshot_builder_service and policy_service."""

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.database import auth_models  # noqa: F401
from backend.database import integration_models  # noqa: F401
from backend.database.connection import Base
from backend.database.integration_models import (
    BedExtension,
    DepartmentExtension,
    EquipmentExtension,
    ResourceCommitment,
    StaffExtension,
)
from backend.database.models import Bed, Department, EquipmentItem, InventoryItem, StaffMember
from backend.database.seed import seed_database
from backend.services.policy_service import (
    build_caller_approved_policy,
    get_demo_synthetic_policy,
    resolve_optimization_policy,
    validate_policy_for_domain,
)
from backend.services.snapshot_builder_service import (
    FutureSnapshotError,
    SnapshotValidationError,
    build_hospital_snapshot_bundle,
    build_operational_snapshot,
)
from intelligence.optimization.constraints import (
    check_bed_eligibility,
    validate_snapshot_freshness,
)
from intelligence.optimization.schemas import (
    MissingOptimizationPolicyError,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    PatientAllocationRequest,
    StaleSnapshotError,
)

IST_TZ = timezone(timedelta(hours=5, minutes=30))


def _sqlite_session():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_conn, _conn_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine)


def test_snapshot_construction_with_seeded_data_and_missing_extensions() -> None:
    """Missing extensions fail closed without inventing availability, quals, or portability."""
    SessionFactory = _sqlite_session()
    ref_time = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)

    with SessionFactory() as session:
        seed_database(session)
        bundle = build_hospital_snapshot_bundle(
            session,
            snapshot_timestamp=ref_time,
            reference_time=ref_time,
        )

        snap = bundle.resource_snapshot
        assert isinstance(snap, OperationalResourceSnapshot)
        assert snap.snapshot_timestamp.tzinfo == timezone.utc
        assert len(snap.departments) == 5
        assert len(snap.beds) == 15
        assert len(snap.staff) == 12
        assert len(snap.equipment) == 10
        assert len(bundle.inventory_pool) == 8
        assert bundle.is_synthetic is True

        # Fail closed when extension rows are absent: never invent confirmed availability or portability
        assert all(member.confirmed_available is False for member in snap.staff)
        assert all(member.qualifications == [] for member in snap.staff)
        assert all(member.allowed_departments == [] for member in snap.staff)
        assert all(eq.is_portable is False for eq in snap.equipment)
        assert all(dept.ward_type == "unconfigured" for dept in snap.departments)
        assert len(bundle.missing_extensions["departments"]) == 5

        # Member 2 freshness helper accepts valid snapshot cleanly
        validate_snapshot_freshness(snap, reference_time=ref_time)

        with pytest.raises(SnapshotValidationError, match="Missing department_extensions"):
            build_operational_snapshot(
                session,
                snapshot_timestamp=ref_time,
                reference_time=ref_time,
                strict_extensions=True,
            )


def test_snapshot_extensions_and_commitments_prevent_double_booking() -> None:
    """Active resource commitments make an 'available' bed ineligible in Member 2 constraints."""
    SessionFactory = _sqlite_session()
    ref_time = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)

    with SessionFactory() as session:
        dept = Department(code="ER", name="Emergency", floor="1")
        session.add(dept)
        session.flush()

        bed = Bed(
            bed_number="ER-102",
            department_id=dept.id,
            ward_type="emergency",
            status="available",
            is_critical=False,
        )
        staff = StaffMember(
            employee_code="NRS-201",
            full_name="Nurse 1",
            role="nurse",
            department_id=dept.id,
            shift="day",
            availability_status="available",
        )
        equip = EquipmentItem(
            asset_tag="EQ-VENT-003",
            name="Transport Ventilator",
            department_id=dept.id,
            status="available",
        )
        session.add_all([bed, staff, equip])
        session.flush()

        session.add_all(
            [
                DepartmentExtension(department_id=dept.id, ward_type="emergency"),
                BedExtension(bed_id=bed.id),
                StaffExtension(
                    staff_id=staff.id,
                    qualifications=["triage"],
                    confirmed_available=True,
                    hours_worked_week_to_date=16.0,
                    max_weekly_hours=48.0,
                    last_shift_end_utc=datetime(2026, 12, 17, 15, 0, tzinfo=timezone.utc),
                    allowed_departments=["ER"],
                ),
                EquipmentExtension(
                    equipment_id=equip.id,
                    equipment_type="ventilator",
                    is_portable=True,
                    transfer_setup_mins=15,
                    allowed_transfer_departments=["ER", "ICU"],
                ),
                ResourceCommitment(
                    resource_type="bed",
                    resource_code="ER-102",
                    request_id="REQ-BOOKED",
                    commitment_kind="booking",
                    department_code="ER",
                    start_time=datetime(2026, 12, 18, 10, 30, tzinfo=timezone.utc),
                    end_time=datetime(2026, 12, 18, 14, 30, tzinfo=timezone.utc),
                ),
                ResourceCommitment(
                    resource_type="equipment",
                    resource_code="EQ-VENT-003",
                    commitment_kind="maintenance",
                    department_code="ER",
                    start_time=datetime(2026, 12, 18, 16, 0, tzinfo=timezone.utc),
                    end_time=datetime(2026, 12, 18, 17, 0, tzinfo=timezone.utc),
                ),
            ]
        )
        session.commit()

        snap = build_operational_snapshot(
            session,
            snapshot_timestamp=ref_time,
            reference_time=ref_time,
            strict_extensions=True,
        )
        assert snap.staff[0].confirmed_available is True
        assert snap.staff[0].qualifications == ["triage"]
        assert snap.equipment[0].is_portable is True
        assert len(snap.equipment[0].maintenance_intervals) == 1
        assert len(snap.existing_bed_commitments["ER-102"]) == 1

        demo_policy = get_demo_synthetic_policy(domain="bed").policy
        req = PatientAllocationRequest(
            request_id="REQ-NEW",
            patient_id="PAT-901",
            department_code="ER",
            start_time=datetime(2026, 12, 18, 11, 0, tzinfo=timezone.utc),
            end_time=datetime(2026, 12, 18, 13, 0, tzinfo=timezone.utc),
        )
        eligible, reasons = check_bed_eligibility(
            snap.beds[0],
            req,
            demo_policy,
            snap.existing_bed_commitments,
        )
        assert eligible is False
        assert "conflicting_reservation" in reasons


def test_snapshot_rejects_naive_stale_and_future_timestamps_and_normalizes_utc() -> None:
    """Reject naive, stale, and future snapshots while normalizing offset-aware timestamps."""
    SessionFactory = _sqlite_session()
    ref_utc = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)

    with SessionFactory() as session:
        dept = Department(code="MED", name="Medicine", floor="2")
        session.add(dept)
        session.commit()

        # Offset-aware +05:30 timestamp equal to 10:00 UTC normalizes to UTC
        ist_snap = datetime(2026, 12, 18, 15, 30, tzinfo=IST_TZ)
        snap = build_operational_snapshot(
            session,
            snapshot_timestamp=ist_snap,
            reference_time=ref_utc,
        )
        assert snap.snapshot_timestamp == ref_utc
        assert snap.snapshot_timestamp.tzinfo == timezone.utc

        # Naive snapshot_timestamp rejected
        with pytest.raises(SnapshotValidationError, match="naive datetime rejected"):
            build_operational_snapshot(
                session,
                snapshot_timestamp=datetime(2026, 12, 18, 10, 0),
                reference_time=ref_utc,
            )

        # Stale snapshot rejected
        with pytest.raises(StaleSnapshotError, match="stale"):
            build_operational_snapshot(
                session,
                snapshot_timestamp=ref_utc - timedelta(minutes=75),
                reference_time=ref_utc,
                max_snapshot_staleness_mins=60.0,
            )

        # Future-dated snapshot rejected
        with pytest.raises(FutureSnapshotError, match="future-dated"):
            build_operational_snapshot(
                session,
                snapshot_timestamp=ref_utc + timedelta(minutes=5),
                reference_time=ref_utc,
            )


def test_snapshot_rejects_orphan_equipment_without_department() -> None:
    """Equipment without a department FK cannot invent a department assignment."""
    SessionFactory = _sqlite_session()
    ref_utc = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)

    with SessionFactory() as session:
        session.add(Department(code="ER", name="Emergency", floor="1"))
        session.add(EquipmentItem(asset_tag="EQ-MON-999", name="Unassigned Monitor", department_id=None))
        session.commit()

        with pytest.raises(SnapshotValidationError, match="must belong to a valid department"):
            build_operational_snapshot(
                session,
                snapshot_timestamp=ref_utc,
                reference_time=ref_utc,
            )


def test_policy_service_provenance_validation_and_missing_rejection() -> None:
    """Policy service separates demo vs approved policies and fails closed when absent."""
    # Omitting approved policy without explicit opt-in raises MissingOptimizationPolicyError
    with pytest.raises(MissingOptimizationPolicyError, match="cannot be silently assumed"):
        resolve_optimization_policy()

    # Explicit demo opt-in returns synthetic_test_policy (never marked clinically approved)
    demo_res = resolve_optimization_policy(
        allow_synthetic_demo_policy=True,
        fulfillment_mode="partial",
    )
    assert demo_res.policy.policy_source == "synthetic_test_policy"
    assert demo_res.policy.fulfillment_mode == "partial"
    assert demo_res.is_demo_only is True
    assert demo_res.clinically_approved is False

    # Passing synthetic_test_policy into approved-policy builder must fail
    with pytest.raises(MissingOptimizationPolicyError, match="policy_source='caller_approved_policy'"):
        build_caller_approved_policy(demo_res.policy)

    # Incomplete caller_approved_policy missing mandatory HR/clinical settings fails
    incomplete = OptimizationPolicyConfig(
        policy_source="caller_approved_policy",
        bed_compatibility_rules={"ER": ["emergency"]},
        critical_bed_policy_configured=False,
    )
    with pytest.raises(MissingOptimizationPolicyError):
        validate_policy_for_domain(incomplete, domain="bed")

    # Complete caller_approved_policy succeeds and preserves strict/partial mode
    approved = OptimizationPolicyConfig(
        policy_version="hospital_approved_v1",
        policy_source="caller_approved_policy",
        fulfillment_mode="strict",
        bed_compatibility_rules={"ER": ["emergency"]},
        critical_bed_policy_configured=True,
        staffing_requirements_configured=True,
        max_weekly_hours=44.0,
        min_rest_hours_between_shifts=12.0,
        equipment_policy_configured=True,
        emergency_policy_configured=True,
    )
    approved_res = resolve_optimization_policy(
        approved_policy=approved,
        fulfillment_mode="strict",
        domain="multi_resource",
    )
    assert approved_res.policy_source == "caller_approved_policy"
    assert approved_res.is_demo_only is False
    assert approved_res.clinically_approved is True
    assert approved_res.policy.max_weekly_hours == 44.0

