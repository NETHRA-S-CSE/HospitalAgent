"""Pytest suite for OR-Tools CP-SAT equipment allocation optimizer (STEP 10)."""

from datetime import datetime, timedelta, timezone

from intelligence.optimization.equipment_optimizer import optimize_equipment_allocation
from intelligence.optimization.schemas import (
    EquipmentRequest,
    EquipmentResource,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    TimeInterval,
)


def _t0() -> datetime:
    return datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)


def _eq_policy(mode: str = "partial") -> OptimizationPolicyConfig:
    return OptimizationPolicyConfig(
        policy_source="synthetic_test_policy",
        fulfillment_mode=mode,  # type: ignore[arg-type]
        equipment_policy_configured=True,
        allow_equipment_transfers=True,
        max_transfer_time_mins=30,
        solver_num_workers=1,
        random_seed=42,
    )


def test_equipment_compatibility_maintenance_in_use_and_portability() -> None:
    """Rejects maintenance, patient-supporting in_use (even low util%), and non-portable transfers."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="eq1",
        snapshot_timestamp=t0,
        equipment=[
            EquipmentResource(asset_tag="VENT-MNT", equipment_type="ventilator", department_code="ICU", status="maintenance", is_portable=True),
            EquipmentResource(
                asset_tag="VENT-INUSE", equipment_type="ventilator", department_code="ICU",
                status="in_use", utilization_pct=20.0, supporting_patient_id="PAT-1", is_portable=True,
            ),
            EquipmentResource(asset_tag="VENT-NONPORT", equipment_type="ventilator", department_code="MED", status="available", is_portable=False),
            EquipmentResource(asset_tag="VENT-PORT-ER", equipment_type="ventilator", department_code="ER", status="available", is_portable=True, transfer_setup_mins=10),
        ],
    )
    reqs = [
        EquipmentRequest(
            request_id="REQ-1", department_code="ICU", equipment_type="ventilator",
            start_time=t0, end_time=t0 + timedelta(hours=6), required_quantity=1,
        )
    ]
    res = optimize_equipment_allocation(snap, reqs, _eq_policy("strict"), reference_time=t0)
    assert res.solver_status == "OPTIMAL"
    assert res.fulfillment_status == "COMPLETE"
    assert res.validation_passed is True
    assert [p.resource_id for p in res.proposed_assignments] == ["VENT-PORT-ER"]
    assert res.proposed_assignments[0].is_transfer is True
    assert len(res.domain_details["proposed_transfers"]) == 1


def test_overlapping_bookings_maintenance_windows_and_reservation_locks() -> None:
    """Protects existing bookings, scheduled maintenance intervals, and locked reservations."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="eq2",
        snapshot_timestamp=t0,
        equipment=[
            EquipmentResource(
                asset_tag="MON-1", equipment_type="patient_monitor", department_code="ER", status="available",
                existing_bookings=[TimeInterval(start_time=t0, end_time=t0 + timedelta(hours=3), reason="booked")],
            ),
            EquipmentResource(
                asset_tag="MON-2", equipment_type="patient_monitor", department_code="ER", status="available",
                maintenance_intervals=[TimeInterval(start_time=t0 + timedelta(hours=2), end_time=t0 + timedelta(hours=5), reason="pm")],
            ),
            EquipmentResource(
                asset_tag="MON-RES", equipment_type="patient_monitor", department_code="ER", status="reserved",
                reserved_for_request_id="REQ-AUTH",
            ),
        ],
    )
    reqs = [
        EquipmentRequest(
            request_id="REQ-AUTH", department_code="ER", equipment_type="patient_monitor",
            start_time=t0 + timedelta(hours=1), end_time=t0 + timedelta(hours=4),
            required_quantity=1, is_authorized_for_reserved=True,
        ),
        EquipmentRequest(
            request_id="REQ-OTHER", department_code="ER", equipment_type="patient_monitor",
            start_time=t0 + timedelta(hours=1), end_time=t0 + timedelta(hours=4),
            required_quantity=1,
        ),
    ]
    res = optimize_equipment_allocation(snap, reqs, _eq_policy("partial"), reference_time=t0)
    assert res.solver_status == "OPTIMAL"
    assert res.fulfillment_status == "PARTIAL"
    assert res.validation_passed is True
    assert [(p.request_id, p.resource_id) for p in res.proposed_assignments] == [("REQ-AUTH", "MON-RES")]
    assert [u.request_id for u in res.unallocated_requests] == ["REQ-OTHER"]
