"""Pytest suite for joint OR-Tools CP-SAT emergency resource optimizer (STEP 10)."""

from datetime import datetime, timedelta, timezone

from intelligence.optimization.emergency_optimizer import optimize_emergency_resources
from intelligence.optimization.schemas import (
    BedResource,
    EmergencyResourceRequest,
    EquipmentResource,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    StaffResource,
)


def _t0() -> datetime:
    return datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)


def _emg_policy(mode: str = "partial") -> OptimizationPolicyConfig:
    return OptimizationPolicyConfig(
        policy_source="synthetic_test_policy",
        fulfillment_mode=mode,  # type: ignore[arg-type]
        bed_compatibility_rules={"ER": ["emergency", "icu"], "ICU": ["icu"]},
        critical_bed_policy_configured=True,
        allow_cross_department_bed_transfer=True,
        staffing_requirements_configured=True,
        max_weekly_hours=48.0,
        min_rest_hours_between_shifts=12.0,
        allow_staff_cross_dept_reassignment=True,
        equipment_policy_configured=True,
        allow_equipment_transfers=True,
        emergency_policy_configured=True,
        solver_num_workers=1,
        random_seed=42,
    )


def test_complete_emergency_bundle_fulfillment_and_missing_mandatory_resource() -> None:
    """Simultaneously fulfills valid bundles and rejects bundles missing a mandatory category."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="emg1",
        snapshot_timestamp=t0,
        beds=[
            BedResource(bed_number="ER-CRIT-1", department_code="ER", ward_type="emergency", status="available", is_critical=True),
            BedResource(bed_number="ER-GEN-1", department_code="ER", ward_type="emergency", status="available", is_critical=False),
        ],
        staff=[
            StaffResource(employee_code="DOC-1", role="doctor", department_code="ER", confirmed_available=True, qualifications=["acls"], hours_worked_week_to_date=10.0),
            StaffResource(employee_code="NUR-1", role="nurse", department_code="ER", confirmed_available=True, qualifications=["acls"], hours_worked_week_to_date=10.0),
        ],
        equipment=[
            # Only ONE ventilator available -> only ONE bundle can be completed!
            EquipmentResource(asset_tag="VENT-1", equipment_type="ventilator", department_code="ER", is_portable=True, status="available"),
        ],
    )
    reqs = [
        EmergencyResourceRequest(
            request_id="EMG-LOW", patient_id="PAT-1", department_code="ER",
            priority_level="urgent", external_priority_weight=2,
            start_time=t0, end_time=t0 + timedelta(hours=3),
            requires_bed=True, requires_critical_bed=False,
            required_staff_roles={"doctor": 1, "nurse": 1}, required_qualifications=["acls"],
            required_equipment_types={"ventilator": 1}, allow_partial_bundle=False,
        ),
        EmergencyResourceRequest(
            request_id="EMG-HIGH", patient_id="PAT-2", department_code="ER",
            priority_level="critical", external_priority_weight=10,
            start_time=t0, end_time=t0 + timedelta(hours=3),
            requires_bed=True, requires_critical_bed=True,
            required_staff_roles={"doctor": 1, "nurse": 1}, required_qualifications=["acls"],
            required_equipment_types={"ventilator": 1}, allow_partial_bundle=False,
        ),
    ]

    strict_res = optimize_emergency_resources(snap, reqs, _emg_policy("strict"), reference_time=t0)
    assert strict_res.solver_status == "INFEASIBLE"

    partial_res = optimize_emergency_resources(snap, reqs, _emg_policy("partial"), reference_time=t0)
    assert partial_res.solver_status == "OPTIMAL"
    assert partial_res.fulfillment_status == "PARTIAL"
    assert partial_res.validation_passed is True
    assert partial_res.domain_details["fully_fulfilled_request_ids"] == ["EMG-HIGH"]
    assert partial_res.domain_details["partially_fulfilled_request_ids"] == []
    # No wasted bed/staff should be locked onto unfulfilled EMG-LOW when allow_partial_bundle=False
    assert all(p.request_id == "EMG-HIGH" for p in partial_res.proposed_assignments)
    assert partial_res.unallocated_requests[0].request_id == "EMG-LOW"


def test_coordinated_partial_bundle_when_explicitly_permitted() -> None:
    """Allows partial components ONLY when both policy=partial and allow_partial_bundle=True."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="emg2",
        snapshot_timestamp=t0,
        beds=[BedResource(bed_number="ER-1", department_code="ER", ward_type="emergency", status="available", is_critical=True)],
        staff=[StaffResource(employee_code="DOC-1", role="doctor", department_code="ER", confirmed_available=True, hours_worked_week_to_date=10.0)],
        equipment=[],  # ventilator missing
    )
    req = [
        EmergencyResourceRequest(
            request_id="EMG-PART", patient_id="PAT-P", department_code="ER",
            start_time=t0, end_time=t0 + timedelta(hours=2),
            requires_bed=True, requires_critical_bed=True,
            required_staff_roles={"doctor": 1},
            required_equipment_types={"ventilator": 1},
            allow_partial_bundle=True,
        )
    ]
    res = optimize_emergency_resources(snap, req, _emg_policy("partial"), reference_time=t0)
    assert res.solver_status == "OPTIMAL"
    assert res.fulfillment_status == "PARTIAL"
    assert res.validation_passed is True
    assert res.domain_details["partially_fulfilled_request_ids"] == ["EMG-PART"]
    assert res.unallocated_requests[0].missing_resource_categories == ["equipment:ventilator"]


def test_atomic_emergency_blocking_vs_rolled_back_diagnostics() -> None:
    """When one mandatory category is missing on an atomic bundle, diagnostics isolate the blocker."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="emg-diag",
        snapshot_timestamp=t0,
        beds=[BedResource(bed_number="ER-1", department_code="ER", ward_type="emergency", status="available", is_critical=True)],
        staff=[
            StaffResource(employee_code="DOC-1", role="doctor", department_code="ER", confirmed_available=True, qualifications=["acls"], hours_worked_week_to_date=10.0),
            StaffResource(employee_code="NUR-1", role="nurse", department_code="ER", confirmed_available=True, qualifications=["triage"], hours_worked_week_to_date=10.0),
        ],
        equipment=[EquipmentResource(asset_tag="VENT-1", equipment_type="ventilator", department_code="ER", is_portable=True, status="available")],
    )
    req = [
        EmergencyResourceRequest(
            request_id="EMG-ACLS", patient_id="PAT-A", department_code="ER",
            start_time=t0, end_time=t0 + timedelta(hours=4),
            requires_bed=True, requires_critical_bed=True,
            required_staff_roles={"doctor": 1, "nurse": 1},
            required_qualifications=["acls"],
            required_equipment_types={"ventilator": 1},
            allow_partial_bundle=False,
        )
    ]
    res = optimize_emergency_resources(snap, req, _emg_policy("partial"), reference_time=t0)
    assert res.solver_status == "OPTIMAL"
    assert res.fulfillment_status == "NONE"
    assert res.proposed_assignments == []
    unalloc = res.unallocated_requests[0]
    assert unalloc.missing_resource_categories == ["staff:nurse"]
    assert "missing_staff_nurse" in unalloc.diagnostic_codes
    assert "atomic_bundle_blocked" in unalloc.diagnostic_codes
    diag_detail = res.domain_details["unallocated_diagnostics"][0]
    assert diag_detail["blocking_categories"] == ["staff:nurse"]
    assert diag_detail["rolled_back_bundle_categories"] == ["bed", "staff:doctor", "equipment:ventilator"]
