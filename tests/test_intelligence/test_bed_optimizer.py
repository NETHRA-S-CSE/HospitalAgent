"""Pytest suite for OR-Tools CP-SAT bed allocation optimizer (STEP 10)."""

from datetime import datetime, timedelta, timezone

import pytest

from intelligence.optimization.bed_optimizer import optimize_bed_allocation
from intelligence.optimization.schemas import (
    BedResource,
    DepartmentInfo,
    ForecastPlanningContext,
    MissingOptimizationPolicyError,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    PatientAllocationRequest,
    TimeInterval,
)


_RULES = {
    "ER": ["emergency", "general"],
    "MED": ["general"],
    "ICU": ["icu"],
}


def _policy(mode: str = "strict", *, allow_tx: bool = False) -> OptimizationPolicyConfig:
    return OptimizationPolicyConfig(
        policy_source="synthetic_test_policy",
        fulfillment_mode=mode,  # type: ignore[arg-type]
        bed_compatibility_rules=_RULES,
        critical_bed_policy_configured=True,
        allow_cross_department_bed_transfer=allow_tx,
        solver_num_workers=1,
        random_seed=42,
    )


def _t0() -> datetime:
    return datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)


def test_valid_bed_assignment_and_known_optimal_choice() -> None:
    """Manual known-optimal test: prefers non-transfer compatible bed matching lock & critical rules."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="s1",
        snapshot_timestamp=t0,
        departments=[
            DepartmentInfo(code="ER", ward_type="emergency", bed_capacity=2),
            DepartmentInfo(code="ICU", ward_type="icu", bed_capacity=2),
        ],
        beds=[
            BedResource(bed_number="ER-101", department_code="ER", ward_type="emergency", status="available", is_critical=False),
            BedResource(bed_number="ER-102", department_code="ER", ward_type="emergency", status="available", is_critical=True),
            BedResource(bed_number="ICU-301", department_code="ICU", ward_type="icu", status="available", is_critical=True),
        ],
    )
    reqs = [
        PatientAllocationRequest(
            request_id="R1", patient_id="P1", department_code="ER",
            requires_critical=True, priority_level="critical",
            start_time=t0, end_time=t0 + timedelta(hours=4),
        ),
        PatientAllocationRequest(
            request_id="R2", patient_id="P2", department_code="ER",
            requires_critical=False, priority_level="standard",
            start_time=t0, end_time=t0 + timedelta(hours=4),
        ),
    ]
    res = optimize_bed_allocation(snap, reqs, _policy("strict", allow_tx=True), reference_time=t0)
    assert res.solver_status == "OPTIMAL"
    assert res.fulfillment_status == "COMPLETE"
    assert res.validation_passed is True
    assert res.executable is False
    assert res.requires_human_approval is True
    by_req = {p.request_id: p.resource_id for p in res.proposed_assignments}
    # R1 must get critical ER-102; R2 gets ER-101 (unique optimal)
    assert by_req == {"R1": "ER-102", "R2": "ER-101"}


def test_occupied_maintenance_reserved_and_compatibility_enforcement() -> None:
    """Rejects occupied, maintenance, unauthorized reserved, and incompatible ward beds."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="s2",
        snapshot_timestamp=t0,
        beds=[
            BedResource(bed_number="ER-OCC", department_code="ER", ward_type="emergency", status="occupied"),
            BedResource(bed_number="ER-MNT", department_code="ER", ward_type="emergency", status="maintenance"),
            BedResource(bed_number="ER-RES", department_code="ER", ward_type="emergency", status="reserved", reserved_for_request_id="OTHER"),
            BedResource(bed_number="MED-GEN", department_code="MED", ward_type="general", status="available", is_critical=False),
            BedResource(bed_number="ICU-AUTH", department_code="ICU", ward_type="icu", status="reserved", reserved_for_request_id="R-ICU", is_critical=True),
        ],
    )
    reqs = [
        PatientAllocationRequest(
            request_id="R-ER", patient_id="P-ER", department_code="ER",
            start_time=t0, end_time=t0 + timedelta(hours=6),
            allowed_transfer_departments=["MED"],
        ),
        PatientAllocationRequest(
            request_id="R-ICU", patient_id="P-ICU", department_code="ICU",
            requires_critical=True, is_authorized_for_reserved_bed=True,
            start_time=t0, end_time=t0 + timedelta(hours=6),
        ),
    ]
    res = optimize_bed_allocation(snap, reqs, _policy("strict", allow_tx=True), reference_time=t0)
    assert res.solver_status == "OPTIMAL"
    assert res.validation_passed is True
    assigned = {p.request_id: p.resource_id for p in res.proposed_assignments}
    assert assigned == {"R-ER": "MED-GEN", "R-ICU": "ICU-AUTH"}


def test_duplicate_allocation_prevention_strict_infeasible_and_partial() -> None:
    """Prevents overlapping assignments on one bed; verifies strict INFEASIBLE vs partial mode."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="s3",
        snapshot_timestamp=t0,
        beds=[BedResource(bed_number="ER-101", department_code="ER", ward_type="emergency", status="available")],
    )
    overlapping_reqs = [
        PatientAllocationRequest(
            request_id="R1", patient_id="P1", department_code="ER", priority_level="scheduled",
            external_priority_weight=1, start_time=t0, end_time=t0 + timedelta(hours=4),
        ),
        PatientAllocationRequest(
            request_id="R2", patient_id="P2", department_code="ER", priority_level="critical",
            external_priority_weight=10, start_time=t0 + timedelta(hours=1), end_time=t0 + timedelta(hours=5),
        ),
    ]

    strict_res = optimize_bed_allocation(snap, overlapping_reqs, _policy("strict"), reference_time=t0)
    assert strict_res.solver_status == "INFEASIBLE"
    assert strict_res.fulfillment_status == "INFEASIBLE"
    assert strict_res.objective_value is None
    assert len(strict_res.proposed_assignments) == 0

    partial_res = optimize_bed_allocation(snap, overlapping_reqs, _policy("partial"), reference_time=t0)
    assert partial_res.solver_status == "OPTIMAL"
    assert partial_res.fulfillment_status == "PARTIAL"
    assert partial_res.validation_passed is True
    assert len(partial_res.proposed_assignments) == 1
    assert partial_res.proposed_assignments[0].request_id == "R2"
    assert [u.request_id for u in partial_res.unallocated_requests] == ["R1"]


def test_forecast_never_fabricates_discharges_and_missing_policy_fails() -> None:
    """Lower occupancy forecast must NOT unlock occupied beds; missing policy raises error."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="s4",
        snapshot_timestamp=t0,
        beds=[BedResource(bed_number="ER-101", department_code="ER", ward_type="emergency", status="occupied")],
        forecast_context=ForecastPlanningContext(
            bed_forecasts=[{"department_code": "ER", "predicted_occupancy": 0}],
            additional_bed_reserve_by_dept={"ER": 1},
        ),
    )
    req = [PatientAllocationRequest(request_id="R1", patient_id="P1", department_code="ER", start_time=t0, end_time=t0 + timedelta(hours=4))]

    res = optimize_bed_allocation(snap, req, _policy("strict"), reference_time=t0)
    assert res.solver_status == "INFEASIBLE"

    with pytest.raises(MissingOptimizationPolicyError):
        optimize_bed_allocation(
            snap,
            req,
            OptimizationPolicyConfig(bed_compatibility_rules=None, critical_bed_policy_configured=False),
            reference_time=t0,
        )
