"""Pytest suite for OR-Tools CP-SAT staff scheduling optimizer (STEP 10)."""

from datetime import datetime, timedelta, timezone

import pytest

from intelligence.optimization.schemas import (
    MissingOptimizationPolicyError,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    StaffResource,
    StaffShiftRequirement,
)
from intelligence.optimization.staff_optimizer import optimize_staff_allocation


def _t0() -> datetime:
    return datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)


def _staff_policy(mode: str = "strict", *, max_h: float = 48.0, rest_h: float = 12.0, allow_tx: bool = False) -> OptimizationPolicyConfig:
    return OptimizationPolicyConfig(
        policy_source="synthetic_test_policy",
        fulfillment_mode=mode,  # type: ignore[arg-type]
        staffing_requirements_configured=True,
        max_weekly_hours=max_h,
        min_rest_hours_between_shifts=rest_h,
        allow_staff_cross_dept_reassignment=allow_tx,
        solver_num_workers=1,
        random_seed=42,
    )


def test_staff_qualifications_availability_and_missing_policy() -> None:
    """Enforces confirmed availability, qualifications, leave rejection, and missing policy."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="st1",
        snapshot_timestamp=t0,
        staff=[
            StaffResource(
                employee_code="NUR-UNCONF", role="nurse", department_code="ER",
                confirmed_available=False, qualifications=["acls", "triage"], hours_worked_week_to_date=16.0,
            ),
            StaffResource(
                employee_code="NUR-LEAVE", role="nurse", department_code="ER",
                confirmed_available=True, is_on_leave_or_absent=True, availability_status="on_leave",
                qualifications=["acls", "triage"], hours_worked_week_to_date=0.0,
            ),
            StaffResource(
                employee_code="NUR-NOQUAL", role="nurse", department_code="ER",
                confirmed_available=True, qualifications=["triage"], hours_worked_week_to_date=8.0,
            ),
            StaffResource(
                employee_code="NUR-OK", role="nurse", department_code="ER",
                confirmed_available=True, qualifications=["acls", "triage"], hours_worked_week_to_date=16.0,
            ),
        ],
    )
    shifts = [
        StaffShiftRequirement(
            shift_id="SH-1", department_code="ER", role="nurse", shift_category="day",
            start_time=t0, end_time=t0 + timedelta(hours=8), required_count=1,
            required_qualifications=["acls", "triage"],
        )
    ]
    res = optimize_staff_allocation(snap, shifts, _staff_policy("strict"), reference_time=t0)
    assert res.solver_status == "OPTIMAL"
    assert res.validation_passed is True
    assert [p.resource_id for p in res.proposed_assignments] == ["NUR-OK"]

    with pytest.raises(MissingOptimizationPolicyError):
        optimize_staff_allocation(
            snap,
            shifts,
            OptimizationPolicyConfig(staffing_requirements_configured=False, max_weekly_hours=None),
            reference_time=t0,
        )


def test_weekly_hour_limit_prior_committed_hours_and_historical_56h_violation() -> None:
    """Staff at 56h historical excess get 0 additional hours; committed hours prevent >48h total."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="st2",
        snapshot_timestamp=t0,
        staff=[
            StaffResource(
                employee_code="DOC-56H", role="doctor", department_code="ER",
                confirmed_available=True, qualifications=["acls"],
                hours_worked_week_to_date=56.0,
            ),
            StaffResource(
                employee_code="DOC-42H-COMMITTED", role="doctor", department_code="ER",
                confirmed_available=True, qualifications=["acls"],
                hours_worked_week_to_date=34.0,
                committed_hours_outside_horizon=8.0,  # 42h total + 8h shift = 50h > 48h!
            ),
            StaffResource(
                employee_code="DOC-32H-OK", role="doctor", department_code="ER",
                confirmed_available=True, qualifications=["acls"],
                hours_worked_week_to_date=32.0,
            ),
        ],
    )
    shifts = [
        StaffShiftRequirement(
            shift_id="SH-DAY", department_code="ER", role="doctor", shift_category="day",
            start_time=t0, end_time=t0 + timedelta(hours=8), required_count=2, required_qualifications=["acls"],
        )
    ]

    strict_res = optimize_staff_allocation(snap, shifts, _staff_policy("strict"), reference_time=t0)
    assert strict_res.solver_status == "INFEASIBLE"
    assert len(strict_res.existing_historical_violations) == 1
    assert strict_res.existing_historical_violations[0].resource_id == "DOC-56H"

    partial_res = optimize_staff_allocation(snap, shifts, _staff_policy("partial"), reference_time=t0)
    assert partial_res.solver_status == "OPTIMAL"
    assert partial_res.fulfillment_status == "PARTIAL"
    assert partial_res.validation_passed is True
    # Only DOC-32H-OK is eligible; DOC-56H and DOC-42H-COMMITTED receive 0 hours
    assert [p.resource_id for p in partial_res.proposed_assignments] == ["DOC-32H-OK"]
    assert partial_res.domain_details["scheduled_hours_per_staff"]["DOC-56H"]["newly_assigned_hours"] == 0.0
    assert partial_res.unallocated_requests[0].allocated_quantity == 1
    assert partial_res.unallocated_requests[0].requested_quantity == 2


def test_shift_overlap_and_rest_period_enforcement() -> None:
    """Enforces no overlapping shifts and minimum 12-hour rest gap between consecutive shifts."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="st3",
        snapshot_timestamp=t0,
        staff=[
            StaffResource(
                employee_code="SUP-1", role="support", department_code="ER",
                confirmed_available=True, hours_worked_week_to_date=0.0,
            )
        ],
    )
    shifts = [
        StaffShiftRequirement(
            shift_id="SH-1", department_code="ER", role="support", shift_category="day",
            start_time=t0, end_time=t0 + timedelta(hours=8), required_count=1,
        ),
        StaffShiftRequirement(
            shift_id="SH-TOO-SOON", department_code="ER", role="support", shift_category="night",
            start_time=t0 + timedelta(hours=14), end_time=t0 + timedelta(hours=22), required_count=1,
        ),
        StaffShiftRequirement(
            shift_id="SH-RESTED", department_code="ER", role="support", shift_category="day",
            start_time=t0 + timedelta(hours=24), end_time=t0 + timedelta(hours=32), required_count=1,
        ),
    ]
    res = optimize_staff_allocation(snap, shifts, _staff_policy("partial", rest_h=12.0), reference_time=t0)
    assert res.solver_status == "OPTIMAL"
    assert res.validation_passed is True
    covered_ids = {p.request_id for p in res.proposed_assignments}
    # Cannot take both SH-1 and SH-TOO-SOON (6h rest < 12h); takes SH-1 and SH-RESTED (16h rest >= 12h)!
    assert covered_ids == {"SH-1", "SH-RESTED"}
