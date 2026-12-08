"""Shared hard-constraint eligibility checks and policy validation helpers."""

from __future__ import annotations

from datetime import datetime, timezone

from intelligence.optimization.schemas import (
    BedResource,
    ConstraintViolation,
    EquipmentRequest,
    EquipmentResource,
    MissingOptimizationPolicyError,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    PatientAllocationRequest,
    StaffResource,
    StaffShiftRequirement,
    StaleSnapshotError,
    TimeInterval,
)


def intervals_overlap(
    start_a: datetime,
    end_a: datetime,
    start_b: datetime,
    end_b: datetime,
) -> bool:
    """Return True when two half-open intervals [start, end) intersect."""
    return start_a < end_b and start_b < end_a


def gap_hours_between(
    end_a: datetime,
    start_b: datetime,
) -> float:
    """Return non-overlapping gap in hours from end_a to start_b (negative if overlapping)."""
    return (start_b - end_a).total_seconds() / 3600.0


def validate_snapshot_freshness(
    snapshot: OperationalResourceSnapshot,
    reference_time: datetime | None = None,
) -> None:
    """Reject stale snapshots relative to reference_time (defaults to UTC now or snapshot_timestamp)."""
    ref = (
        reference_time.astimezone(timezone.utc)
        if reference_time is not None and reference_time.tzinfo is not None
        else snapshot.snapshot_timestamp
    )
    age_mins = abs((ref - snapshot.snapshot_timestamp).total_seconds()) / 60.0
    if age_mins > snapshot.max_snapshot_staleness_mins:
        raise StaleSnapshotError(
            f"Snapshot '{snapshot.snapshot_id}' is stale ({age_mins:.1f} mins old > "
            f"{snapshot.max_snapshot_staleness_mins:.1f} mins max)."
        )


def resolve_effective_weekly_limit(
    staff: StaffResource,
    policy: OptimizationPolicyConfig,
) -> float | None:
    """Return the strictest configured weekly hour limit without fabricating missing policy."""
    limits = [
        val
        for val in (policy.max_weekly_hours, staff.max_weekly_hours)
        if val is not None
    ]
    return min(limits) if limits else None


def detect_existing_staff_violations(
    staff_list: list[StaffResource],
    policy: OptimizationPolicyConfig,
) -> list[ConstraintViolation]:
    """Audit pre-existing historical/committed weekly-hour violations before optimization."""
    violations: list[ConstraintViolation] = []
    for member in staff_list:
        limit = resolve_effective_weekly_limit(member, policy)
        if limit is None:
            continue
        prior_hours = member.hours_worked_week_to_date + member.committed_hours_outside_horizon
        if prior_hours > limit + 1e-6:
            violations.append(
                ConstraintViolation(
                    violation_code="existing_weekly_hours_exceeded",
                    severity="historical",
                    resource_category="staff",
                    resource_id=member.employee_code,
                    message=(
                        f"{member.employee_code} already has {prior_hours:.2f}h worked/committed "
                        f"prior to optimization (exceeds limit {limit:.2f}h); 0 new hours permitted."
                    ),
                )
            )
    return violations


def check_bed_eligibility(
    bed: BedResource,
    request: PatientAllocationRequest,
    policy: OptimizationPolicyConfig,
    snapshot_bed_commitments: dict[str, list[TimeInterval]],
) -> tuple[bool, list[str]]:
    """Verify every hard operational constraint for assigning patient request to bed."""
    if policy.bed_compatibility_rules is None or not policy.critical_bed_policy_configured:
        raise MissingOptimizationPolicyError(
            "Bed allocation requires explicit 'bed_compatibility_rules' and "
            "'critical_bed_policy_configured=True' in OptimizationPolicyConfig."
        )

    reasons: list[str] = []

    if bed.status == "occupied":
        reasons.append("bed_occupied")
    elif bed.status == "maintenance":
        reasons.append("bed_under_maintenance")
    elif bed.status == "reserved":
        if not (
            request.is_authorized_for_reserved_bed
            or bed.reserved_for_request_id == request.request_id
        ):
            reasons.append("conflicting_reservation")

    if bed.locked_for_request_id is not None and bed.locked_for_request_id != request.request_id:
        reasons.append("conflicting_reservation")

    if request.locked_bed_number is not None and bed.bed_number != request.locked_bed_number:
        reasons.append("locked_to_different_bed")

    # Confirmed future availability only (never inferred from occupancy forecasts)
    if bed.confirmed_available_from is not None and bed.confirmed_available_from > request.start_time:
        reasons.append("bed_not_yet_confirmed_available")

    # Compatibility policy check (caller/policy configured)
    allowed_wards = policy.bed_compatibility_rules.get(request.department_code)
    if allowed_wards is None:
        reasons.append("missing_department_compatibility_rule")
    else:
        allowed_set = {w.strip().lower() for w in allowed_wards}
        if bed.ward_type not in allowed_set:
            reasons.append("no_compatible_bed")

    if request.required_ward_types and bed.ward_type not in set(request.required_ward_types):
        reasons.append("no_compatible_bed")

    if request.requires_critical and not bed.is_critical:
        reasons.append("critical_bed_required")

    # Department transfer rules
    if bed.department_code != request.department_code:
        if not policy.allow_cross_department_bed_transfer:
            reasons.append("cross_department_transfer_disabled")
        elif (
            request.allowed_transfer_departments
            and bed.department_code not in set(request.allowed_transfer_departments)
        ):
            reasons.append("department_transfer_not_permitted")

    # Existing booking / commitment overlaps
    all_intervals = list(bed.existing_bookings) + list(snapshot_bed_commitments.get(bed.bed_number, []))
    for interval in all_intervals:
        if intervals_overlap(request.start_time, request.end_time, interval.start_time, interval.end_time):
            reasons.append("conflicting_reservation")
            break

    return (len(reasons) == 0), sorted(set(reasons))


def check_staff_eligibility(
    staff: StaffResource,
    shift: StaffShiftRequirement,
    policy: OptimizationPolicyConfig,
    snapshot_staff_commitments: dict[str, list[TimeInterval]],
) -> tuple[bool, list[str]]:
    """Verify every hard operational constraint for assigning staff to shift."""
    if not policy.staffing_requirements_configured or policy.max_weekly_hours is None:
        raise MissingOptimizationPolicyError(
            "Staff scheduling requires explicit 'staffing_requirements_configured=True' and "
            "'max_weekly_hours' in OptimizationPolicyConfig."
        )

    reasons: list[str] = []

    if staff.is_on_leave_or_absent or staff.availability_status == "on_leave":
        reasons.append("staff_on_leave_or_absent")

    if not staff.confirmed_available:
        reasons.append("staff_availability_unconfirmed")

    if staff.confirmed_available_intervals:
        covered = any(
            win.start_time <= shift.start_time and win.end_time >= shift.end_time
            for win in staff.confirmed_available_intervals
        )
        if not covered:
            reasons.append("outside_confirmed_availability_window")

    if staff.role != shift.role:
        reasons.append("role_mismatch")

    req_quals = set(shift.required_qualifications)
    if req_quals and not req_quals.issubset(set(staff.qualifications)):
        reasons.append("no_qualified_available_staff")

    if staff.department_code != shift.department_code:
        if not (policy.allow_staff_cross_dept_reassignment and shift.allow_cross_dept_reassignment):
            reasons.append("department_reassignment_disabled")
        elif staff.allowed_departments and shift.department_code not in set(staff.allowed_departments):
            reasons.append("department_reassignment_not_permitted")

    # Weekly working-hour check including worked + external committed hours
    limit = resolve_effective_weekly_limit(staff, policy)
    if limit is not None:
        prior = staff.hours_worked_week_to_date + staff.committed_hours_outside_horizon
        if prior > limit + 1e-6:
            reasons.append("working_hour_limit_already_exceeded")
        elif prior + shift.duration_hours > limit + 1e-6:
            reasons.append("working_hour_limit_reached")

    # Rest period & interval overlap against prior shifts and external commitments
    min_rest = float(policy.min_rest_hours_between_shifts or 0.0)
    if staff.last_shift_end_utc is not None:
        if staff.last_shift_end_utc > shift.start_time:
            reasons.append("shift_overlap")
        elif gap_hours_between(staff.last_shift_end_utc, shift.start_time) < min_rest - 1e-6:
            reasons.append("insufficient_rest_period")

    existing_intervals = list(staff.existing_shift_intervals) + list(
        snapshot_staff_commitments.get(staff.employee_code, [])
    )
    for iv in existing_intervals:
        if intervals_overlap(shift.start_time, shift.end_time, iv.start_time, iv.end_time):
            reasons.append("shift_overlap")
        else:
            if iv.end_time <= shift.start_time and gap_hours_between(iv.end_time, shift.start_time) < min_rest - 1e-6:
                reasons.append("insufficient_rest_period")
            if shift.end_time <= iv.start_time and gap_hours_between(shift.end_time, iv.start_time) < min_rest - 1e-6:
                reasons.append("insufficient_rest_period")

    return (len(reasons) == 0), sorted(set(reasons))


def shifts_conflict_for_same_staff(
    shift_a: StaffShiftRequirement,
    shift_b: StaffShiftRequirement,
    min_rest_hours: float,
) -> bool:
    """Return True if two shifts overlap or violate minimum rest period when assigned to one person."""
    if intervals_overlap(shift_a.start_time, shift_a.end_time, shift_b.start_time, shift_b.end_time):
        return True
    if shift_a.end_time <= shift_b.start_time:
        return gap_hours_between(shift_a.end_time, shift_b.start_time) < min_rest_hours - 1e-6
    if shift_b.end_time <= shift_a.start_time:
        return gap_hours_between(shift_b.end_time, shift_a.start_time) < min_rest_hours - 1e-6
    return False


def check_equipment_eligibility(
    equip: EquipmentResource,
    request: EquipmentRequest,
    policy: OptimizationPolicyConfig,
    snapshot_eq_commitments: dict[str, list[TimeInterval]],
) -> tuple[bool, list[str]]:
    """Verify every hard operational constraint for assigning equipment unit to request."""
    if not policy.equipment_policy_configured:
        raise MissingOptimizationPolicyError(
            "Equipment allocation requires 'equipment_policy_configured=True' in OptimizationPolicyConfig."
        )

    reasons: list[str] = []

    if equip.equipment_type != request.equipment_type:
        reasons.append("equipment_type_mismatch")

    if equip.status == "maintenance":
        reasons.append("equipment_under_maintenance")
    elif equip.status == "in_use":
        reasons.append("equipment_in_use")
    elif equip.status == "reserved":
        if not (
            request.is_authorized_for_reserved
            or equip.reserved_for_request_id == request.request_id
        ):
            reasons.append("conflicting_reservation")

    if equip.supporting_patient_id is not None:
        reasons.append("equipment_supporting_patient")

    if equip.locked_for_request_id is not None and equip.locked_for_request_id != request.request_id:
        reasons.append("conflicting_reservation")

    # Cross-department portability and transfer setup time
    if equip.department_code != request.department_code:
        if not equip.is_portable:
            reasons.append("non_portable_equipment")
        elif not (policy.allow_equipment_transfers and request.allow_transfer):
            reasons.append("equipment_transfer_disabled")
        else:
            if (
                equip.allowed_transfer_departments
                and request.department_code not in set(equip.allowed_transfer_departments)
            ):
                reasons.append("department_transfer_not_permitted")
            max_tx = (
                request.max_transfer_time_mins
                if request.max_transfer_time_mins is not None
                else policy.max_transfer_time_mins
            )
            if equip.transfer_setup_mins > max_tx:
                reasons.append("transfer_setup_time_exceeded")

    # Maintenance & booking intervals
    for maint in equip.maintenance_intervals:
        if intervals_overlap(request.start_time, request.end_time, maint.start_time, maint.end_time):
            reasons.append("equipment_under_maintenance")
            break

    bookings = list(equip.existing_bookings) + list(snapshot_eq_commitments.get(equip.asset_tag, []))
    for booking in bookings:
        if intervals_overlap(request.start_time, request.end_time, booking.start_time, booking.end_time):
            reasons.append("conflicting_reservation")
            break

    return (len(reasons) == 0), sorted(set(reasons))
