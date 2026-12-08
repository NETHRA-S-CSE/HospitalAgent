"""Independent constraint validation for proposed OR-Tools and baseline plans.

Validation operates strictly outside CP-SAT model construction by re-checking raw
operational resource state, eligibility, capacity, overlapping intervals, working-hour
limits, rest periods, maintenance windows, reservations, and emergency resource
bundle consistency. Any plan with a non-empty violation list fails validation and
must never be marked executable.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

from intelligence.optimization.constraints import (
    check_bed_eligibility,
    check_equipment_eligibility,
    check_staff_eligibility,
    gap_hours_between,
    intervals_overlap,
    resolve_effective_weekly_limit,
    validate_snapshot_freshness,
)
from intelligence.optimization.schemas import (
    AllocationProposal,
    ConstraintViolation,
    EmergencyResourceRequest,
    EquipmentRequest,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    OptimizationResult,
    PatientAllocationRequest,
    StaffShiftRequirement,
    StaleSnapshotError,
)


def validate_optimization_result(
    result: OptimizationResult,
    snapshot: OperationalResourceSnapshot,
    *,
    policy: OptimizationPolicyConfig,
    bed_requests: list[PatientAllocationRequest] | None = None,
    staff_shifts: list[StaffShiftRequirement] | None = None,
    equipment_requests: list[EquipmentRequest] | None = None,
    emergency_requests: list[EmergencyResourceRequest] | None = None,
    reference_time: datetime | None = None,
) -> list[ConstraintViolation]:
    """Independently verify every proposed assignment and global hard invariant."""
    violations: list[ConstraintViolation] = []

    # 1. Snapshot freshness & identity match
    if result.snapshot_id != snapshot.snapshot_id or result.snapshot_timestamp != snapshot.snapshot_timestamp:
        violations.append(
            ConstraintViolation(
                violation_code="snapshot_mismatch",
                severity="error",
                resource_category="snapshot",
                resource_id=snapshot.snapshot_id,
                message="Result snapshot metadata does not match target OperationalResourceSnapshot.",
            )
        )
    try:
        validate_snapshot_freshness(snapshot, reference_time=reference_time)
    except StaleSnapshotError as exc:
        violations.append(
            ConstraintViolation(
                violation_code="stale_snapshot",
                severity="error",
                resource_category="snapshot",
                resource_id=snapshot.snapshot_id,
                message=str(exc),
            )
        )

    beds_by_num = {b.bed_number: b for b in snapshot.beds}
    staff_by_code = {s.employee_code: s for s in snapshot.staff}
    equip_by_tag = {e.asset_tag: e for e in snapshot.equipment}
    dept_cap_map = {d.code: d.bed_capacity for d in snapshot.departments}

    bed_req_map = {r.request_id: r for r in (bed_requests or [])}
    shift_map = {s.shift_id: s for s in (staff_shifts or [])}
    eq_req_map = {r.request_id: r for r in (equipment_requests or [])}
    emg_req_map = {r.request_id: r for r in (emergency_requests or [])}

    bed_assignments_by_bed: dict[str, list[AllocationProposal]] = defaultdict(list)
    bed_assignments_by_req: dict[str, list[AllocationProposal]] = defaultdict(list)
    staff_assignments_by_emp: dict[str, list[AllocationProposal]] = defaultdict(list)
    staff_assignments_by_shift: dict[str, list[AllocationProposal]] = defaultdict(list)
    eq_assignments_by_tag: dict[str, list[AllocationProposal]] = defaultdict(list)
    eq_assignments_by_req: dict[str, list[AllocationProposal]] = defaultdict(list)
    emg_props_by_req: dict[str, list[AllocationProposal]] = defaultdict(list)

    for prop in result.proposed_assignments:
        if prop.resource_category == "bed":
            bed = beds_by_num.get(prop.resource_id)
            if bed is None:
                violations.append(
                    ConstraintViolation(
                        violation_code="fabricated_bed_resource",
                        severity="error",
                        resource_category="bed",
                        resource_id=prop.resource_id,
                        request_id=prop.request_id,
                        message=f"Bed '{prop.resource_id}' does not exist in operational snapshot.",
                    )
                )
                continue
            req = bed_req_map.get(prop.request_id)
            if req is None and prop.request_id in emg_req_map:
                emg = emg_req_map[prop.request_id]
                req = PatientAllocationRequest(
                    request_id=emg.request_id,
                    patient_id=emg.patient_id,
                    department_code=emg.department_code,
                    required_ward_types=emg.required_ward_types,
                    requires_critical=emg.requires_critical_bed,
                    priority_level=emg.priority_level,
                    start_time=emg.start_time,
                    end_time=emg.end_time,
                    allowed_transfer_departments=[d.code for d in snapshot.departments] if emg.allow_cross_dept_resources else [],
                )
            if req is None:
                violations.append(
                    ConstraintViolation(
                        violation_code="unknown_request_id",
                        severity="error",
                        resource_category="bed",
                        resource_id=prop.resource_id,
                        request_id=prop.request_id,
                        message=f"Unknown bed request '{prop.request_id}'.",
                    )
                )
                continue
            ok, reasons = check_bed_eligibility(
                bed,
                req,
                policy,
                snapshot.existing_bed_commitments,
            )
            if not ok:
                violations.append(
                    ConstraintViolation(
                        violation_code=",".join(reasons),
                        severity="error",
                        resource_category="bed",
                        resource_id=prop.resource_id,
                        request_id=prop.request_id,
                        message=f"Bed '{prop.resource_id}' fails eligibility for '{prop.request_id}': {reasons}",
                    )
                )
            bed_assignments_by_bed[prop.resource_id].append(prop)
            bed_assignments_by_req[prop.request_id].append(prop)
            if prop.request_id in emg_req_map:
                emg_props_by_req[prop.request_id].append(prop)

        elif prop.resource_category == "staff":
            emp = staff_by_code.get(prop.resource_id)
            if emp is None:
                violations.append(
                    ConstraintViolation(
                        violation_code="fabricated_staff_resource",
                        severity="error",
                        resource_category="staff",
                        resource_id=prop.resource_id,
                        request_id=prop.request_id,
                        message=f"Staff member '{prop.resource_id}' does not exist in snapshot.",
                    )
                )
                continue
            shift_req = shift_map.get(prop.request_id)
            if shift_req is None and prop.request_id in emg_req_map:
                emg = emg_req_map[prop.request_id]
                role_name = prop.role or emp.role
                shift_req = StaffShiftRequirement(
                    shift_id=emg.request_id,
                    department_code=emg.department_code,
                    role=role_name,  # type: ignore[arg-type]
                    shift_category=emp.home_shift,
                    start_time=emg.start_time,
                    end_time=emg.end_time,
                    required_count=emg.required_staff_roles.get(role_name, 1),  # type: ignore[arg-type]
                    required_qualifications=emg.required_qualifications,
                    allow_cross_dept_reassignment=emg.allow_cross_dept_resources,
                )
            if shift_req is None:
                violations.append(
                    ConstraintViolation(
                        violation_code="unknown_shift_id",
                        severity="error",
                        resource_category="staff",
                        resource_id=prop.resource_id,
                        request_id=prop.request_id,
                        message=f"Unknown shift/request '{prop.request_id}'.",
                    )
                )
                continue
            ok, reasons = check_staff_eligibility(
                emp,
                shift_req,
                policy,
                snapshot.existing_staff_commitments,
            )
            if not ok:
                violations.append(
                    ConstraintViolation(
                        violation_code=",".join(reasons),
                        severity="error",
                        resource_category="staff",
                        resource_id=prop.resource_id,
                        request_id=prop.request_id,
                        message=f"Staff '{prop.resource_id}' fails eligibility for '{prop.request_id}': {reasons}",
                    )
                )
            staff_assignments_by_emp[prop.resource_id].append(prop)
            staff_assignments_by_shift[prop.request_id].append(prop)
            if prop.request_id in emg_req_map:
                emg_props_by_req[prop.request_id].append(prop)

        elif prop.resource_category == "equipment":
            eq = equip_by_tag.get(prop.resource_id)
            if eq is None:
                violations.append(
                    ConstraintViolation(
                        violation_code="fabricated_equipment_resource",
                        severity="error",
                        resource_category="equipment",
                        resource_id=prop.resource_id,
                        request_id=prop.request_id,
                        message=f"Equipment '{prop.resource_id}' does not exist in snapshot.",
                    )
                )
                continue
            eq_req = eq_req_map.get(prop.request_id)
            if eq_req is None and prop.request_id in emg_req_map:
                emg = emg_req_map[prop.request_id]
                eq_type = prop.equipment_type or eq.equipment_type
                eq_req = EquipmentRequest(
                    request_id=emg.request_id,
                    department_code=emg.department_code,
                    equipment_type=eq_type,
                    start_time=emg.start_time,
                    end_time=emg.end_time,
                    required_quantity=emg.required_equipment_types.get(eq_type, 1),
                    allow_transfer=policy.allow_equipment_transfers,
                )
            if eq_req is None:
                violations.append(
                    ConstraintViolation(
                        violation_code="unknown_equipment_request_id",
                        severity="error",
                        resource_category="equipment",
                        resource_id=prop.resource_id,
                        request_id=prop.request_id,
                        message=f"Unknown equipment request '{prop.request_id}'.",
                    )
                )
                continue
            ok, reasons = check_equipment_eligibility(
                eq,
                eq_req,
                policy,
                snapshot.existing_equipment_commitments,
            )
            if not ok:
                violations.append(
                    ConstraintViolation(
                        violation_code=",".join(reasons),
                        severity="error",
                        resource_category="equipment",
                        resource_id=prop.resource_id,
                        request_id=prop.request_id,
                        message=f"Equipment '{prop.resource_id}' fails eligibility for '{prop.request_id}': {reasons}",
                    )
                )
            eq_assignments_by_tag[prop.resource_id].append(prop)
            eq_assignments_by_req[prop.request_id].append(prop)
            if prop.request_id in emg_req_map:
                emg_props_by_req[prop.request_id].append(prop)

    # 2. Global exclusivity & capacity invariants for beds
    for req_id, props in bed_assignments_by_req.items():
        if len(props) > 1:
            violations.append(
                ConstraintViolation(
                    violation_code="duplicate_patient_bed_assignment",
                    severity="error",
                    resource_category="bed",
                    resource_id=",".join(p.resource_id for p in props),
                    request_id=req_id,
                    message=f"Request '{req_id}' was assigned {len(props)} beds.",
                )
            )
    for bed_num, props in bed_assignments_by_bed.items():
        sorted_p = sorted(props, key=lambda x: x.start_time)
        for idx in range(len(sorted_p)):
            for jdx in range(idx + 1, len(sorted_p)):
                if intervals_overlap(
                    sorted_p[idx].start_time,
                    sorted_p[idx].end_time,
                    sorted_p[jdx].start_time,
                    sorted_p[jdx].end_time,
                ):
                    violations.append(
                        ConstraintViolation(
                            violation_code="overlapping_bed_assignment",
                            severity="error",
                            resource_category="bed",
                            resource_id=bed_num,
                            request_id=sorted_p[jdx].request_id,
                            message=f"Bed '{bed_num}' double-booked for '{sorted_p[idx].request_id}' and '{sorted_p[jdx].request_id}'.",
                        )
                    )

    for dept_code, cap in dept_cap_map.items():
        dept_beds = [b for b in snapshot.beds if b.department_code == dept_code]
        if len(dept_beds) > cap:
            violations.append(
                ConstraintViolation(
                    violation_code="bed_count_exceeds_department_capacity",
                    severity="error",
                    resource_category="bed",
                    resource_id=dept_code,
                    message=f"Department '{dept_code}' snapshot beds ({len(dept_beds)}) exceed capacity ({cap}).",
                )
            )

    # 3. Global staff invariants: no overlap, rest period honored, weekly hours respected, no over-staffing duplicates
    min_rest = float(policy.min_rest_hours_between_shifts or 0.0)
    for emp_code, props in staff_assignments_by_emp.items():
        emp = staff_by_code[emp_code]
        sorted_p = sorted(props, key=lambda x: x.start_time)
        added_hours = 0.0
        for idx in range(len(sorted_p)):
            p_a = sorted_p[idx]
            added_hours += (p_a.end_time - p_a.start_time).total_seconds() / 3600.0
            for jdx in range(idx + 1, len(sorted_p)):
                p_b = sorted_p[jdx]
                if intervals_overlap(p_a.start_time, p_a.end_time, p_b.start_time, p_b.end_time):
                    violations.append(
                        ConstraintViolation(
                            violation_code="overlapping_staff_shift",
                            severity="error",
                            resource_category="staff",
                            resource_id=emp_code,
                            request_id=p_b.request_id,
                            message=f"Staff '{emp_code}' assigned overlapping shifts '{p_a.request_id}' & '{p_b.request_id}'.",
                        )
                    )
                elif p_a.end_time <= p_b.start_time and gap_hours_between(p_a.end_time, p_b.start_time) < min_rest - 1e-6:
                    violations.append(
                        ConstraintViolation(
                            violation_code="insufficient_rest_period",
                            severity="error",
                            resource_category="staff",
                            resource_id=emp_code,
                            request_id=p_b.request_id,
                            message=f"Staff '{emp_code}' rest period between '{p_a.request_id}' and '{p_b.request_id}' violates {min_rest}h.",
                        )
                    )

        limit = resolve_effective_weekly_limit(emp, policy)
        if limit is not None:
            prior = emp.hours_worked_week_to_date + emp.committed_hours_outside_horizon
            if prior + added_hours > limit + 1e-6:
                violations.append(
                    ConstraintViolation(
                        violation_code="weekly_hours_limit_exceeded",
                        severity="error",
                        resource_category="staff",
                        resource_id=emp_code,
                        message=f"Staff '{emp_code}' projected hours ({prior + added_hours:.2f}h) exceed limit ({limit:.2f}h).",
                    )
                )

    for shift_id, props in staff_assignments_by_shift.items():
        if shift_id in shift_map:
            req_cnt = shift_map[shift_id].required_count
            if len(props) > req_cnt:
                violations.append(
                    ConstraintViolation(
                        violation_code="shift_over_assigned",
                        severity="error",
                        resource_category="staff",
                        resource_id=shift_id,
                        message=f"Shift '{shift_id}' assigned {len(props)} > required {req_cnt}.",
                    )
                )

    # 4. Global equipment invariants: no overlapping bookings, no over-allocation
    for tag, props in eq_assignments_by_tag.items():
        sorted_p = sorted(props, key=lambda x: x.start_time)
        for idx in range(len(sorted_p)):
            for jdx in range(idx + 1, len(sorted_p)):
                if intervals_overlap(
                    sorted_p[idx].start_time,
                    sorted_p[idx].end_time,
                    sorted_p[jdx].start_time,
                    sorted_p[jdx].end_time,
                ):
                    violations.append(
                        ConstraintViolation(
                            violation_code="overlapping_equipment_booking",
                            severity="error",
                            resource_category="equipment",
                            resource_id=tag,
                            request_id=sorted_p[jdx].request_id,
                            message=f"Equipment '{tag}' double-booked for '{sorted_p[idx].request_id}' and '{sorted_p[jdx].request_id}'.",
                        )
                    )

    for req_id, props in eq_assignments_by_req.items():
        if req_id in eq_req_map and len(props) > eq_req_map[req_id].required_quantity:
            violations.append(
                ConstraintViolation(
                    violation_code="equipment_over_allocated",
                    severity="error",
                    resource_category="equipment",
                    resource_id=req_id,
                    message=f"Equipment request '{req_id}' allocated {len(props)} > required {eq_req_map[req_id].required_quantity}.",
                )
            )

    # 5. Emergency bundle completeness check (when allow_partial_bundle=False)
    for req_id, props in emg_props_by_req.items():
        emg = emg_req_map[req_id]
        if emg.allow_partial_bundle:
            continue
        bed_cnt = sum(1 for p in props if p.resource_category == "bed")
        if emg.requires_bed and bed_cnt != 1:
            violations.append(
                ConstraintViolation(
                    violation_code="incomplete_emergency_bundle",
                    severity="error",
                    resource_category="emergency",
                    resource_id=req_id,
                    request_id=req_id,
                    message=f"Emergency bundle '{req_id}' lacks mandatory bed.",
                )
            )
        for role, need in emg.required_staff_roles.items():
            got = sum(1 for p in props if p.resource_category == "staff" and p.role == role)
            if got != need:
                violations.append(
                    ConstraintViolation(
                        violation_code="incomplete_emergency_bundle",
                        severity="error",
                        resource_category="emergency",
                        resource_id=req_id,
                        request_id=req_id,
                        message=f"Emergency bundle '{req_id}' has {got}/{need} '{role}' staff.",
                    )
                )
        for eq_type, need in emg.required_equipment_types.items():
            got = sum(1 for p in props if p.resource_category == "equipment" and p.equipment_type == eq_type)
            if got != need:
                violations.append(
                    ConstraintViolation(
                        violation_code="incomplete_emergency_bundle",
                        severity="error",
                        resource_category="emergency",
                        resource_id=req_id,
                        request_id=req_id,
                        message=f"Emergency bundle '{req_id}' has {got}/{need} '{eq_type}'.",
                    )
                )

    return violations
