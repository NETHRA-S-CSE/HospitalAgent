"""Unified computational resource dispatcher and fair rule-based baseline."""

from __future__ import annotations

from datetime import datetime
import time
from typing import Any, Literal

from intelligence.optimization.bed_optimizer import optimize_bed_allocation
from intelligence.optimization.constraints import (
    check_bed_eligibility,
    check_equipment_eligibility,
    check_staff_eligibility,
    detect_existing_staff_violations,
    gap_hours_between,
    validate_snapshot_freshness,
)
from intelligence.optimization.emergency_optimizer import optimize_emergency_resources
from intelligence.optimization.equipment_optimizer import optimize_equipment_allocation
from intelligence.optimization.schemas import (
    AllocationProposal,
    EmergencyResourceRequest,
    EquipmentRequest,
    ForecastPlanningContext,
    FulfillmentStatus,
    InvalidOptimizationInputError,
    MissingOptimizationPolicyError,
    OperationalResourceSnapshot,
    OptimizationDomain,
    OptimizationPolicyConfig,
    OptimizationResult,
    PatientAllocationRequest,
    StaffShiftRequirement,
    TimeInterval,
    UnallocatedRequest,
)
from intelligence.optimization.solver_utils import SolverConfig
from intelligence.optimization.staff_optimizer import optimize_staff_allocation
from intelligence.optimization.validation import validate_optimization_result


_BASE_PRIORITY_RANK: dict[str, int] = {
    "critical": 4,
    "urgent": 3,
    "standard": 2,
    "scheduled": 1,
}


def _reserve_proposed_commitments_inplace(
    working_snap: OperationalResourceSnapshot,
    proposals: list[AllocationProposal],
    staff_map: dict[str, Any] | None = None,
) -> None:
    """Mutate an already-copied working snapshot in place to lock newly proposed commitments."""
    if staff_map is None:
        staff_map = {s.employee_code: s for s in working_snap.staff}

    for prop in proposals:
        iv = TimeInterval(start_time=prop.start_time, end_time=prop.end_time, reason=f"proposed:{prop.request_id}")
        if prop.resource_category == "bed":
            working_snap.existing_bed_commitments.setdefault(prop.resource_id, []).append(iv)
        elif prop.resource_category == "staff":
            working_snap.existing_staff_commitments.setdefault(prop.resource_id, []).append(iv)
            if prop.resource_id in staff_map:
                dur_h = (prop.end_time - prop.start_time).total_seconds() / 3600.0
                staff_map[prop.resource_id].committed_hours_outside_horizon += dur_h
        elif prop.resource_category == "equipment":
            working_snap.existing_equipment_commitments.setdefault(prop.resource_id, []).append(iv)


def _reserve_proposed_commitments(
    snapshot: OperationalResourceSnapshot,
    proposals: list[AllocationProposal],
) -> OperationalResourceSnapshot:
    """Return a working snapshot copy adding newly proposed assignments as locked commitments."""
    updated = snapshot.model_copy(deep=True)
    _reserve_proposed_commitments_inplace(updated, proposals)
    return updated


def optimize_hospital_resources(
    operation_type: OptimizationDomain,
    snapshot: OperationalResourceSnapshot,
    *,
    policy: OptimizationPolicyConfig,
    bed_requests: list[PatientAllocationRequest] | None = None,
    staff_shifts: list[StaffShiftRequirement] | None = None,
    equipment_requests: list[EquipmentRequest] | None = None,
    emergency_requests: list[EmergencyResourceRequest] | None = None,
    forecast_context: ForecastPlanningContext | None = None,
    reference_time: datetime | None = None,
    solver_config: SolverConfig | None = None,
) -> OptimizationResult:
    """Unified computational dispatcher coordinating hospital resource optimizers.

    This dispatcher does not contain LLM orchestration, database writes, or approval
    workflows. When running ``multi_resource``, proposed commitments from higher-priority
    stages (emergency -> bed -> staff -> equipment) are reserved onto a working snapshot
    before subsequent stages run, and the final merged plan is independently validated
    against the original snapshot.
    """
    if operation_type == "bed":
        return optimize_bed_allocation(
            snapshot,
            bed_requests or [],
            policy,
            forecast_context=forecast_context,
            reference_time=reference_time,
            solver_config=solver_config,
        )
    if operation_type == "staff":
        return optimize_staff_allocation(
            snapshot,
            staff_shifts or [],
            policy,
            forecast_context=forecast_context,
            reference_time=reference_time,
            solver_config=solver_config,
        )
    if operation_type == "equipment":
        return optimize_equipment_allocation(
            snapshot,
            equipment_requests or [],
            policy,
            forecast_context=forecast_context,
            reference_time=reference_time,
            solver_config=solver_config,
        )
    if operation_type == "emergency":
        return optimize_emergency_resources(
            snapshot,
            emergency_requests or [],
            policy,
            forecast_context=forecast_context,
            reference_time=reference_time,
            solver_config=solver_config,
        )
    if operation_type != "multi_resource":
        raise InvalidOptimizationInputError(f"Unsupported operation_type '{operation_type}'.")

    validate_snapshot_freshness(snapshot, reference_time=reference_time)
    t_entry_ns = time.perf_counter_ns()
    working_snap = snapshot.model_copy(deep=True)
    staff_map_multi = {s.employee_code: s for s in working_snap.staff}
    stage_results: list[OptimizationResult] = []
    all_proposals: list[AllocationProposal] = []
    all_unallocated: list[UnallocatedRequest] = []
    all_diagnostics: list[str] = []
    solver_only_total_ms = 0.0
    model_build_total_ms = 0.0

    stages: list[tuple[str, Any]] = []
    if emergency_requests:
        stages.append(("emergency", lambda snap: optimize_emergency_resources(
            snap, emergency_requests, policy, forecast_context=forecast_context, reference_time=reference_time, solver_config=solver_config
        )))
    if bed_requests:
        stages.append(("bed", lambda snap: optimize_bed_allocation(
            snap, bed_requests, policy, forecast_context=forecast_context, reference_time=reference_time, solver_config=solver_config
        )))
    if staff_shifts:
        stages.append(("staff", lambda snap: optimize_staff_allocation(
            snap, staff_shifts, policy, forecast_context=forecast_context, reference_time=reference_time, solver_config=solver_config
        )))
    if equipment_requests:
        stages.append(("equipment", lambda snap: optimize_equipment_allocation(
            snap, equipment_requests, policy, forecast_context=forecast_context, reference_time=reference_time, solver_config=solver_config
        )))

    for stage_name, fn in stages:
        res = fn(working_snap)
        stage_results.append(res)
        lb = res.domain_details.get("latency_breakdown_ms", {})
        solver_only_total_ms += float(lb.get("solver_only_ms", res.execution_time_ms))
        model_build_total_ms += float(lb.get("model_build_ms", 0.0))
        all_proposals.extend(res.proposed_assignments)
        all_unallocated.extend(res.unallocated_requests)
        all_diagnostics.append(
            f"[{stage_name}] solver={res.solver_status}, fulfillment={res.fulfillment_status}, proposals={len(res.proposed_assignments)}"
        )
        _reserve_proposed_commitments_inplace(working_snap, res.proposed_assignments, staff_map_multi)

    existing_hist = detect_existing_staff_violations(snapshot.staff, policy) if (staff_shifts or emergency_requests) else []

    if any(r.solver_status == "MODEL_INVALID" for r in stage_results):
        combined_solver = "MODEL_INVALID"
        combined_fulfillment: FulfillmentStatus = "MODEL_INVALID"
    elif any(r.solver_status == "INFEASIBLE" for r in stage_results):
        combined_solver = "INFEASIBLE"
        combined_fulfillment = "INFEASIBLE"
    elif any(r.solver_status == "UNKNOWN" for r in stage_results):
        combined_solver = "UNKNOWN"
        combined_fulfillment = "SOLVER_TIMEOUT" if not all_proposals else "PARTIAL"
    elif all(r.solver_status == "OPTIMAL" for r in stage_results):
        combined_solver = "OPTIMAL"
        combined_fulfillment = "COMPLETE" if not all_unallocated else ("PARTIAL" if all_proposals else "NONE")
    else:
        combined_solver = "FEASIBLE"
        combined_fulfillment = "COMPLETE" if not all_unallocated else ("PARTIAL" if all_proposals else "NONE")

    combined = OptimizationResult(
        optimization_type="multi_resource",
        solver_status=combined_solver,  # type: ignore[arg-type]
        fulfillment_status=combined_fulfillment,
        snapshot_id=snapshot.snapshot_id,
        snapshot_timestamp=snapshot.snapshot_timestamp,
        snapshot_version=snapshot.snapshot_version,
        proposed_assignments=all_proposals,
        unallocated_requests=all_unallocated,
        existing_historical_violations=existing_hist,
        resource_utilization={
            "stages_executed": [r.optimization_type for r in stage_results],
            "total_proposals": len(all_proposals),
            "total_unallocated": len(all_unallocated),
            "transfers_count": sum(1 for p in all_proposals if p.is_transfer),
        },
        diagnostics=all_diagnostics,
        execution_time_ms=0.0,
        validation_passed=False,
        policy_version=policy.policy_version,
        policy_source=policy.policy_source,
        domain_details={"stage_summaries": {r.optimization_type: r.fulfillment_status for r in stage_results}},
    )

    if combined_solver in ("OPTIMAL", "FEASIBLE"):
        t_val0 = time.perf_counter_ns()
        violations = validate_optimization_result(
            combined,
            snapshot,
            policy=policy,
            bed_requests=bed_requests,
            staff_shifts=staff_shifts,
            equipment_requests=equipment_requests,
            emergency_requests=emergency_requests,
            reference_time=reference_time,
        )
        val_ms = round((time.perf_counter_ns() - t_val0) / 1_000_000.0, 3)
        combined.constraint_violations = violations
        combined.validation_passed = len(violations) == 0
    else:
        val_ms = 0.0
        combined.validation_passed = combined_solver == "INFEASIBLE"

    end_to_end_ms = round((time.perf_counter_ns() - t_entry_ns) / 1_000_000.0, 3)
    combined.execution_time_ms = end_to_end_ms
    combined.domain_details["latency_breakdown_ms"] = {
        "model_build_ms": round(model_build_total_ms, 3),
        "solver_only_ms": round(solver_only_total_ms, 3),
        "validation_ms": val_ms,
        "end_to_end_decision_ms": end_to_end_ms,
    }
    return combined


def _staff_satisfies_commitments_and_rest(
    member_code: str,
    start_time: datetime,
    end_time: datetime,
    commitments: dict[str, list[TimeInterval]],
    min_rest: float,
) -> bool:
    for iv in commitments.get(member_code, []):
        if intervals_overlap(start_time, end_time, iv.start_time, iv.end_time):
            return False
        if iv.end_time <= start_time and gap_hours_between(iv.end_time, start_time) < min_rest - 1e-6:
            return False
        if end_time <= iv.start_time and gap_hours_between(end_time, iv.start_time) < min_rest - 1e-6:
            return False
    return True


def run_rule_based_baseline(
    operation_type: OptimizationDomain,
    snapshot: OperationalResourceSnapshot,
    *,
    policy: OptimizationPolicyConfig,
    bed_requests: list[PatientAllocationRequest] | None = None,
    staff_shifts: list[StaffShiftRequirement] | None = None,
    equipment_requests: list[EquipmentRequest] | None = None,
    emergency_requests: list[EmergencyResourceRequest] | None = None,
    reference_time: datetime | None = None,
) -> OptimizationResult:
    """Reproducible first-available-compatible greedy baseline respecting all hard constraints.

    Supports single-domain runs (``bed``, ``staff``, ``equipment``, ``emergency``) and
    coordinated ``multi_resource`` runs executing in the identical priority order as
    ``optimize_hospital_resources`` (``emergency -> bed -> staff -> equipment``).
    """
    if operation_type not in ("bed", "staff", "equipment", "emergency", "multi_resource"):
        raise InvalidOptimizationInputError(f"Unsupported operation_type '{operation_type}'.")

    validate_snapshot_freshness(snapshot, reference_time=reference_time)
    t_entry_ns = time.perf_counter_ns()
    working_snap = snapshot.model_copy(deep=True)
    staff_map = {s.employee_code: s for s in working_snap.staff}
    t_greedy0_ns = time.perf_counter_ns()
    proposals: list[AllocationProposal] = []
    unallocated: list[UnallocatedRequest] = []
    check_hist = (
        operation_type in ("staff", "emergency")
        or (operation_type == "multi_resource" and (staff_shifts or emergency_requests))
    )
    existing_violations = detect_existing_staff_violations(snapshot.staff, policy) if check_hist else []

    def _order_key(req: Any) -> tuple[int, float, str]:
        if policy.baseline_ordering_policy == "fifo_arrival_order":
            return (0, 0.0, getattr(req, "request_id", getattr(req, "shift_id", "")))
        prio = getattr(req, "external_priority_weight", None)
        if prio is None:
            prio_lvl = getattr(req, "priority_level", "standard")
            prio = _BASE_PRIORITY_RANK.get(prio_lvl, 1) if policy.policy_source == "synthetic_test_policy" else 1
        wait = float(getattr(req, "waiting_time_mins", 0.0))
        rid = getattr(req, "request_id", getattr(req, "shift_id", ""))
        return (-int(prio), -wait, str(rid))

    def _run_bed_greedy() -> None:
        if policy.bed_compatibility_rules is None or not policy.critical_bed_policy_configured:
            raise MissingOptimizationPolicyError("Missing bed compatibility policy.")
        for req in sorted(bed_requests or [], key=_order_key):
            candidates = sorted(
                working_snap.beds,
                key=lambda b: (0 if b.department_code == req.department_code else 1, b.bed_number),
            )
            chosen = None
            reasons_seen: set[str] = set()
            for bed in candidates:
                ok, reasons = check_bed_eligibility(bed, req, policy, working_snap.existing_bed_commitments)
                if ok:
                    chosen = bed
                    break
                reasons_seen.update(reasons)
            if chosen is not None:
                prop = AllocationProposal(
                    resource_category="bed",
                    request_id=req.request_id,
                    resource_id=chosen.bed_number,
                    target_department_code=req.department_code,
                    source_department_code=chosen.department_code,
                    is_transfer=(chosen.department_code != req.department_code),
                    start_time=req.start_time,
                    end_time=req.end_time,
                    patient_id=req.patient_id,
                )
                proposals.append(prop)
                _reserve_proposed_commitments_inplace(working_snap, [prop], staff_map)
            else:
                unallocated.append(
                    UnallocatedRequest(
                        request_id=req.request_id,
                        resource_category="bed",
                        requested_quantity=1,
                        allocated_quantity=0,
                        missing_resource_categories=["bed"],
                        diagnostic_codes=sorted(reasons_seen) or ["insufficient_resources"],
                        explanation=f"Baseline found no eligible bed for '{req.request_id}'.",
                    )
                )

    def _run_staff_greedy() -> None:
        if not policy.staffing_requirements_configured or policy.max_weekly_hours is None or policy.min_rest_hours_between_shifts is None:
            raise MissingOptimizationPolicyError("Missing staffing policy.")
        min_rest = float(policy.min_rest_hours_between_shifts)
        for shift in sorted(staff_shifts or [], key=_order_key):
            assigned_here = 0
            reasons_seen: set[str] = set()
            candidates = sorted(
                working_snap.staff,
                key=lambda m: (
                    0 if m.department_code == shift.department_code else 1,
                    0 if m.home_shift == shift.shift_category else 1,
                    m.hours_worked_week_to_date + m.committed_hours_outside_horizon,
                    m.employee_code,
                ),
            )
            for member in candidates:
                if assigned_here >= shift.required_count:
                    break
                ok, reasons = check_staff_eligibility(member, shift, policy, working_snap.existing_staff_commitments)
                if ok and not _staff_satisfies_commitments_and_rest(
                    member.employee_code, shift.start_time, shift.end_time, working_snap.existing_staff_commitments, min_rest
                ):
                    ok = False
                    reasons = [*reasons, "insufficient_rest_period"]
                if ok:
                    prop = AllocationProposal(
                        resource_category="staff",
                        request_id=shift.shift_id,
                        resource_id=member.employee_code,
                        target_department_code=shift.department_code,
                        source_department_code=member.department_code,
                        is_transfer=(member.department_code != shift.department_code),
                        start_time=shift.start_time,
                        end_time=shift.end_time,
                        role=member.role,
                    )
                    proposals.append(prop)
                    _reserve_proposed_commitments_inplace(working_snap, [prop], staff_map)
                    assigned_here += 1
                else:
                    reasons_seen.update(reasons)
            if assigned_here < shift.required_count:
                unallocated.append(
                    UnallocatedRequest(
                        request_id=shift.shift_id,
                        resource_category="staff",
                        requested_quantity=shift.required_count,
                        allocated_quantity=assigned_here,
                        missing_resource_categories=[f"staff:{shift.role}"],
                        diagnostic_codes=sorted(reasons_seen) or ["insufficient_resources"],
                        explanation=f"Baseline uncovered {shift.required_count - assigned_here} slots for '{shift.shift_id}'.",
                    )
                )

    def _run_equipment_greedy() -> None:
        if not policy.equipment_policy_configured:
            raise MissingOptimizationPolicyError("Missing equipment policy.")
        for req in sorted(equipment_requests or [], key=_order_key):
            assigned_here = 0
            reasons_seen: set[str] = set()
            candidates = sorted(
                working_snap.equipment,
                key=lambda e: (0 if e.department_code == req.department_code else 1, e.transfer_setup_mins, e.asset_tag),
            )
            for eq in candidates:
                if assigned_here >= req.required_quantity:
                    break
                ok, reasons = check_equipment_eligibility(eq, req, policy, working_snap.existing_equipment_commitments)
                if ok:
                    prop = AllocationProposal(
                        resource_category="equipment",
                        request_id=req.request_id,
                        resource_id=eq.asset_tag,
                        target_department_code=req.department_code,
                        source_department_code=eq.department_code,
                        is_transfer=(eq.department_code != req.department_code),
                        start_time=req.start_time,
                        end_time=req.end_time,
                        equipment_type=eq.equipment_type,
                    )
                    proposals.append(prop)
                    _reserve_proposed_commitments_inplace(working_snap, [prop], staff_map)
                    assigned_here += 1
                else:
                    reasons_seen.update(reasons)
            if assigned_here < req.required_quantity:
                unallocated.append(
                    UnallocatedRequest(
                        request_id=req.request_id,
                        resource_category="equipment",
                        requested_quantity=req.required_quantity,
                        allocated_quantity=assigned_here,
                        missing_resource_categories=[f"equipment:{req.equipment_type}"],
                        diagnostic_codes=sorted(reasons_seen) or ["insufficient_resources"],
                        explanation=f"Baseline uncovered {req.required_quantity - assigned_here} units for '{req.request_id}'.",
                    )
                )

    def _run_emergency_greedy() -> None:
        if not policy.emergency_policy_configured:
            raise MissingOptimizationPolicyError("Missing emergency policy.")
        all_depts = sorted({d.code for d in working_snap.departments} | {b.department_code for b in working_snap.beds})
        min_rest = float(policy.min_rest_hours_between_shifts or 0.0)
        for req in sorted(emergency_requests or [], key=_order_key):
            bundle_props: list[AllocationProposal] = []
            missing_cats: list[str] = []

            if req.requires_bed:
                bed_req = PatientAllocationRequest(
                    request_id=req.request_id,
                    patient_id=req.patient_id,
                    department_code=req.department_code,
                    required_ward_types=req.required_ward_types,
                    requires_critical=req.requires_critical_bed,
                    priority_level=req.priority_level,
                    start_time=req.start_time,
                    end_time=req.end_time,
                    allowed_transfer_departments=all_depts if req.allow_cross_dept_resources else [],
                )
                candidates = sorted(
                    working_snap.beds,
                    key=lambda b: (0 if b.department_code == req.department_code else 1, b.bed_number),
                )
                chosen_bed = next(
                    (b for b in candidates if check_bed_eligibility(b, bed_req, policy, working_snap.existing_bed_commitments)[0]),
                    None,
                )
                if chosen_bed is not None:
                    bundle_props.append(
                        AllocationProposal(
                            resource_category="bed",
                            request_id=req.request_id,
                            resource_id=chosen_bed.bed_number,
                            target_department_code=req.department_code,
                            source_department_code=chosen_bed.department_code,
                            is_transfer=(chosen_bed.department_code != req.department_code),
                            start_time=req.start_time,
                            end_time=req.end_time,
                            patient_id=req.patient_id,
                        )
                    )
                else:
                    missing_cats.append("bed")

            used_emp_here: set[str] = set()
            for role, need_cnt in req.required_staff_roles.items():
                shift_req = StaffShiftRequirement(
                    shift_id=req.request_id,
                    department_code=req.department_code,
                    role=role,
                    shift_category="day",
                    start_time=req.start_time,
                    end_time=req.end_time,
                    required_count=need_cnt,
                    required_qualifications=req.required_qualifications,
                    allow_cross_dept_reassignment=req.allow_cross_dept_resources,
                )
                candidates = sorted(
                    working_snap.staff,
                    key=lambda m: (0 if m.department_code == req.department_code else 1, m.hours_worked_week_to_date + m.committed_hours_outside_horizon, m.employee_code),
                )
                got = 0
                for member in candidates:
                    if got >= need_cnt or member.employee_code in used_emp_here:
                        continue
                    ok, _ = check_staff_eligibility(member, shift_req, policy, working_snap.existing_staff_commitments)
                    if ok and _staff_satisfies_commitments_and_rest(
                        member.employee_code, req.start_time, req.end_time, working_snap.existing_staff_commitments, min_rest
                    ):
                        used_emp_here.add(member.employee_code)
                        bundle_props.append(
                            AllocationProposal(
                                resource_category="staff",
                                request_id=req.request_id,
                                resource_id=member.employee_code,
                                target_department_code=req.department_code,
                                source_department_code=member.department_code,
                                is_transfer=(member.department_code != req.department_code),
                                start_time=req.start_time,
                                end_time=req.end_time,
                                role=role,
                                patient_id=req.patient_id,
                            )
                        )
                        got += 1
                if got < need_cnt:
                    missing_cats.append(f"staff:{role}")

            for eq_type, need_qty in req.required_equipment_types.items():
                eq_req = EquipmentRequest(
                    request_id=req.request_id,
                    department_code=req.department_code,
                    equipment_type=eq_type,
                    start_time=req.start_time,
                    end_time=req.end_time,
                    required_quantity=need_qty,
                    allow_transfer=policy.allow_equipment_transfers or req.allow_cross_dept_resources,
                )
                candidates = sorted(
                    working_snap.equipment,
                    key=lambda e: (0 if e.department_code == req.department_code else 1, e.asset_tag),
                )
                got = 0
                for eq in candidates:
                    if got >= need_qty:
                        break
                    ok, _ = check_equipment_eligibility(eq, eq_req, policy, working_snap.existing_equipment_commitments)
                    if ok:
                        bundle_props.append(
                            AllocationProposal(
                                resource_category="equipment",
                                request_id=req.request_id,
                                resource_id=eq.asset_tag,
                                target_department_code=req.department_code,
                                source_department_code=eq.department_code,
                                is_transfer=(eq.department_code != req.department_code),
                                start_time=req.start_time,
                                end_time=req.end_time,
                                equipment_type=eq_type,
                                patient_id=req.patient_id,
                            )
                        )
                        got += 1
                if got < need_qty:
                    missing_cats.append(f"equipment:{eq_type}")

            if not missing_cats or (policy.fulfillment_mode == "partial" and req.allow_partial_bundle):
                if bundle_props:
                    proposals.extend(bundle_props)
                    _reserve_proposed_commitments_inplace(working_snap, bundle_props, staff_map)
            if missing_cats:
                allocated_flag = 1 if (bundle_props and policy.fulfillment_mode == "partial" and req.allow_partial_bundle) else 0
                unallocated.append(
                    UnallocatedRequest(
                        request_id=req.request_id,
                        resource_category="emergency",
                        requested_quantity=1,
                        allocated_quantity=allocated_flag,
                        missing_resource_categories=missing_cats,
                        diagnostic_codes=["baseline_insufficient_resources"] + [f"missing_{c.replace(':', '_')}" for c in missing_cats],
                        explanation=f"Baseline could not complete emergency bundle '{req.request_id}'.",
                    )
                )

    stages_executed: list[str] = []
    if operation_type == "bed":
        stages_executed.append("bed")
        _run_bed_greedy()
    elif operation_type == "staff":
        stages_executed.append("staff")
        _run_staff_greedy()
    elif operation_type == "equipment":
        stages_executed.append("equipment")
        _run_equipment_greedy()
    elif operation_type == "emergency":
        stages_executed.append("emergency")
        _run_emergency_greedy()
    elif operation_type == "multi_resource":
        if emergency_requests:
            stages_executed.append("emergency")
            _run_emergency_greedy()
        if bed_requests:
            stages_executed.append("bed")
            _run_bed_greedy()
        if staff_shifts:
            stages_executed.append("staff")
            _run_staff_greedy()
        if equipment_requests:
            stages_executed.append("equipment")
            _run_equipment_greedy()

    total_requests_evaluated = (
        len(bed_requests or [])
        + len(staff_shifts or [])
        + len(equipment_requests or [])
        + len(emergency_requests or [])
    )
    greedy_only_ms = round((time.perf_counter_ns() - t_greedy0_ns) / 1_000_000.0, 3)

    if not unallocated:
        fulfillment_status: FulfillmentStatus = "COMPLETE"
    elif policy.fulfillment_mode == "strict":
        fulfillment_status = "INFEASIBLE"
        proposals = []  # strict mode rejects incomplete plan
    elif proposals:
        fulfillment_status = "PARTIAL"
    else:
        fulfillment_status = "NONE"

    solver_status = "INFEASIBLE" if fulfillment_status == "INFEASIBLE" else "FEASIBLE"
    result = OptimizationResult(
        optimization_type=operation_type,
        solver_engine="rule_based_greedy_baseline",
        solver_status=solver_status,  # type: ignore[arg-type]
        fulfillment_status=fulfillment_status,
        snapshot_id=snapshot.snapshot_id,
        snapshot_timestamp=snapshot.snapshot_timestamp,
        snapshot_version=snapshot.snapshot_version,
        proposed_assignments=proposals,
        unallocated_requests=unallocated,
        existing_historical_violations=existing_violations,
        resource_utilization={
            "stages_executed": stages_executed,
            "total_requests_evaluated": total_requests_evaluated,
            "empty_request_batch": total_requests_evaluated == 0,
            "proposals_count": len(proposals),
            "unallocated_count": len(unallocated),
            "transfers_count": sum(1 for p in proposals if p.is_transfer),
        },
        diagnostics=(
            ["No optimization requests supplied (empty request batch)."]
            if total_requests_evaluated == 0
            else [f"Executed greedy baseline across stages: {', '.join(stages_executed)}."]
        ),
        execution_time_ms=greedy_only_ms,
        validation_passed=False,
        policy_version=policy.policy_version,
        policy_source=policy.policy_source,
        domain_details={
            "stages_executed": stages_executed,
            "empty_request_batch": total_requests_evaluated == 0,
            "total_requests_evaluated": total_requests_evaluated,
        },
    )

    if proposals:
        t_val0 = time.perf_counter_ns()
        violations = validate_optimization_result(
            result,
            snapshot,
            policy=policy,
            bed_requests=bed_requests,
            staff_shifts=staff_shifts,
            equipment_requests=equipment_requests,
            emergency_requests=emergency_requests,
            reference_time=reference_time,
        )
        val_ms = round((time.perf_counter_ns() - t_val0) / 1_000_000.0, 3)
        result.constraint_violations = violations
        result.validation_passed = len(violations) == 0
    else:
        val_ms = 0.0
        result.validation_passed = True

    end_to_end_ms = round((time.perf_counter_ns() - t_entry_ns) / 1_000_000.0, 3)
    result.execution_time_ms = end_to_end_ms
    result.domain_details["latency_breakdown_ms"] = {
        "snapshot_prep_ms": round((t_greedy0_ns - t_entry_ns) / 1_000_000.0, 3),
        "greedy_only_ms": greedy_only_ms,
        "solver_only_ms": greedy_only_ms,
        "validation_ms": val_ms,
        "end_to_end_decision_ms": end_to_end_ms,
    }

    return result
