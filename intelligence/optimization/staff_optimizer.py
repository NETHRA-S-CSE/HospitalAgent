"""Staff Scheduling Optimizer using Google OR-Tools CP-SAT."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import time
from typing import Any

from intelligence.optimization.constraints import (
    check_staff_eligibility,
    detect_existing_staff_violations,
    resolve_effective_weekly_limit,
    shifts_conflict_for_same_staff,
    validate_snapshot_freshness,
)
from intelligence.optimization.schemas import (
    AllocationProposal,
    ForecastPlanningContext,
    FulfillmentStatus,
    InvalidOptimizationInputError,
    MissingOptimizationPolicyError,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    OptimizationResult,
    StaffShiftRequirement,
    UnallocatedRequest,
)
from intelligence.optimization.solver_utils import (
    SolverConfig,
    add_interval_exclusivity_cliques,
    create_cp_model,
    scale_hours_to_minutes,
    solve_two_stage_lexicographic,
)
from intelligence.optimization.validation import validate_optimization_result


def optimize_staff_allocation(
    snapshot: OperationalResourceSnapshot,
    shift_requirements: list[StaffShiftRequirement],
    policy: OptimizationPolicyConfig,
    *,
    forecast_context: ForecastPlanningContext | None = None,
    reference_time: datetime | None = None,
    solver_config: SolverConfig | None = None,
) -> OptimizationResult:
    """Optimize staff-to-shift assignments honoring confirmed availability, rest, and hour limits.

    Explicitly separates pre-existing historical violations (such as synthetic 56-hour
    historical schedules vs provisional 48-hour weekly limit) from proposed schedules:
    staff members already exceeding their weekly limit are never assigned additional shifts.
    """
    validate_snapshot_freshness(snapshot, reference_time=reference_time)
    t_entry_ns = time.perf_counter_ns()

    if (
        not policy.staffing_requirements_configured
        or policy.max_weekly_hours is None
        or policy.min_rest_hours_between_shifts is None
    ):
        raise MissingOptimizationPolicyError(
            "Staff scheduling requires explicit 'staffing_requirements_configured=True', "
            "'max_weekly_hours', and 'min_rest_hours_between_shifts' in policy."
        )

    seen_shifts: set[str] = set()
    for s_req in shift_requirements:
        if s_req.shift_id in seen_shifts:
            raise InvalidOptimizationInputError(f"Duplicate shift_id '{s_req.shift_id}'.")
        seen_shifts.add(s_req.shift_id)

    seen_emp: set[str] = set()
    for emp in snapshot.staff:
        if emp.employee_code in seen_emp:
            raise InvalidOptimizationInputError(f"Duplicate employee_code '{emp.employee_code}' in snapshot.")
        seen_emp.add(emp.employee_code)

    existing_violations = detect_existing_staff_violations(snapshot.staff, policy)

    if not shift_requirements:
        return OptimizationResult(
            optimization_type="staff",
            solver_status="OPTIMAL",
            fulfillment_status="COMPLETE",
            snapshot_id=snapshot.snapshot_id,
            snapshot_timestamp=snapshot.snapshot_timestamp,
            snapshot_version=snapshot.snapshot_version,
            existing_historical_violations=existing_violations,
            resource_utilization={"total_required_slots": 0, "covered_slots": 0, "coverage_rate": 1.0},
            diagnostics=["No required staffing shifts supplied."],
            objective_value=0.0,
            best_objective_bound=0.0,
            optimality_gap=0.0,
            execution_time_ms=0.0,
            validation_passed=True,
            policy_version=policy.policy_version,
            policy_source=policy.policy_source,
            domain_details={"uncovered_shifts": [], "scheduled_hours_per_staff": {}},
        )

    model = create_cp_model()
    y_vars: dict[tuple[int, int], Any] = {}
    ineligible_reasons_by_shift: dict[int, set[str]] = defaultdict(set)
    eligible_staff_for_shift: dict[int, list[int]] = defaultdict(list)

    for j_idx, shift in enumerate(shift_requirements):
        for s_idx, member in enumerate(snapshot.staff):
            ok, reasons = check_staff_eligibility(
                member,
                shift,
                policy,
                snapshot.existing_staff_commitments,
            )
            if ok:
                var = model.NewBoolVar(f"y_s{s_idx}_j{j_idx}")
                y_vars[(s_idx, j_idx)] = var
                eligible_staff_for_shift[j_idx].append(s_idx)
            else:
                ineligible_reasons_by_shift[j_idx].update(reasons)

    # 1. Required shift coverage & locked employee enforcement
    for j_idx, shift in enumerate(shift_requirements):
        vars_j = [y_vars[(s_idx, j_idx)] for s_idx in eligible_staff_for_shift[j_idx]]
        if policy.fulfillment_mode == "strict":
            model.Add(sum(vars_j) == shift.required_count)
        else:
            model.Add(sum(vars_j) <= shift.required_count)

        for locked_code in shift.locked_employee_codes:
            matched = [
                s_idx for s_idx in eligible_staff_for_shift[j_idx]
                if snapshot.staff[s_idx].employee_code == locked_code
            ]
            if not matched:
                if policy.fulfillment_mode == "strict":
                    model.Add(0 == 1)
            else:
                model.Add(y_vars[(matched[0], j_idx)] == 1)

    # 2. Prevent shift overlap + insufficient rest period + enforce max_weekly_hours (scaled to integer minutes)
    min_rest = float(policy.min_rest_hours_between_shifts)
    max_total_mins_var = model.NewIntVar(0, 100_000, "max_staff_weekly_minutes")
    staff_total_mins_expr: dict[int, Any] = {}

    for s_idx, member in enumerate(snapshot.staff):
        active_shifts = [j_idx for j_idx in range(len(shift_requirements)) if (s_idx, j_idx) in y_vars]
        if len(active_shifts) > 1:
            add_interval_exclusivity_cliques(
                model,
                [
                    (y_vars[(s_idx, j_idx)], shift_requirements[j_idx].start_time, shift_requirements[j_idx].end_time)
                    for j_idx in active_shifts
                ],
                extra_rest_hours=min_rest,
            )

        prior_mins = scale_hours_to_minutes(
            member.hours_worked_week_to_date + member.committed_hours_outside_horizon
        )
        added_mins = sum(
            scale_hours_to_minutes(shift_requirements[j_idx].duration_hours) * y_vars[(s_idx, j_idx)]
            for j_idx in active_shifts
        )
        limit_hours = resolve_effective_weekly_limit(member, policy)
        if limit_hours is not None:
            limit_mins = scale_hours_to_minutes(limit_hours)
            if prior_mins > limit_mins:
                # Defensive explicit guard even though eligibility excludes already-violating staff
                for j_idx in active_shifts:
                    model.Add(y_vars[(s_idx, j_idx)] == 0)
            else:
                model.Add(prior_mins + added_mins <= limit_mins)

        if active_shifts:
            model.Add(max_total_mins_var >= prior_mins + added_mins)
        staff_total_mins_expr[s_idx] = (prior_mins, active_shifts)

    # 3. Staged Lexicographic Objectives (Stage 1: strict coverage; Stage 2: transfers, overtime, balance)
    w = policy.objective_weights
    primary_terms: list[Any] = []
    secondary_terms: list[Any] = []
    regular_week_mins = scale_hours_to_minutes(min(40.0, float(policy.max_weekly_hours)))

    for (s_idx, j_idx), var in y_vars.items():
        member = snapshot.staff[s_idx]
        shift = shift_requirements[j_idx]
        prio = int(shift.external_priority_weight or 1)
        primary_terms.append(prio * var)

        sec_coeff = 0
        if member.department_code != shift.department_code:
            sec_coeff -= w.transfer_penalty
        if member.home_shift != shift.shift_category:
            sec_coeff -= 25
        if member.employee_code in shift.locked_employee_codes:
            sec_coeff += w.preserve_locked_bonus
        if sec_coeff != 0:
            secondary_terms.append(sec_coeff * var)

    # Permitted overtime penalty above 40h regular threshold (still bounded <= max_weekly_hours)
    if w.overtime_penalty_per_hour > 0:
        for s_idx, (prior_mins, active_shifts) in staff_total_mins_expr.items():
            if not active_shifts:
                continue
            added_mins = sum(
                scale_hours_to_minutes(shift_requirements[j_idx].duration_hours) * y_vars[(s_idx, j_idx)]
                for j_idx in active_shifts
            )
            overtime_mins = model.NewIntVar(0, 100_000, f"ot_mins_s{s_idx}")
            model.Add(overtime_mins >= prior_mins + added_mins - regular_week_mins)
            secondary_terms.append(-max(1, w.overtime_penalty_per_hour // 60) * overtime_mins)

    if w.workload_imbalance_penalty > 0:
        secondary_terms.append(-max(1, w.workload_imbalance_penalty // 15) * max_total_mins_var)

    primary_expr = sum(primary_terms) if primary_terms else 0
    secondary_expr = sum(secondary_terms) if secondary_terms else 0
    t_model_built_ns = time.perf_counter_ns()

    cfg = solver_config or SolverConfig(
        time_limit_seconds=policy.solver_time_limit_seconds,
        num_search_workers=policy.solver_num_workers,
        random_seed=policy.random_seed,
    )
    outcome, var_vals, stage_info = solve_two_stage_lexicographic(
        model,
        primary_expr,
        secondary_expr,
        cfg,
        decision_vars=list(y_vars.values()),
    )

    proposals: list[AllocationProposal] = []
    covered_by_shift: dict[int, int] = defaultdict(int)
    assigned_hours_by_emp: dict[str, float] = {m.employee_code: 0.0 for m in snapshot.staff}

    if outcome.has_solution:
        for (s_idx, j_idx), var in sorted(y_vars.items()):
            if var_vals.get(id(var), 0) == 1:
                member = snapshot.staff[s_idx]
                shift = shift_requirements[j_idx]
                covered_by_shift[j_idx] += 1
                assigned_hours_by_emp[member.employee_code] += shift.duration_hours
                proposals.append(
                    AllocationProposal(
                        resource_category="staff",
                        request_id=shift.shift_id,
                        resource_id=member.employee_code,
                        target_department_code=shift.department_code,
                        source_department_code=member.department_code,
                        is_transfer=(member.department_code != shift.department_code),
                        start_time=shift.start_time,
                        end_time=shift.end_time,
                        role=member.role,
                        details={
                            "shift_category": shift.shift_category,
                            "duration_hours": round(shift.duration_hours, 2),
                            "qualifications": member.qualifications,
                        },
                    )
                )

    unallocated: list[UnallocatedRequest] = []
    uncovered_summary: list[dict[str, Any]] = []
    total_required = sum(s.required_count for s in shift_requirements)
    total_covered = len(proposals)

    if outcome.has_solution or outcome.solver_status in ("INFEASIBLE", "UNKNOWN"):
        for j_idx, shift in enumerate(shift_requirements):
            got = covered_by_shift[j_idx] if outcome.has_solution else 0
            shortfall = shift.required_count - got
            if shortfall > 0:
                reasons = (
                    sorted(ineligible_reasons_by_shift[j_idx])
                    if len(eligible_staff_for_shift[j_idx]) < shift.required_count
                    else ["insufficient_resources"]
                )
                uncovered_summary.append(
                    {
                        "shift_id": shift.shift_id,
                        "department_code": shift.department_code,
                        "role": shift.role,
                        "required_count": shift.required_count,
                        "covered_count": got,
                        "uncovered_count": shortfall,
                    }
                )
                unallocated.append(
                    UnallocatedRequest(
                        request_id=shift.shift_id,
                        resource_category="staff",
                        requested_quantity=shift.required_count,
                        allocated_quantity=got,
                        missing_resource_categories=[f"staff:{shift.role}"],
                        diagnostic_codes=reasons,
                        explanation=(
                            f"Shift '{shift.shift_id}' ({shift.department_code} {shift.role} "
                            f"{shift.shift_category}) uncovered by {shortfall} ({', '.join(reasons)})."
                        ),
                    )
                )

    if outcome.solver_status == "MODEL_INVALID":
        fulfillment_status: FulfillmentStatus = "MODEL_INVALID"
    elif outcome.solver_status == "INFEASIBLE":
        fulfillment_status = "INFEASIBLE"
    elif outcome.solver_status == "UNKNOWN" and not outcome.has_solution:
        fulfillment_status = "SOLVER_TIMEOUT"
    elif total_covered == total_required:
        fulfillment_status = "COMPLETE"
    elif total_covered > 0:
        fulfillment_status = "PARTIAL"
    else:
        fulfillment_status = "NONE"

    scheduled_hours_summary: dict[str, dict[str, Any]] = {}
    remaining_hours_summary: dict[str, float | None] = {}
    totals_list: list[float] = []
    for member in snapshot.staff:
        prior = member.hours_worked_week_to_date + member.committed_hours_outside_horizon
        added = assigned_hours_by_emp[member.employee_code]
        total_h = round(prior + added, 2)
        limit = resolve_effective_weekly_limit(member, policy)
        rem = round(max(0.0, limit - total_h), 2) if limit is not None else None
        remaining_hours_summary[member.employee_code] = rem
        scheduled_hours_summary[member.employee_code] = {
            "prior_committed_hours": round(prior, 2),
            "newly_assigned_hours": round(added, 2),
            "projected_weekly_hours": total_h,
            "weekly_limit_hours": limit,
            "remaining_permitted_hours": rem,
        }
        totals_list.append(total_h)

    diagnostics = []
    if existing_violations:
        diagnostics.append(
            f"Detected {len(existing_violations)} pre-existing staff weekly-hour violation(s); those staff received 0 additional hours."
        )
    effective_fc = forecast_context or snapshot.forecast_context
    if effective_fc is not None and effective_fc.staff_forecasts:
        diagnostics.append(
            f"Attached {len(effective_fc.staff_forecasts)} staff forecast indicator(s); never used as confirmed attendance."
        )

    result = OptimizationResult(
        optimization_type="staff",
        solver_status=outcome.solver_status,
        fulfillment_status=fulfillment_status,
        snapshot_id=snapshot.snapshot_id,
        snapshot_timestamp=snapshot.snapshot_timestamp,
        snapshot_version=snapshot.snapshot_version,
        proposed_assignments=proposals,
        unallocated_requests=unallocated,
        existing_historical_violations=existing_violations,
        resource_utilization={
            "total_required_slots": total_required,
            "covered_slots": total_covered,
            "coverage_rate": round(total_covered / total_required, 4) if total_required else 1.0,
            "reassignments_count": sum(1 for p in proposals if p.is_transfer),
            "workload_distribution": {
                "min_projected_hours": min(totals_list) if totals_list else 0.0,
                "max_projected_hours": max(totals_list) if totals_list else 0.0,
                "mean_projected_hours": round(sum(totals_list) / len(totals_list), 2) if totals_list else 0.0,
            },
        },
        diagnostics=diagnostics,
        objective_value=outcome.objective_value,
        best_objective_bound=outcome.best_objective_bound,
        optimality_gap=outcome.optimality_gap,
        execution_time_ms=outcome.execution_time_ms,
        validation_passed=False,
        policy_version=policy.policy_version,
        policy_source=policy.policy_source,
        domain_details={
            "uncovered_shifts": uncovered_summary,
            "scheduled_hours_per_staff": scheduled_hours_summary,
            "remaining_permitted_hours": remaining_hours_summary,
        },
    )

    if outcome.has_solution:
        t_val0 = time.perf_counter_ns()
        violations = validate_optimization_result(
            result,
            snapshot,
            policy=policy,
            staff_shifts=shift_requirements,
            reference_time=reference_time,
        )
        val_ms = round((time.perf_counter_ns() - t_val0) / 1_000_000.0, 3)
        result.constraint_violations = violations
        result.validation_passed = len(violations) == 0
    else:
        val_ms = 0.0
        result.validation_passed = outcome.solver_status == "INFEASIBLE"

    end_to_end_ms = round((time.perf_counter_ns() - t_entry_ns) / 1_000_000.0, 3)
    result.execution_time_ms = end_to_end_ms
    result.domain_details["latency_breakdown_ms"] = {
        "model_build_ms": round((t_model_built_ns - t_entry_ns) / 1_000_000.0, 3),
        "solver_only_ms": outcome.execution_time_ms,
        "validation_ms": val_ms,
        "end_to_end_decision_ms": end_to_end_ms,
        **stage_info,
    }

    return result
