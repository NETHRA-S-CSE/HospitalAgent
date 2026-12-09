"""Joint Emergency Resource Optimizer using Google OR-Tools CP-SAT.

Simultaneously allocates coordinated resource bundles (beds, qualified staff, and
medical equipment) inside one CP-SAT model so shared resources cannot be double-booked
or committed incompatibly across emergency requests.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import time
from typing import Any

from intelligence.optimization.constraints import (
    check_bed_eligibility,
    check_equipment_eligibility,
    check_staff_eligibility,
    detect_existing_staff_violations,
    gap_hours_between,
    intervals_overlap,
    resolve_effective_weekly_limit,
    validate_snapshot_freshness,
)
from intelligence.optimization.schemas import (
    AllocationProposal,
    EmergencyResourceRequest,
    EquipmentRequest,
    ForecastPlanningContext,
    FulfillmentStatus,
    InvalidOptimizationInputError,
    MissingOptimizationPolicyError,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    OptimizationResult,
    PatientAllocationRequest,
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


_SYNTHETIC_EMERGENCY_PRIORITY: dict[str, int] = {
    "critical": 10,
    "urgent": 5,
    "standard": 2,
    "scheduled": 1,
}


def _emergency_weight(req: EmergencyResourceRequest, policy: OptimizationPolicyConfig) -> int:
    if req.external_priority_weight is not None:
        return int(req.external_priority_weight)
    if policy.policy_source == "synthetic_test_policy":
        return _SYNTHETIC_EMERGENCY_PRIORITY.get(req.priority_level, 1)
    return 1


def optimize_emergency_resources(
    snapshot: OperationalResourceSnapshot,
    requests: list[EmergencyResourceRequest],
    policy: OptimizationPolicyConfig,
    *,
    forecast_context: ForecastPlanningContext | None = None,
    reference_time: datetime | None = None,
    solver_config: SolverConfig | None = None,
) -> OptimizationResult:
    """Coordinated joint CP-SAT optimization of emergency bed, staff, and equipment bundles."""
    validate_snapshot_freshness(snapshot, reference_time=reference_time)
    t_entry_ns = time.perf_counter_ns()

    if not policy.emergency_policy_configured:
        raise MissingOptimizationPolicyError(
            "Emergency optimization requires 'emergency_policy_configured=True' in policy."
        )

    needs_bed = any(r.requires_bed for r in requests)
    needs_staff = any(bool(r.required_staff_roles) for r in requests)
    needs_eq = any(bool(r.required_equipment_types) for r in requests)

    if needs_bed and (policy.bed_compatibility_rules is None or not policy.critical_bed_policy_configured):
        raise MissingOptimizationPolicyError(
            "Emergency requests requiring beds also require 'bed_compatibility_rules' and 'critical_bed_policy_configured=True'."
        )
    if needs_staff and (not policy.staffing_requirements_configured or policy.max_weekly_hours is None):
        raise MissingOptimizationPolicyError(
            "Emergency requests requiring staff also require 'staffing_requirements_configured=True' and 'max_weekly_hours'."
        )
    if needs_eq and not policy.equipment_policy_configured:
        raise MissingOptimizationPolicyError(
            "Emergency requests requiring equipment also require 'equipment_policy_configured=True'."
        )

    seen_reqs: set[str] = set()
    for req in requests:
        if req.request_id in seen_reqs:
            raise InvalidOptimizationInputError(f"Duplicate emergency request_id '{req.request_id}'.")
        seen_reqs.add(req.request_id)

    existing_violations = detect_existing_staff_violations(snapshot.staff, policy) if needs_staff else []

    if not requests:
        return OptimizationResult(
            optimization_type="emergency",
            solver_status="OPTIMAL",
            fulfillment_status="COMPLETE",
            snapshot_id=snapshot.snapshot_id,
            snapshot_timestamp=snapshot.snapshot_timestamp,
            snapshot_version=snapshot.snapshot_version,
            existing_historical_violations=existing_violations,
            resource_utilization={"total_emergency_requests": 0, "fully_fulfilled_requests": 0, "fulfillment_rate": 1.0},
            diagnostics=["No emergency resource requests supplied."],
            objective_value=0.0,
            best_objective_bound=0.0,
            optimality_gap=0.0,
            execution_time_ms=0.0,
            validation_passed=True,
            policy_version=policy.policy_version,
            policy_source=policy.policy_source,
            domain_details={"fully_fulfilled_request_ids": [], "partially_fulfilled_request_ids": []},
        )

    model = create_cp_model()

    xb: dict[tuple[int, int], Any] = {}
    xs: dict[tuple[int, int, str], Any] = {}
    xe: dict[tuple[int, int, str], Any] = {}
    full_vars: dict[int, Any] = {}
    missing_reasons: dict[int, list[str]] = defaultdict(list)

    all_dept_codes = sorted({d.code for d in snapshot.departments} | {b.department_code for b in snapshot.beds})

    for r_idx, req in enumerate(requests):
        full_var = model.NewBoolVar(f"emg_full_r{r_idx}")
        full_vars[r_idx] = full_var

        # 1. Candidate beds for this emergency request
        eligible_b: list[int] = []
        if req.requires_bed:
            bed_req = PatientAllocationRequest(
                request_id=req.request_id,
                patient_id=req.patient_id,
                department_code=req.department_code,
                required_ward_types=req.required_ward_types,
                requires_critical=req.requires_critical_bed,
                priority_level=req.priority_level,
                external_priority_weight=req.external_priority_weight,
                start_time=req.start_time,
                end_time=req.end_time,
                allowed_transfer_departments=all_dept_codes if req.allow_cross_dept_resources else [],
            )
            for b_idx, bed in enumerate(snapshot.beds):
                ok, _ = check_bed_eligibility(bed, bed_req, policy, snapshot.existing_bed_commitments)
                if ok:
                    xb[(r_idx, b_idx)] = model.NewBoolVar(f"emg_xb_r{r_idx}_b{b_idx}")
                    eligible_b.append(b_idx)
            if not eligible_b:
                missing_reasons[r_idx].append("bed")

        # 2. Candidate staff per required role
        eligible_s_by_role: dict[str, list[int]] = defaultdict(list)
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
            for s_idx, member in enumerate(snapshot.staff):
                ok, _ = check_staff_eligibility(member, shift_req, policy, snapshot.existing_staff_commitments)
                if ok:
                    xs[(r_idx, s_idx, role)] = model.NewBoolVar(f"emg_xs_r{r_idx}_s{s_idx}_{role}")
                    eligible_s_by_role[role].append(s_idx)
            if len(eligible_s_by_role[role]) < need_cnt:
                missing_reasons[r_idx].append(f"staff:{role}")

        # 3. Candidate equipment per required type
        eligible_e_by_type: dict[str, list[int]] = defaultdict(list)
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
            for e_idx, eq in enumerate(snapshot.equipment):
                ok, _ = check_equipment_eligibility(eq, eq_req, policy, snapshot.existing_equipment_commitments)
                if ok:
                    xe[(r_idx, e_idx, eq_type)] = model.NewBoolVar(f"emg_xe_r{r_idx}_e{e_idx}_{eq_type}")
                    eligible_e_by_type[eq_type].append(e_idx)
            if len(eligible_e_by_type[eq_type]) < need_qty:
                missing_reasons[r_idx].append(f"equipment:{eq_type}")

        # 4. Bundle synchronization constraints
        allow_partial = (policy.fulfillment_mode == "partial") and req.allow_partial_bundle

        if policy.fulfillment_mode == "strict":
            model.Add(full_var == 1)

        if not allow_partial:
            if req.requires_bed:
                model.Add(sum(xb[(r_idx, b_idx)] for b_idx in eligible_b) == full_var)
            for role, need_cnt in req.required_staff_roles.items():
                model.Add(sum(xs[(r_idx, s_idx, role)] for s_idx in eligible_s_by_role[role]) == need_cnt * full_var)
            for eq_type, need_qty in req.required_equipment_types.items():
                model.Add(sum(xe[(r_idx, e_idx, eq_type)] for e_idx in eligible_e_by_type[eq_type]) == need_qty * full_var)
        else:
            # Partial bundle allowed explicitly: cap each category at needed amount, full_var == 1 iff all met
            component_terms: list[Any] = []
            total_needed = (1 if req.requires_bed else 0) + sum(req.required_staff_roles.values()) + sum(req.required_equipment_types.values())
            if req.requires_bed:
                b_sum = sum(xb[(r_idx, b_idx)] for b_idx in eligible_b)
                model.Add(b_sum <= 1)
                model.Add(b_sum >= full_var)
                component_terms.append(b_sum)
            for role, need_cnt in req.required_staff_roles.items():
                s_sum = sum(xs[(r_idx, s_idx, role)] for s_idx in eligible_s_by_role[role])
                model.Add(s_sum <= need_cnt)
                model.Add(s_sum >= need_cnt * full_var)
                component_terms.append(s_sum)
            for eq_type, need_qty in req.required_equipment_types.items():
                e_sum = sum(xe[(r_idx, e_idx, eq_type)] for e_idx in eligible_e_by_type[eq_type])
                model.Add(e_sum <= need_qty)
                model.Add(e_sum >= need_qty * full_var)
                component_terms.append(e_sum)
            model.Add(sum(component_terms) >= total_needed * full_var)

    # 5. Global exclusivity & staff working-hour / rest constraints across ALL emergency requests
    for b_idx in range(len(snapshot.beds)):
        active_reqs = [r_idx for r_idx in range(len(requests)) if (r_idx, b_idx) in xb]
        if len(active_reqs) > 1:
            add_interval_exclusivity_cliques(
                model,
                [
                    (xb[(r_idx, b_idx)], requests[r_idx].start_time, requests[r_idx].end_time)
                    for r_idx in active_reqs
                ],
            )

    min_rest = float(policy.min_rest_hours_between_shifts or 0.0)
    for s_idx, member in enumerate(snapshot.staff):
        s_entries = [(r_idx, role) for (r_idx, st_idx, role) in xs.keys() if st_idx == s_idx]
        # Staff member can serve at most one role per request and no overlapping/under-rested requests
        for i in range(len(s_entries)):
            r1, role1 = s_entries[i]
            for j in range(i + 1, len(s_entries)):
                r2, role2 = s_entries[j]
                if r1 == r2:
                    model.Add(xs[(r1, s_idx, role1)] + xs[(r2, s_idx, role2)] <= 1)
                else:
                    conflict = intervals_overlap(
                        requests[r1].start_time,
                        requests[r1].end_time,
                        requests[r2].start_time,
                        requests[r2].end_time,
                    )
                    if not conflict and min_rest > 0.0:
                        if requests[r1].end_time <= requests[r2].start_time:
                            conflict = gap_hours_between(requests[r1].end_time, requests[r2].start_time) < min_rest - 1e-6
                        elif requests[r2].end_time <= requests[r1].start_time:
                            conflict = gap_hours_between(requests[r2].end_time, requests[r1].start_time) < min_rest - 1e-6
                    if conflict:
                        model.Add(xs[(r1, s_idx, role1)] + xs[(r2, s_idx, role2)] <= 1)

        if s_entries and needs_staff:
            limit_hours = resolve_effective_weekly_limit(member, policy)
            if limit_hours is not None:
                prior_mins = scale_hours_to_minutes(
                    member.hours_worked_week_to_date + member.committed_hours_outside_horizon
                )
                limit_mins = scale_hours_to_minutes(limit_hours)
                added_mins = sum(
                    scale_hours_to_minutes((requests[r_idx].end_time - requests[r_idx].start_time).total_seconds() / 3600.0)
                    * xs[(r_idx, s_idx, role)]
                    for (r_idx, role) in s_entries
                )
                if prior_mins > limit_mins:
                    for (r_idx, role) in s_entries:
                        model.Add(xs[(r_idx, s_idx, role)] == 0)
                else:
                    model.Add(prior_mins + added_mins <= limit_mins)

    for e_idx in range(len(snapshot.equipment)):
        e_entries = [(r_idx, eq_t) for (r_idx, eq_idx, eq_t) in xe.keys() if eq_idx == e_idx]
        for i in range(len(e_entries)):
            r1, t1 = e_entries[i]
            for j in range(i + 1, len(e_entries)):
                r2, t2 = e_entries[j]
                if r1 == r2 or intervals_overlap(
                    requests[r1].start_time,
                    requests[r1].end_time,
                    requests[r2].start_time,
                    requests[r2].end_time,
                ):
                    model.Add(xe[(r1, e_idx, t1)] + xe[(r2, e_idx, t2)] <= 1)

    # 6. Staged Lexicographic Objectives:
    #    Stage 1: Maximize full priority-weighted emergency bundle completion strictly
    #    Stage 2: Maximize partial bundle components (where enabled) while minimizing transfers
    w = policy.objective_weights
    primary_terms: list[Any] = [
        _emergency_weight(req, policy) * full_vars[r_idx]
        for r_idx, req in enumerate(requests)
    ]
    secondary_terms: list[Any] = []
    for (r_idx, b_idx), var in xb.items():
        penalty = w.transfer_penalty if snapshot.beds[b_idx].department_code != requests[r_idx].department_code else 0
        secondary_terms.append((w.partial_component_weight - penalty) * var)
    for (r_idx, s_idx, _), var in xs.items():
        penalty = w.transfer_penalty if snapshot.staff[s_idx].department_code != requests[r_idx].department_code else 0
        secondary_terms.append((w.partial_component_weight - penalty) * var)
    for (r_idx, e_idx, _), var in xe.items():
        penalty = w.transfer_penalty if snapshot.equipment[e_idx].department_code != requests[r_idx].department_code else 0
        secondary_terms.append((w.partial_component_weight - penalty) * var)

    primary_expr = sum(primary_terms) if primary_terms else 0
    secondary_expr = sum(secondary_terms) if secondary_terms else 0
    t_model_built_ns = time.perf_counter_ns()

    cfg = solver_config or SolverConfig(
        time_limit_seconds=policy.solver_time_limit_seconds,
        num_search_workers=policy.solver_num_workers,
        random_seed=policy.random_seed,
    )
    all_vars = list(full_vars.values()) + list(xb.values()) + list(xs.values()) + list(xe.values())
    outcome, var_vals, stage_info = solve_two_stage_lexicographic(
        model,
        primary_expr,
        secondary_expr,
        cfg,
        decision_vars=all_vars,
    )

    proposals: list[AllocationProposal] = []
    full_ids: list[str] = []
    partial_ids: list[str] = []
    unallocated: list[UnallocatedRequest] = []
    unfilled_ids: list[str] = []
    unallocated_diagnostics: list[dict[str, Any]] = []

    if outcome.has_solution:
        assigned_bed_idxs = {b_idx for (_, b_idx), var in xb.items() if var_vals.get(id(var), 0) == 1}
        assigned_staff_idxs = {s_idx for (_, s_idx, _), var in xs.items() if var_vals.get(id(var), 0) == 1}
        assigned_eq_idxs = {e_idx for (_, e_idx, _), var in xe.items() if var_vals.get(id(var), 0) == 1}

        for r_idx, req in enumerate(requests):
            is_full = var_vals.get(id(full_vars[r_idx]), 0) == 1
            req_props: list[AllocationProposal] = []

            for (ri, b_idx), var in sorted(xb.items()):
                if ri == r_idx and var_vals.get(id(var), 0) == 1:
                    bed = snapshot.beds[b_idx]
                    req_props.append(
                        AllocationProposal(
                            resource_category="bed",
                            request_id=req.request_id,
                            resource_id=bed.bed_number,
                            target_department_code=req.department_code,
                            source_department_code=bed.department_code,
                            is_transfer=(bed.department_code != req.department_code),
                            start_time=req.start_time,
                            end_time=req.end_time,
                            patient_id=req.patient_id,
                            details={"is_critical": bed.is_critical, "ward_type": bed.ward_type},
                        )
                    )
            for (ri, s_idx, role), var in sorted(xs.items()):
                if ri == r_idx and var_vals.get(id(var), 0) == 1:
                    member = snapshot.staff[s_idx]
                    req_props.append(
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
                            details={"qualifications": member.qualifications},
                        )
                    )
            for (ri, e_idx, eq_type), var in sorted(xe.items()):
                if ri == r_idx and var_vals.get(id(var), 0) == 1:
                    eq = snapshot.equipment[e_idx]
                    req_props.append(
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
                            details={"is_portable": eq.is_portable},
                        )
                    )

            proposals.extend(req_props)

            # Determine unallocated categories and distinguish blocking causes vs atomic bundle rollbacks
            unallocated_bundle_cats: list[str] = []
            if req.requires_bed and not any(p.resource_category == "bed" for p in req_props):
                unallocated_bundle_cats.append("bed")
            for role, need_cnt in req.required_staff_roles.items():
                got = sum(1 for p in req_props if p.resource_category == "staff" and p.role == role)
                if got < need_cnt:
                    unallocated_bundle_cats.append(f"staff:{role}")
            for eq_type, need_qty in req.required_equipment_types.items():
                got = sum(1 for p in req_props if p.resource_category == "equipment" and p.equipment_type == eq_type)
                if got < need_qty:
                    unallocated_bundle_cats.append(f"equipment:{eq_type}")

            if is_full and not unallocated_bundle_cats:
                full_ids.append(req.request_id)
            else:
                if req_props:
                    partial_ids.append(req.request_id)
                else:
                    unfilled_ids.append(req.request_id)

                pre_solve_missing = sorted(set(missing_reasons[r_idx]))
                contended_missing: list[str] = []
                if not req_props and not pre_solve_missing:
                    # Identify categories exhausted by competing higher-priority bundles
                    avail_b = [bi for (ri, bi) in xb if ri == r_idx and bi not in assigned_bed_idxs]
                    if req.requires_bed and not avail_b:
                        contended_missing.append("bed")
                    for role, need_cnt in req.required_staff_roles.items():
                        avail_s = [si for (ri, si, rl) in xs if ri == r_idx and rl == role and si not in assigned_staff_idxs]
                        if len(avail_s) < need_cnt:
                            contended_missing.append(f"staff:{role}")
                    for eq_type, need_qty in req.required_equipment_types.items():
                        avail_e = [ei for (ri, ei, et) in xe if ri == r_idx and et == eq_type and ei not in assigned_eq_idxs]
                        if len(avail_e) < need_qty:
                            contended_missing.append(f"equipment:{eq_type}")

                blocking_cats = sorted(set(pre_solve_missing or contended_missing))
                reported_missing = blocking_cats if blocking_cats else unallocated_bundle_cats
                rolled_back_cats = [c for c in unallocated_bundle_cats if c not in reported_missing]
                diag_codes = sorted(
                    {"insufficient_coordinated_resources"}
                    | ({"atomic_bundle_blocked"} if rolled_back_cats and not req_props else set())
                    | {f"missing_{c.replace(':', '_')}" for c in reported_missing}
                )
                exp_msg = (
                    f"Emergency bundle '{req.request_id}' ({req.department_code}) blocked by insufficient eligible "
                    f"{', '.join(reported_missing or ['resources'])}"
                    + (
                        f"; atomic bundle left {', '.join(rolled_back_cats)} unassigned."
                        if rolled_back_cats
                        else "."
                    )
                )
                unallocated_diagnostics.append(
                    {
                        "request_id": req.request_id,
                        "blocking_categories": reported_missing,
                        "rolled_back_bundle_categories": rolled_back_cats,
                        "all_unallocated_categories": unallocated_bundle_cats,
                    }
                )
                unallocated.append(
                    UnallocatedRequest(
                        request_id=req.request_id,
                        resource_category="emergency",
                        requested_quantity=1,
                        allocated_quantity=0,
                        missing_resource_categories=reported_missing,
                        diagnostic_codes=diag_codes,
                        explanation=exp_msg,
                    )
                )
    elif outcome.solver_status in ("INFEASIBLE", "UNKNOWN"):
        for r_idx, req in enumerate(requests):
            missing_cats = list(missing_reasons[r_idx])
            if not missing_cats:
                if req.requires_bed:
                    missing_cats.append("bed")
                missing_cats.extend(f"staff:{role}" for role in req.required_staff_roles)
                missing_cats.extend(f"equipment:{eq_t}" for eq_t in req.required_equipment_types)
            unfilled_ids.append(req.request_id)
            unallocated.append(
                UnallocatedRequest(
                    request_id=req.request_id,
                    resource_category="emergency",
                    requested_quantity=1,
                    allocated_quantity=0,
                    missing_resource_categories=sorted(set(missing_cats)),
                    diagnostic_codes=["strict_bundle_infeasible"],
                    explanation=(
                        f"Strict emergency bundle '{req.request_id}' could not be completely satisfied simultaneously."
                    ),
                )
            )

    if outcome.solver_status == "MODEL_INVALID":
        fulfillment_status: FulfillmentStatus = "MODEL_INVALID"
    elif outcome.solver_status == "INFEASIBLE":
        fulfillment_status = "INFEASIBLE"
    elif outcome.solver_status == "UNKNOWN" and not outcome.has_solution:
        fulfillment_status = "SOLVER_TIMEOUT"
    elif len(full_ids) == len(requests):
        fulfillment_status = "COMPLETE"
    elif full_ids or partial_ids:
        fulfillment_status = "PARTIAL"
    else:
        fulfillment_status = "NONE"

    bed_props = [p for p in proposals if p.resource_category == "bed"]
    staff_props = [p for p in proposals if p.resource_category == "staff"]
    eq_props = [p for p in proposals if p.resource_category == "equipment"]

    result = OptimizationResult(
        optimization_type="emergency",
        solver_status=outcome.solver_status,
        fulfillment_status=fulfillment_status,
        snapshot_id=snapshot.snapshot_id,
        snapshot_timestamp=snapshot.snapshot_timestamp,
        snapshot_version=snapshot.snapshot_version,
        proposed_assignments=proposals,
        unallocated_requests=unallocated,
        existing_historical_violations=existing_violations,
        resource_utilization={
            "total_emergency_requests": len(requests),
            "fully_fulfilled_requests": len(full_ids),
            "partially_fulfilled_requests": len(partial_ids),
            "unfulfilled_requests": len(unfilled_ids),
            "fulfillment_rate": round(len(full_ids) / len(requests), 4),
            "beds_allocated": len(bed_props),
            "staff_allocated": len(staff_props),
            "equipment_allocated": len(eq_props),
            "transfers_count": sum(1 for p in proposals if p.is_transfer),
        },
        diagnostics=(
            ["Strict joint emergency bundle allocation infeasible under hard resource/time-window constraints."]
            if outcome.solver_status == "INFEASIBLE"
            else []
        ),
        objective_value=outcome.objective_value,
        best_objective_bound=outcome.best_objective_bound,
        optimality_gap=outcome.optimality_gap,
        execution_time_ms=outcome.execution_time_ms,
        validation_passed=False,
        policy_version=policy.policy_version,
        policy_source=policy.policy_source,
        domain_details={
            "fully_fulfilled_request_ids": full_ids,
            "partially_fulfilled_request_ids": partial_ids,
            "unfulfilled_request_ids": unfilled_ids,
            "unallocated_diagnostics": unallocated_diagnostics,
            "bed_proposals": [p.model_dump() for p in bed_props],
            "staff_proposals": [p.model_dump() for p in staff_props],
            "equipment_proposals": [p.model_dump() for p in eq_props],
        },
    )

    if outcome.has_solution:
        t_val0 = time.perf_counter_ns()
        violations = validate_optimization_result(
            result,
            snapshot,
            policy=policy,
            emergency_requests=requests,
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
