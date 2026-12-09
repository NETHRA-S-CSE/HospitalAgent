"""Bed Allocation Optimizer using Google OR-Tools CP-SAT."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import time
from typing import Any

from intelligence.optimization.constraints import (
    check_bed_eligibility,
    intervals_overlap,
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
    PatientAllocationRequest,
    UnallocatedRequest,
)
from intelligence.optimization.solver_utils import (
    SolverConfig,
    add_interval_exclusivity_cliques,
    create_cp_model,
    scale_to_int,
    solve_two_stage_lexicographic,
)
from intelligence.optimization.validation import validate_optimization_result


_SYNTHETIC_PRIORITY_WEIGHTS: dict[str, int] = {
    "critical": 4,
    "urgent": 3,
    "standard": 2,
    "scheduled": 1,
}


def _resolve_request_priority_weight(
    req: PatientAllocationRequest,
    policy: OptimizationPolicyConfig,
) -> int:
    if req.external_priority_weight is not None:
        return int(req.external_priority_weight)
    if policy.policy_source == "synthetic_test_policy":
        return _SYNTHETIC_PRIORITY_WEIGHTS.get(req.priority_level, 1)
    # Without external weights on non-synthetic caller policy, treat all eligible requests equally
    return 1


def optimize_bed_allocation(
    snapshot: OperationalResourceSnapshot,
    requests: list[PatientAllocationRequest],
    policy: OptimizationPolicyConfig,
    *,
    forecast_context: ForecastPlanningContext | None = None,
    reference_time: datetime | None = None,
    solver_config: SolverConfig | None = None,
) -> OptimizationResult:
    """Optimize patient-to-bed assignments via OR-Tools CP-SAT without inventing capacity.

    Decision variables:
        ``x[p, b] in {0, 1}`` indicates patient request ``p`` is assigned bed ``b``.
    Hard constraints:
        - Each request receives at most 1 bed (exactly 1 in ``strict`` mode).
        - No bed receives overlapping patient assignments.
        - Occupied, maintenance, and unauthorized reserved beds cannot be allocated.
        - Ward compatibility, critical-care policy, locked assignments, and physical
          department capacities are strictly enforced.
    """
    validate_snapshot_freshness(snapshot, reference_time=reference_time)
    t_entry_ns = time.perf_counter_ns()

    if policy.bed_compatibility_rules is None or not policy.critical_bed_policy_configured:
        raise MissingOptimizationPolicyError(
            "Bed allocation requires 'bed_compatibility_rules' and "
            "'critical_bed_policy_configured=True' in policy."
        )

    # Input uniqueness validation
    seen_req_ids: set[str] = set()
    for req in requests:
        if req.request_id in seen_req_ids:
            raise InvalidOptimizationInputError(f"Duplicate bed request_id '{req.request_id}'.")
        seen_req_ids.add(req.request_id)

    seen_beds: set[str] = set()
    for bed in snapshot.beds:
        if bed.bed_number in seen_beds:
            raise InvalidOptimizationInputError(f"Duplicate bed_number '{bed.bed_number}' in snapshot.")
        seen_beds.add(bed.bed_number)

    dept_cap_map = {d.code: d.bed_capacity for d in snapshot.departments}
    for dept_code, cap in dept_cap_map.items():
        actual_count = sum(1 for b in snapshot.beds if b.department_code == dept_code)
        if actual_count > cap:
            raise InvalidOptimizationInputError(
                f"Department '{dept_code}' snapshot beds ({actual_count}) exceed bed_capacity ({cap})."
            )

    if not requests:
        avail_by_dept = {
            d: sum(1 for b in snapshot.beds if b.department_code == d and b.status == "available")
            for d in {b.department_code for b in snapshot.beds}
        }
        return OptimizationResult(
            optimization_type="bed",
            solver_status="OPTIMAL",
            fulfillment_status="COMPLETE",
            snapshot_id=snapshot.snapshot_id,
            snapshot_timestamp=snapshot.snapshot_timestamp,
            snapshot_version=snapshot.snapshot_version,
            resource_utilization={"bed_utilization_by_dept": {}, "total_eligible_requests": 0},
            diagnostics=["No pending bed allocation requests supplied."],
            objective_value=0.0,
            best_objective_bound=0.0,
            optimality_gap=0.0,
            execution_time_ms=0.0,
            validation_passed=True,
            policy_version=policy.policy_version,
            policy_source=policy.policy_source,
            domain_details={"remaining_bed_availability_by_dept": avail_by_dept},
        )

    model = create_cp_model()
    x_vars: dict[tuple[int, int], Any] = {}
    ineligible_reasons_by_req: dict[int, set[str]] = defaultdict(set)
    eligible_beds_for_req: dict[int, list[int]] = defaultdict(list)
    eligible_reqs_for_bed: dict[int, list[int]] = defaultdict(list)

    # Pre-index beds by department excluding globally unavailable beds (occupied/maintenance)
    # when collecting candidate variables; fall back to full scan only if a request has 0 candidates.
    t_elig0_ns = time.perf_counter_ns()
    all_candidate_indices = [
        b_idx for b_idx, bed in enumerate(snapshot.beds)
        if bed.status not in ("occupied", "maintenance")
    ]
    candidate_beds_by_dept: dict[str, list[int]] = defaultdict(list)
    for b_idx in all_candidate_indices:
        candidate_beds_by_dept[snapshot.beds[b_idx].department_code].append(b_idx)

    for p_idx, req in enumerate(requests):
        if not policy.allow_cross_department_bed_transfer:
            cand_indices = candidate_beds_by_dept.get(req.department_code, [])
        elif req.allowed_transfer_departments:
            target_depts = [req.department_code]
            seen_d = {req.department_code}
            for td in req.allowed_transfer_departments:
                if td not in seen_d:
                    seen_d.add(td)
                    target_depts.append(td)
            cand_indices = [b_idx for d in target_depts for b_idx in candidate_beds_by_dept.get(d, ())]
        else:
            cand_indices = all_candidate_indices
        for b_idx in cand_indices:
            bed = snapshot.beds[b_idx]
            ok, reasons = check_bed_eligibility(bed, req, policy, snapshot.existing_bed_commitments)
            if ok:
                var = model.NewBoolVar(f"x_p{p_idx}_b{b_idx}")
                x_vars[(p_idx, b_idx)] = var
                eligible_beds_for_req[p_idx].append(b_idx)
                eligible_reqs_for_bed[b_idx].append(p_idx)
            else:
                ineligible_reasons_by_req[p_idx].update(reasons)

        if not eligible_beds_for_req[p_idx]:
            for bed in snapshot.beds:
                ok, reasons = check_bed_eligibility(bed, req, policy, snapshot.existing_bed_commitments)
                if not ok:
                    ineligible_reasons_by_req[p_idx].update(reasons)
    t_elig1_ns = time.perf_counter_ns()

    # 1. Request assignment & strict/partial constraints
    for p_idx, req in enumerate(requests):
        vars_p = [x_vars[(p_idx, b_idx)] for b_idx in eligible_beds_for_req[p_idx]]
        if policy.fulfillment_mode == "strict":
            model.Add(sum(vars_p) == 1)
        else:
            model.Add(sum(vars_p) <= 1)

        # Locked bed enforcement when request has an explicit bed lock
        if req.locked_bed_number is not None:
            matching = [
                b_idx for b_idx in eligible_beds_for_req[p_idx]
                if snapshot.beds[b_idx].bed_number == req.locked_bed_number
            ]
            if not matching:
                if policy.fulfillment_mode == "strict":
                    model.Add(0 == 1)
            else:
                model.Add(x_vars[(p_idx, matching[0])] == 1)

    for b_idx, bed in enumerate(snapshot.beds):
        if bed.locked_for_request_id is not None:
            for p_idx in eligible_reqs_for_bed[b_idx]:
                if requests[p_idx].request_id == bed.locked_for_request_id:
                    model.Add(x_vars[(p_idx, b_idx)] == 1)

    # 2. Prevent overlapping assignments on the same bed via exact maximal overlap cliques
    overlap_constraints_count = 0
    for b_idx, active_reqs in eligible_reqs_for_bed.items():
        if len(active_reqs) <= 1:
            continue
        overlap_constraints_count += add_interval_exclusivity_cliques(
            model,
            [
                (x_vars[(p_idx, b_idx)], requests[p_idx].start_time, requests[p_idx].end_time)
                for p_idx in active_reqs
            ],
        )

    # 3. Staged Lexicographic Objectives:
    #    Stage 1: Strict weighted fulfillment (priorities ONLY - wait/transfer penalties cannot discourage fulfillment)
    #    Stage 2: Aging wait reward (+wait) + locked bonus - transfer penalty - reserve shortfall (bounded integers)
    w = policy.objective_weights
    wait_weight = w.effective_wait_aging_weight
    primary_terms: list[Any] = []
    secondary_terms: list[Any] = []

    for (p_idx, b_idx), var in x_vars.items():
        req = requests[p_idx]
        bed = snapshot.beds[b_idx]
        prio = _resolve_request_priority_weight(req, policy)
        primary_terms.append(prio * var)

        sec_coeff = 0
        if bed.department_code != req.department_code:
            sec_coeff -= w.transfer_penalty
        capped_wait = min(scale_to_int(req.waiting_time_mins), w.max_waiting_time_cap_mins)
        sec_coeff += wait_weight * capped_wait
        if req.locked_bed_number == bed.bed_number or bed.locked_for_request_id == req.request_id:
            sec_coeff += w.preserve_locked_bonus
        if sec_coeff != 0:
            secondary_terms.append(sec_coeff * var)

    # Optional reserve preservation objective informed by policy + forecast_context (never overriding hard constraints)
    effective_fc = forecast_context or snapshot.forecast_context
    all_depts = sorted({b.department_code for b in snapshot.beds} | set(policy.min_reserve_beds_by_dept.keys()))
    for dept in all_depts:
        avail_beds_dept = [
            b_idx for b_idx, bed in enumerate(snapshot.beds)
            if bed.department_code == dept and bed.status == "available"
        ]
        target_res = policy.min_reserve_beds_by_dept.get(dept, 0)
        if effective_fc is not None:
            target_res += effective_fc.additional_bed_reserve_by_dept.get(dept, 0)
        if target_res > 0 and avail_beds_dept:
            used_terms = [
                x_vars[(p_idx, b_idx)]
                for b_idx in avail_beds_dept
                for p_idx in eligible_reqs_for_bed[b_idx]
            ]
            shortfall = model.NewIntVar(0, target_res, f"reserve_shortfall_{dept}")
            remaining_var = len(avail_beds_dept) - sum(used_terms)
            model.Add(shortfall >= target_res - remaining_var)
            secondary_terms.append(-w.reserve_shortfall_penalty * shortfall)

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
        decision_vars=list(x_vars.values()),
    )

    proposals: list[AllocationProposal] = []
    assigned_req_indices: set[int] = set()
    assigned_bed_indices: set[int] = set()

    if outcome.has_solution:
        for (p_idx, b_idx), var in sorted(x_vars.items()):
            if var_vals.get(id(var), 0) == 1:
                req = requests[p_idx]
                bed = snapshot.beds[b_idx]
                assigned_req_indices.add(p_idx)
                assigned_bed_indices.add(b_idx)
                proposals.append(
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
                        details={
                            "ward_type": bed.ward_type,
                            "is_critical": bed.is_critical,
                            "priority_level": req.priority_level,
                        },
                    )
                )

    unallocated: list[UnallocatedRequest] = []
    if outcome.has_solution or outcome.solver_status in ("INFEASIBLE", "UNKNOWN"):
        for p_idx, req in enumerate(requests):
            if p_idx in assigned_req_indices:
                continue
            reasons = sorted(ineligible_reasons_by_req[p_idx]) if not eligible_beds_for_req[p_idx] else ["insufficient_resources"]
            unallocated.append(
                UnallocatedRequest(
                    request_id=req.request_id,
                    resource_category="bed",
                    requested_quantity=1,
                    allocated_quantity=0,
                    missing_resource_categories=["bed"],
                    diagnostic_codes=reasons,
                    explanation=(
                        f"Request '{req.request_id}' ({req.department_code}, critical={req.requires_critical}) "
                        f"could not be assigned ({', '.join(reasons)})."
                    ),
                )
            )

    if outcome.solver_status == "MODEL_INVALID":
        fulfillment_status: FulfillmentStatus = "MODEL_INVALID"
    elif outcome.solver_status == "INFEASIBLE":
        fulfillment_status = "INFEASIBLE"
    elif outcome.solver_status == "UNKNOWN" and not outcome.has_solution:
        fulfillment_status = "SOLVER_TIMEOUT"
    elif len(proposals) == len(requests):
        fulfillment_status = "COMPLETE"
    elif proposals:
        fulfillment_status = "PARTIAL"
    else:
        fulfillment_status = "NONE"

    # Utilization & remaining bed availability per department
    remaining_by_dept: dict[str, int] = {}
    util_by_dept: dict[str, Any] = {}
    for dept in sorted({b.department_code for b in snapshot.beds}):
        dept_beds = [b for b in snapshot.beds if b.department_code == dept]
        total_phys = len(dept_beds)
        initially_occupied = sum(1 for b in dept_beds if b.status in ("occupied", "reserved"))
        newly_used = sum(1 for b_idx in assigned_bed_indices if snapshot.beds[b_idx].department_code == dept)
        avail_after = sum(
            1
            for b_idx, b in enumerate(snapshot.beds)
            if b.department_code == dept and b.status == "available" and b_idx not in assigned_bed_indices
        )
        remaining_by_dept[dept] = avail_after
        util_by_dept[dept] = {
            "total_beds": total_phys,
            "newly_allocated_beds": newly_used,
            "projected_occupied_plus_reserved": initially_occupied + newly_used,
            "remaining_available_beds": avail_after,
            "utilization_pct": round(((initially_occupied + newly_used) / total_phys) * 100.0, 2) if total_phys else 0.0,
        }

    diagnostics = []
    if effective_fc is not None:
        diagnostics.append(
            f"Forecast context attached ({len(effective_fc.bed_forecasts)} bed forecasts); used only for soft reserve targets."
        )
    if outcome.solver_status == "INFEASIBLE":
        diagnostics.append("Strict fulfillment infeasible: insufficient eligible beds under hard constraints.")

    result = OptimizationResult(
        optimization_type="bed",
        solver_status=outcome.solver_status,
        fulfillment_status=fulfillment_status,
        snapshot_id=snapshot.snapshot_id,
        snapshot_timestamp=snapshot.snapshot_timestamp,
        snapshot_version=snapshot.snapshot_version,
        proposed_assignments=proposals,
        unallocated_requests=unallocated,
        resource_utilization={
            "total_eligible_requests": len(requests),
            "fulfilled_requests": len(proposals),
            "fulfillment_rate": round(len(proposals) / len(requests), 4),
            "transfers_count": sum(1 for p in proposals if p.is_transfer),
            "bed_utilization_by_dept": util_by_dept,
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
            "remaining_bed_availability_by_dept": remaining_by_dept,
            "assigned_bed_numbers": sorted(p.resource_id for p in proposals),
        },
    )

    if outcome.has_solution:
        t_val0 = time.perf_counter_ns()
        violations = validate_optimization_result(
            result,
            snapshot,
            policy=policy,
            bed_requests=requests,
            reference_time=reference_time,
        )
        val_ms = round((time.perf_counter_ns() - t_val0) / 1_000_000.0, 3)
        result.constraint_violations = violations
        result.validation_passed = len(violations) == 0
    else:
        val_ms = 0.0
        result.validation_passed = outcome.solver_status == "INFEASIBLE"

    end_to_end_ms = round((time.perf_counter_ns() - t_entry_ns) / 1_000_000.0, 3)
    model_build_ms = round((t_model_built_ns - t_entry_ns) / 1_000_000.0, 3)
    result.execution_time_ms = end_to_end_ms
    result.domain_details["latency_breakdown_ms"] = {
        "eligibility_scan_ms": round((t_elig1_ns - t_elig0_ns) / 1_000_000.0, 3),
        "constraint_objective_build_ms": round((t_model_built_ns - t_elig1_ns) / 1_000_000.0, 3),
        "model_build_ms": model_build_ms,
        "solver_only_ms": outcome.execution_time_ms,
        "validation_ms": val_ms,
        "end_to_end_decision_ms": end_to_end_ms,
        "num_decision_vars": len(x_vars),
        "num_overlap_cliques": overlap_constraints_count,
        **stage_info,
    }

    return result
