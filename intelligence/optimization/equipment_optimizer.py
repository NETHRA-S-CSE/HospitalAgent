"""Equipment Allocation Optimizer using Google OR-Tools CP-SAT."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import time
from typing import Any

from intelligence.optimization.constraints import (
    check_equipment_eligibility,
    intervals_overlap,
    validate_snapshot_freshness,
)
from intelligence.optimization.schemas import (
    AllocationProposal,
    EquipmentRequest,
    ForecastPlanningContext,
    FulfillmentStatus,
    InvalidOptimizationInputError,
    MissingOptimizationPolicyError,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    OptimizationResult,
    UnallocatedRequest,
)
from intelligence.optimization.solver_utils import (
    SolverConfig,
    create_cp_model,
    solve_two_stage_lexicographic,
)
from intelligence.optimization.validation import validate_optimization_result


def optimize_equipment_allocation(
    snapshot: OperationalResourceSnapshot,
    requests: list[EquipmentRequest],
    policy: OptimizationPolicyConfig,
    *,
    forecast_context: ForecastPlanningContext | None = None,
    reference_time: datetime | None = None,
    solver_config: SolverConfig | None = None,
) -> OptimizationResult:
    """Optimize medical equipment assignments honoring portability, maintenance, and locks."""
    validate_snapshot_freshness(snapshot, reference_time=reference_time)
    t_entry_ns = time.perf_counter_ns()

    if not policy.equipment_policy_configured:
        raise MissingOptimizationPolicyError(
            "Equipment allocation requires 'equipment_policy_configured=True' in policy."
        )

    seen_reqs: set[str] = set()
    for req in requests:
        if req.request_id in seen_reqs:
            raise InvalidOptimizationInputError(f"Duplicate equipment request_id '{req.request_id}'.")
        seen_reqs.add(req.request_id)

    seen_tags: set[str] = set()
    for eq in snapshot.equipment:
        if eq.asset_tag in seen_tags:
            raise InvalidOptimizationInputError(f"Duplicate asset_tag '{eq.asset_tag}' in snapshot.")
        seen_tags.add(eq.asset_tag)

    if not requests:
        return OptimizationResult(
            optimization_type="equipment",
            solver_status="OPTIMAL",
            fulfillment_status="COMPLETE",
            snapshot_id=snapshot.snapshot_id,
            snapshot_timestamp=snapshot.snapshot_timestamp,
            snapshot_version=snapshot.snapshot_version,
            resource_utilization={"total_requested_units": 0, "allocated_units": 0, "fulfillment_rate": 1.0},
            diagnostics=["No equipment allocation requests supplied."],
            objective_value=0.0,
            best_objective_bound=0.0,
            optimality_gap=0.0,
            execution_time_ms=0.0,
            validation_passed=True,
            policy_version=policy.policy_version,
            policy_source=policy.policy_source,
            domain_details={"proposed_transfers": [], "remaining_equipment_availability_by_type": {}},
        )

    model = create_cp_model()
    z_vars: dict[tuple[int, int], Any] = {}
    ineligible_reasons_by_req: dict[int, set[str]] = defaultdict(set)
    eligible_eq_for_req: dict[int, list[int]] = defaultdict(list)

    for r_idx, req in enumerate(requests):
        for e_idx, eq in enumerate(snapshot.equipment):
            ok, reasons = check_equipment_eligibility(
                eq,
                req,
                policy,
                snapshot.existing_equipment_commitments,
            )
            if ok:
                var = model.NewBoolVar(f"z_r{r_idx}_e{e_idx}")
                z_vars[(r_idx, e_idx)] = var
                eligible_eq_for_req[r_idx].append(e_idx)
            elif eq.equipment_type == req.equipment_type:
                ineligible_reasons_by_req[r_idx].update(reasons)

    # 1. Request quantity & locked asset tags
    for r_idx, req in enumerate(requests):
        vars_r = [z_vars[(r_idx, e_idx)] for e_idx in eligible_eq_for_req[r_idx]]
        if policy.fulfillment_mode == "strict":
            model.Add(sum(vars_r) == req.required_quantity)
        else:
            model.Add(sum(vars_r) <= req.required_quantity)

        for tag in req.locked_asset_tags:
            matched = [
                e_idx for e_idx in eligible_eq_for_req[r_idx]
                if snapshot.equipment[e_idx].asset_tag == tag
            ]
            if not matched:
                if policy.fulfillment_mode == "strict":
                    model.Add(0 == 1)
            else:
                model.Add(z_vars[(r_idx, matched[0])] == 1)

    for e_idx, eq in enumerate(snapshot.equipment):
        if eq.locked_for_request_id is not None:
            for r_idx, req in enumerate(requests):
                if req.request_id == eq.locked_for_request_id and (r_idx, e_idx) in z_vars:
                    model.Add(z_vars[(r_idx, e_idx)] == 1)

    # 2. Prevent overlapping equipment bookings across requests
    for e_idx in range(len(snapshot.equipment)):
        active_reqs = [r_idx for r_idx in range(len(requests)) if (r_idx, e_idx) in z_vars]
        if len(active_reqs) <= 1:
            continue
        for i in range(len(active_reqs)):
            r1 = active_reqs[i]
            for j in range(i + 1, len(active_reqs)):
                r2 = active_reqs[j]
                if intervals_overlap(
                    requests[r1].start_time,
                    requests[r1].end_time,
                    requests[r2].start_time,
                    requests[r2].end_time,
                ):
                    model.Add(z_vars[(r1, e_idx)] + z_vars[(r2, e_idx)] <= 1)

    # 3. Staged Lexicographic Objectives (Stage 1: primary fulfillment; Stage 2: transfers, setup, reserves)
    w = policy.objective_weights
    primary_terms: list[Any] = []
    secondary_terms: list[Any] = []
    for (r_idx, e_idx), var in z_vars.items():
        req = requests[r_idx]
        eq = snapshot.equipment[e_idx]
        prio = int(req.external_priority_weight or 1)
        primary_terms.append(prio * var)
        sec_coeff = 0
        if eq.department_code != req.department_code:
            sec_coeff -= w.transfer_penalty + int(eq.transfer_setup_mins)
        if eq.asset_tag in req.locked_asset_tags or eq.locked_for_request_id == req.request_id:
            sec_coeff += w.preserve_locked_bonus
        if sec_coeff != 0:
            secondary_terms.append(sec_coeff * var)

    all_types = sorted({eq.equipment_type for eq in snapshot.equipment} | set(policy.min_reserve_equipment_by_type.keys()))
    for eq_type in all_types:
        avail_indices = [
            e_idx for e_idx, eq in enumerate(snapshot.equipment)
            if eq.equipment_type == eq_type and eq.status == "available"
        ]
        target_res = policy.min_reserve_equipment_by_type.get(eq_type, 0)
        if target_res > 0 and avail_indices:
            used_vars = [
                z_vars[(r_idx, e_idx)]
                for e_idx in avail_indices
                for r_idx in range(len(requests))
                if (r_idx, e_idx) in z_vars
            ]
            shortfall = model.NewIntVar(0, target_res, f"eq_reserve_shortfall_{eq_type}")
            model.Add(shortfall >= target_res - (len(avail_indices) - sum(used_vars)))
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
        decision_vars=list(z_vars.values()),
    )

    proposals: list[AllocationProposal] = []
    proposed_transfers: list[dict[str, Any]] = []
    allocated_by_req: dict[int, int] = defaultdict(int)
    assigned_eq_indices: set[int] = set()

    if outcome.has_solution:
        for (r_idx, e_idx), var in sorted(z_vars.items()):
            if var_vals.get(id(var), 0) == 1:
                req = requests[r_idx]
                eq = snapshot.equipment[e_idx]
                allocated_by_req[r_idx] += 1
                assigned_eq_indices.add(e_idx)
                is_tx = eq.department_code != req.department_code
                prop = AllocationProposal(
                    resource_category="equipment",
                    request_id=req.request_id,
                    resource_id=eq.asset_tag,
                    target_department_code=req.department_code,
                    source_department_code=eq.department_code,
                    is_transfer=is_tx,
                    start_time=req.start_time,
                    end_time=req.end_time,
                    equipment_type=eq.equipment_type,
                    details={
                        "is_portable": eq.is_portable,
                        "transfer_setup_mins": eq.transfer_setup_mins if is_tx else 0,
                    },
                )
                proposals.append(prop)
                if is_tx:
                    proposed_transfers.append(
                        {
                            "asset_tag": eq.asset_tag,
                            "equipment_type": eq.equipment_type,
                            "from_department": eq.department_code,
                            "to_department": req.department_code,
                            "request_id": req.request_id,
                            "transfer_setup_mins": eq.transfer_setup_mins,
                        }
                    )

    total_requested = sum(r.required_quantity for r in requests)
    total_allocated = len(proposals)
    unallocated: list[UnallocatedRequest] = []
    if outcome.has_solution or outcome.solver_status in ("INFEASIBLE", "UNKNOWN"):
        for r_idx, req in enumerate(requests):
            got = allocated_by_req[r_idx] if outcome.has_solution else 0
            shortfall = req.required_quantity - got
            if shortfall > 0:
                reasons = (
                    sorted(ineligible_reasons_by_req[r_idx])
                    if len(eligible_eq_for_req[r_idx]) < req.required_quantity
                    else ["insufficient_resources"]
                )
                unallocated.append(
                    UnallocatedRequest(
                        request_id=req.request_id,
                        resource_category="equipment",
                        requested_quantity=req.required_quantity,
                        allocated_quantity=got,
                        missing_resource_categories=[f"equipment:{req.equipment_type}"],
                        diagnostic_codes=reasons,
                        explanation=(
                            f"Equipment request '{req.request_id}' ({req.department_code} {req.equipment_type}) "
                            f"unfulfilled by {shortfall} ({', '.join(reasons)})."
                        ),
                    )
                )

    if outcome.solver_status == "MODEL_INVALID":
        fulfillment_status: FulfillmentStatus = "MODEL_INVALID"
    elif outcome.solver_status == "INFEASIBLE":
        fulfillment_status = "INFEASIBLE"
    elif outcome.solver_status == "UNKNOWN" and not outcome.has_solution:
        fulfillment_status = "SOLVER_TIMEOUT"
    elif total_allocated == total_requested:
        fulfillment_status = "COMPLETE"
    elif total_allocated > 0:
        fulfillment_status = "PARTIAL"
    else:
        fulfillment_status = "NONE"

    remaining_by_type: dict[str, int] = {}
    util_by_type: dict[str, Any] = {}
    for eq_type in sorted({eq.equipment_type for eq in snapshot.equipment}):
        units = [e for e in snapshot.equipment if e.equipment_type == eq_type]
        avail_after = sum(
            1
            for idx, eq in enumerate(snapshot.equipment)
            if eq.equipment_type == eq_type and eq.status == "available" and idx not in assigned_eq_indices
        )
        used_now = sum(1 for idx in assigned_eq_indices if snapshot.equipment[idx].equipment_type == eq_type)
        initially_in_use = sum(1 for eq in units if eq.status in ("in_use", "reserved"))
        remaining_by_type[eq_type] = avail_after
        util_by_type[eq_type] = {
            "total_units": len(units),
            "newly_allocated_units": used_now,
            "remaining_available_units": avail_after,
            "utilization_pct": round(((initially_in_use + used_now) / len(units)) * 100.0, 2) if units else 0.0,
        }

    result = OptimizationResult(
        optimization_type="equipment",
        solver_status=outcome.solver_status,
        fulfillment_status=fulfillment_status,
        snapshot_id=snapshot.snapshot_id,
        snapshot_timestamp=snapshot.snapshot_timestamp,
        snapshot_version=snapshot.snapshot_version,
        proposed_assignments=proposals,
        unallocated_requests=unallocated,
        resource_utilization={
            "total_requested_units": total_requested,
            "allocated_units": total_allocated,
            "fulfillment_rate": round(total_allocated / total_requested, 4) if total_requested else 1.0,
            "transfers_count": len(proposed_transfers),
            "equipment_utilization_by_type": util_by_type,
        },
        diagnostics=(
            ["Strict fulfillment infeasible under current availability, portability, and maintenance constraints."]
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
            "proposed_transfers": proposed_transfers,
            "remaining_equipment_availability_by_type": remaining_by_type,
        },
    )

    if outcome.has_solution:
        t_val0 = time.perf_counter_ns()
        violations = validate_optimization_result(
            result,
            snapshot,
            policy=policy,
            equipment_requests=requests,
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
