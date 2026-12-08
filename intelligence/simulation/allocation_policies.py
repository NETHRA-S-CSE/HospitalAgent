"""Allocation strategy adapters connecting SimPy to OR-Tools & rule-based baseline."""

from __future__ import annotations

from datetime import datetime, timedelta

from intelligence.optimization.bed_optimizer import optimize_bed_allocation
from intelligence.optimization.emergency_optimizer import optimize_emergency_resources
from intelligence.optimization.resource_optimizer import (
    optimize_hospital_resources,
    run_rule_based_baseline,
)
from intelligence.optimization.schemas import (
    EmergencyResourceRequest,
    ForecastPlanningContext,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    OptimizationResult,
    PatientAllocationRequest,
)
from intelligence.optimization.solver_utils import SolverConfig
from intelligence.simulation.schemas import ExogenousPatientArrival, PatientJourney


DEFAULT_PLANNING_HOLD_HOURS = 12.0


def build_pending_requests(
    waiting_journeys: list[PatientJourney],
    arrival_map: dict[str, ExogenousPatientArrival],
    *,
    now_utc: datetime,
    now_minute: float,
) -> tuple[list[PatientAllocationRequest], list[EmergencyResourceRequest]]:
    """Build optimizer requests from waiting queue without leaking unrevealed future LoS."""
    bed_reqs: list[PatientAllocationRequest] = []
    emg_reqs: list[EmergencyResourceRequest] = []

    for j in waiting_journeys:
        arr = arrival_map[j.request_id]
        wait_so_far = max(0.0, now_minute - j.arrival_minute)
        hold_mins = arr.planned_los_mins if arr.reveal_los_to_policy else (DEFAULT_PLANNING_HOLD_HOURS * 60.0)
        end_utc = now_utc + timedelta(minutes=float(hold_mins))

        if arr.is_emergency_bundle:
            emg_reqs.append(
                EmergencyResourceRequest(
                    request_id=arr.request_id,
                    patient_id=arr.patient_id,
                    department_code=arr.department_code,
                    start_time=now_utc,
                    end_time=end_utc,
                    priority_level=arr.priority_level,
                    external_priority_weight=arr.external_priority_weight,
                    requires_bed=arr.requires_bed,
                    required_ward_types=arr.required_ward_types,
                    requires_critical_bed=arr.requires_critical_bed,
                    required_staff_roles=arr.required_staff_roles,
                    required_qualifications=arr.required_qualifications,
                    required_equipment_types=arr.required_equipment_types,
                    allow_partial_bundle=arr.allow_partial_bundle,
                    allow_cross_dept_resources=arr.allow_cross_dept_resources,
                )
            )
        else:
            bed_reqs.append(
                PatientAllocationRequest(
                    request_id=arr.request_id,
                    patient_id=arr.patient_id,
                    department_code=arr.department_code,
                    required_ward_types=arr.required_ward_types,
                    requires_critical=arr.requires_critical_bed,
                    priority_level=arr.priority_level,
                    external_priority_weight=arr.external_priority_weight,
                    start_time=now_utc,
                    end_time=end_utc,
                    waiting_time_mins=round(wait_so_far, 6),
                    allowed_transfer_departments=["ER", "MED", "ICU", "SURG", "PED"] if arr.allow_cross_dept_resources else [],
                )
            )
    return bed_reqs, emg_reqs


def run_allocation_strategy(
    strategy: str,
    snapshot: OperationalResourceSnapshot,
    *,
    policy: OptimizationPolicyConfig,
    bed_requests: list[PatientAllocationRequest],
    emergency_requests: list[EmergencyResourceRequest],
    now_utc: datetime,
    forecast_context: ForecastPlanningContext | None = None,
    solver_config: SolverConfig | None = None,
) -> OptimizationResult:
    """Dispatch identical snapshot & requests through Strategy A (rule_based) or Strategy B (optimized)."""
    if forecast_context is not None and strategy == "forecast_assisted":
        snapshot = snapshot.model_copy(update={"forecast_context": forecast_context})

    if strategy == "rule_based":
        if emergency_requests and bed_requests:
            # Emergency critical bundles first, reserving commitments before standard bed requests
            res_emg = run_rule_based_baseline(
                "emergency",
                snapshot,
                policy=policy,
                emergency_requests=emergency_requests,
                reference_time=now_utc,
            )
            from intelligence.optimization.resource_optimizer import _reserve_proposed_commitments

            snap_after = _reserve_proposed_commitments(snapshot, res_emg.proposed_assignments)
            res_bed = run_rule_based_baseline(
                "bed",
                snap_after,
                policy=policy,
                bed_requests=bed_requests,
                reference_time=now_utc,
            )
            return _merge_results("rule_based_greedy_baseline", snapshot, res_emg, res_bed)
        if emergency_requests:
            return run_rule_based_baseline(
                "emergency",
                snapshot,
                policy=policy,
                emergency_requests=emergency_requests,
                reference_time=now_utc,
            )
        return run_rule_based_baseline(
            "bed",
            snapshot,
            policy=policy,
            bed_requests=bed_requests,
            reference_time=now_utc,
        )

    if strategy in ("optimized", "forecast_assisted"):
        if emergency_requests and bed_requests:
            res = optimize_hospital_resources(
                "multi_resource",
                snapshot,
                policy=policy,
                emergency_requests=emergency_requests,
                bed_requests=bed_requests,
                forecast_context=forecast_context if strategy == "forecast_assisted" else None,
                reference_time=now_utc,
                solver_config=solver_config,
            )
            return res
        if emergency_requests:
            return optimize_emergency_resources(
                snapshot,
                emergency_requests,
                policy,
                forecast_context=forecast_context if strategy == "forecast_assisted" else None,
                reference_time=now_utc,
                solver_config=solver_config,
            )
        return optimize_bed_allocation(
            snapshot,
            bed_requests,
            policy,
            forecast_context=forecast_context if strategy == "forecast_assisted" else None,
            reference_time=now_utc,
            solver_config=solver_config,
        )

    raise ValueError(f"Unsupported allocation strategy '{strategy}'.")


def _merge_results(
    engine_name: str,
    snapshot: OperationalResourceSnapshot,
    res_emg: OptimizationResult,
    res_bed: OptimizationResult,
) -> OptimizationResult:
    all_props = list(res_emg.proposed_assignments) + list(res_bed.proposed_assignments)
    all_unalloc = list(res_emg.unallocated_requests) + list(res_bed.unallocated_requests)
    if "INFEASIBLE" in (res_emg.solver_status, res_bed.solver_status):
        solver_st = "INFEASIBLE"
        ful_st = "INFEASIBLE"
    elif not all_unalloc:
        solver_st = "FEASIBLE"
        ful_st = "COMPLETE"
    elif all_props:
        solver_st = "FEASIBLE"
        ful_st = "PARTIAL"
    else:
        solver_st = "FEASIBLE"
        ful_st = "NONE"

    lb_emg = res_emg.domain_details.get("latency_breakdown_ms", {})
    lb_bed = res_bed.domain_details.get("latency_breakdown_ms", {})
    e2e_ms = round(res_emg.execution_time_ms + res_bed.execution_time_ms, 3)

    return OptimizationResult(
        optimization_type="multi_resource",
        solver_engine=engine_name,
        solver_status=solver_st,  # type: ignore[arg-type]
        fulfillment_status=ful_st,  # type: ignore[arg-type]
        snapshot_id=snapshot.snapshot_id,
        snapshot_timestamp=snapshot.snapshot_timestamp,
        snapshot_version=snapshot.snapshot_version,
        proposed_assignments=all_props,
        unallocated_requests=all_unalloc,
        constraint_violations=list(res_emg.constraint_violations) + list(res_bed.constraint_violations),
        execution_time_ms=e2e_ms,
        validation_passed=res_emg.validation_passed and res_bed.validation_passed,
        policy_version=res_emg.policy_version,
        policy_source=res_emg.policy_source,
        domain_details={
            "latency_breakdown_ms": {
                "solver_only_ms": round(
                    float(lb_emg.get("solver_only_ms", res_emg.execution_time_ms))
                    + float(lb_bed.get("solver_only_ms", res_bed.execution_time_ms)),
                    3,
                ),
                "validation_ms": round(
                    float(lb_emg.get("validation_ms", 0.0)) + float(lb_bed.get("validation_ms", 0.0)),
                    3,
                ),
                "end_to_end_decision_ms": e2e_ms,
            }
        },
    )
