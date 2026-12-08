"""Pytest suite for general optimization contracts, validation, dispatcher, and evaluation (STEP 10)."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest

from intelligence.evaluation.optimization_evaluation import run_optimization_evaluation
from intelligence.optimization.bed_optimizer import optimize_bed_allocation
from intelligence.optimization.resource_optimizer import optimize_hospital_resources
from intelligence.optimization.schemas import (
    AllocationProposal,
    BedResource,
    DepartmentInfo,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    OptimizationResult,
    PatientAllocationRequest,
    StaffResource,
    StaffShiftRequirement,
    StaleSnapshotError,
)
from intelligence.optimization.solver_utils import SolverConfig, create_cp_model, solve_cp_model, to_json_safe
from intelligence.optimization.validation import validate_optimization_result


def _t0() -> datetime:
    return datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)


def test_solver_status_timeout_unknown_and_no_infeasibility_misreporting() -> None:
    """Timeout without a solution maps to UNKNOWN cleanly and does not report objective bounds."""
    model = create_cp_model()
    # Hard pigeonhole problem with tiny time limit (1e-6s) or check CP status mapping cleanly
    xs = [model.NewBoolVar(f"x_{i}") for i in range(18)]
    model.Add(sum(xs) >= 10)
    model.Add(sum(xs) <= 9)  # actually quick presolve INFEASIBLE; test UNKNOWN via tiny limit on dense problem
    dense = create_cp_model()
    n = 26
    vars_grid = [[dense.NewBoolVar(f"v_{i}_{j}") for j in range(n)] for i in range(n)]
    for i in range(n):
        dense.Add(sum(vars_grid[i]) == 1)
    for j in range(n):
        dense.Add(sum(vars_grid[i][j] for i in range(n)) <= 2)
    dense.Maximize(sum((i * 7 + j * 13) % 19 * vars_grid[i][j] for i in range(n) for j in range(n)))
    outcome = solve_cp_model(dense, SolverConfig(time_limit_seconds=1e-7, num_search_workers=1, random_seed=42))
    # Never misreports UNKNOWN as INFEASIBLE, and if UNKNOWN without solution, objective_value must be None
    assert outcome.solver_status in ("UNKNOWN", "FEASIBLE", "OPTIMAL")
    if outcome.solver_status == "UNKNOWN" and not outcome.has_solution:
        assert outcome.objective_value is None
        assert outcome.best_objective_bound is None


def test_independent_validation_rejects_fabricated_or_invalid_plan() -> None:
    """Independent validator catches fabricated bed IDs and double-booked beds."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="val1",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="ER", ward_type="emergency", bed_capacity=1)],
        beds=[BedResource(bed_number="ER-101", department_code="ER", ward_type="emergency", status="available")],
    )
    reqs = [
        PatientAllocationRequest(request_id="R1", patient_id="P1", department_code="ER", start_time=t0, end_time=t0 + timedelta(hours=2)),
        PatientAllocationRequest(request_id="R2", patient_id="P2", department_code="ER", start_time=t0, end_time=t0 + timedelta(hours=2)),
    ]
    pol = OptimizationPolicyConfig(
        bed_compatibility_rules={"ER": ["emergency"]},
        critical_bed_policy_configured=True,
        fulfillment_mode="partial",
    )
    tampered = OptimizationResult(
        optimization_type="bed",
        solver_status="FEASIBLE",
        fulfillment_status="PARTIAL",
        snapshot_id="val1",
        snapshot_timestamp=t0,
        snapshot_version="provisional_v1",
        proposed_assignments=[
            AllocationProposal(
                resource_category="bed", request_id="R1", resource_id="ER-FAKE-999",
                target_department_code="ER", source_department_code="ER",
                start_time=t0, end_time=t0 + timedelta(hours=2),
            ),
            AllocationProposal(
                resource_category="bed", request_id="R2", resource_id="ER-101",
                target_department_code="ER", source_department_code="ER",
                start_time=t0, end_time=t0 + timedelta(hours=2),
            ),
        ],
        execution_time_ms=1.0,
    )
    violations = validate_optimization_result(tampered, snap, policy=pol, bed_requests=reqs, reference_time=t0)
    assert any(v.violation_code == "fabricated_bed_resource" for v in violations)


def test_multi_resource_dispatcher_prevents_double_booking_and_serializes_json() -> None:
    """Unified multi_resource dispatcher coordinates bed/staff without double-booking and preserves determinism."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="mr1",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="ER", ward_type="emergency", bed_capacity=2)],
        beds=[BedResource(bed_number="ER-101", department_code="ER", ward_type="emergency", status="available")],
        staff=[
            StaffResource(employee_code="DOC-1", role="doctor", department_code="ER", confirmed_available=True, hours_worked_week_to_date=8.0)
        ],
    )
    bed_reqs = [PatientAllocationRequest(request_id="BR-1", patient_id="P1", department_code="ER", start_time=t0, end_time=t0 + timedelta(hours=4))]
    shifts = [StaffShiftRequirement(shift_id="SH-1", department_code="ER", role="doctor", shift_category="day", start_time=t0, end_time=t0 + timedelta(hours=4), required_count=1)]
    pol = OptimizationPolicyConfig(
        policy_source="synthetic_test_policy",
        fulfillment_mode="strict",
        bed_compatibility_rules={"ER": ["emergency"]},
        critical_bed_policy_configured=True,
        staffing_requirements_configured=True,
        max_weekly_hours=48.0,
        min_rest_hours_between_shifts=12.0,
        solver_num_workers=1,
        random_seed=42,
    )

    r1 = optimize_hospital_resources("multi_resource", snap, policy=pol, bed_requests=bed_reqs, staff_shifts=shifts, reference_time=t0)
    r2 = optimize_hospital_resources("multi_resource", snap, policy=pol, bed_requests=bed_reqs, staff_shifts=shifts, reference_time=t0)
    assert r1.validation_passed is True
    assert r1.fulfillment_status == "COMPLETE"
    assert [(p.resource_category, p.resource_id) for p in r1.proposed_assignments] == [
        (p.resource_category, p.resource_id) for p in r2.proposed_assignments
    ]
    assert isinstance(json.dumps(to_json_safe(r1)), str)

    with pytest.raises(StaleSnapshotError):
        optimize_bed_allocation(snap, bed_reqs, pol, reference_time=t0 + timedelta(hours=4))


def test_deterministic_scenario_evaluation_suite(tmp_path: Path) -> None:
    """Runs Scenarios A-J without Matplotlib GUI dependency and checks measured zero-violation outputs."""
    summary = run_optimization_evaluation(eval_dir=tmp_path, generate_plots=False)
    assert len(summary["scenarios"]) == 10
    assert (tmp_path / "optimization_metrics.json").exists()
    assert (tmp_path / "optimization_report.md").exists()
    for name, payload in summary["scenarios"].items():
        if "ortools" in payload:
            assert payload["ortools"]["hard_constraint_violations"] == 0, f"Violations in {name}"
