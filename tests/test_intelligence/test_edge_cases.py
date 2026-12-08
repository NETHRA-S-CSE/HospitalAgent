"""Edge-case stress tests: empty inputs, duplicates, NaN/Inf, stale snapshots, and queue conservation (STEP 13)."""

from datetime import datetime, timedelta, timezone
import math

from pydantic import ValidationError
import pytest

from intelligence.forecasting.bed_forecast import predict_bed_demand
from intelligence.optimization.bed_optimizer import optimize_bed_allocation
from intelligence.optimization.resource_optimizer import run_rule_based_baseline
from intelligence.optimization.schemas import (
    BedResource,
    DepartmentInfo,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    PatientAllocationRequest,
    StaleSnapshotError,
)
from intelligence.simulation.digital_twin import run_hospital_simulation
from intelligence.simulation.resource_manager import build_simulation_policy
from intelligence.simulation.scenario_config import get_scenario_config
from intelligence.simulation.schemas import (
    ExogenousEventTrace,
    ExogenousPatientArrival,
    ScenarioConfig,
    SimulationConfig,
)


def test_empty_queues_and_empty_resource_pools() -> None:
    """Empty requests -> OPTIMAL 0 assignments; empty pool + partial -> 0 assignments, 0 violations."""
    t0 = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    pol = build_simulation_policy(seed=42)
    snap_empty = OperationalResourceSnapshot(
        snapshot_id="empty-pool",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="MED", ward_type="general", bed_capacity=0)],
        beds=[],
    )
    r_zero_req = optimize_bed_allocation(snap_empty, [], pol, reference_time=t0)
    assert r_zero_req.solver_status == "OPTIMAL"
    assert r_zero_req.proposed_assignments == []

    req = PatientAllocationRequest(
        request_id="REQ-E1",
        patient_id="P-E1",
        department_code="MED",
        start_time=t0,
        end_time=t0 + timedelta(hours=2),
    )
    r_opt = optimize_bed_allocation(snap_empty, [req], pol, reference_time=t0)
    r_rule = run_rule_based_baseline("bed", snap_empty, policy=pol, bed_requests=[req], reference_time=t0)
    assert r_opt.proposed_assignments == []
    assert r_rule.proposed_assignments == []
    assert r_opt.constraint_violations == []


def test_duplicate_request_ids_stale_snapshot_and_nan_inf_rejection() -> None:
    """Duplicate request IDs, stale snapshot timestamps, and NaN/Inf numeric inputs are safely rejected."""
    t0 = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    pol = build_simulation_policy(seed=42)
    snap_fresh = OperationalResourceSnapshot(
        snapshot_id="dup-fresh",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="MED", ward_type="general", bed_capacity=1)],
        beds=[BedResource(bed_number="M-1", department_code="MED", ward_type="general", status="available")],
    )
    snap = OperationalResourceSnapshot(
        snapshot_id="dup-stale",
        snapshot_timestamp=t0 - timedelta(hours=4),  # Stale relative to t0
        departments=[DepartmentInfo(code="MED", ward_type="general", bed_capacity=1)],
        beds=[BedResource(bed_number="M-1", department_code="MED", ward_type="general", status="available")],
    )
    # Duplicate request IDs raise ValueError inside optimizer on valid fresh snapshot
    dup_reqs = [
        PatientAllocationRequest(request_id="DUP-1", patient_id="P1", department_code="MED", start_time=t0, end_time=t0 + timedelta(hours=2)),
        PatientAllocationRequest(request_id="DUP-1", patient_id="P2", department_code="MED", start_time=t0, end_time=t0 + timedelta(hours=2)),
    ]
    with pytest.raises(ValueError, match="Duplicate bed request_id"):
        optimize_bed_allocation(snap_fresh, dup_reqs, pol, reference_time=t0)

    # Stale snapshot raises StaleSnapshotError explicitly
    with pytest.raises(StaleSnapshotError):
        optimize_bed_allocation(snap, [dup_reqs[0]], pol, reference_time=t0)

    # NaN / Inf waiting_time_mins rejected at schema or model boundary
    with pytest.raises((ValidationError, ValueError)):
        PatientAllocationRequest(
            request_id="NAN-W",
            patient_id="P-NAN",
            department_code="MED",
            waiting_time_mins=float("nan"),
            start_time=t0,
            end_time=t0 + timedelta(hours=2),
        )
    with pytest.raises((ValidationError, ValueError)):
        PatientAllocationRequest(
            request_id="INF-W",
            patient_id="P-INF",
            department_code="MED",
            waiting_time_mins=float("inf"),
            start_time=t0,
            end_time=t0 + timedelta(hours=2),
        )


def test_simulation_zero_queue_conservation_error_under_subminute_arrivals() -> None:
    """Queue-time conservation error stays < 0.01 mins even with fractional sub-minute arrival & long stress run."""
    t0 = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    snap = OperationalResourceSnapshot(
        snapshot_id="submin-cons",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="MED", ward_type="general", bed_capacity=1)],
        beds=[BedResource(bed_number="M-1", department_code="MED", ward_type="general", status="available")],
    )
    # Fractional sub-minute arrivals + censored waiters at T=480 mins
    arrivals = [
        ExogenousPatientArrival(
            request_id=f"SUB-{i + 1:03d}",
            patient_id=f"P-{i + 1:03d}",
            department_code="MED",
            arrival_minute=round(i * 11.373, 4),
            priority_level="standard",
            external_priority_weight=2,
            required_ward_types=["general"],
            planned_los_mins=180.0,
        )
        for i in range(20)
    ]
    trace = ExogenousEventTrace(
        scenario_name="submin_cons",
        random_seed=42,
        start_timestamp=t0,
        duration_hours=8.0,
        arrivals=arrivals,
    )
    scen = ScenarioConfig(scenario_id="SUBCONS", scenario_name="submin_cons", description="submin_cons", duration_hours=8.0)
    res = run_hospital_simulation(
        SimulationConfig(scenario_name="submin_cons", duration_hours=8.0, allocation_strategy="optimized", start_timestamp=t0),
        scen,
        initial_snapshot=snap,
        exogenous_trace=trace,
        policy=build_simulation_policy(seed=42),
    )
    err = abs(res.metrics.total_accumulated_waiting_mins - res.metrics.queue_time_integral_mins)
    assert err < 0.01, f"Queue conservation error too large: {err}"
    # Also check avg_queue_length * T agrees tightly too (< 0.01 min at 6 decimal places!)
    approx_err = abs(res.metrics.total_accumulated_waiting_mins - res.metrics.time_weighted_avg_queue_length * 480.0)
    assert approx_err < 0.01

    # Also check congested 24h bed_shortage full scenario conservation
    full_scen = get_scenario_config("bed_shortage", duration_hours=24.0)
    full_res = run_hospital_simulation(
        SimulationConfig(scenario_name="bed_shortage", duration_hours=24.0, allocation_strategy="optimized", random_seed=42),
        full_scen,
    )
    full_err = abs(full_res.metrics.total_accumulated_waiting_mins - full_res.metrics.queue_time_integral_mins)
    assert full_err < 0.01
    full_approx_err = abs(full_res.metrics.total_accumulated_waiting_mins - full_res.metrics.time_weighted_avg_queue_length * 1440.0)
    assert full_approx_err < 0.01
