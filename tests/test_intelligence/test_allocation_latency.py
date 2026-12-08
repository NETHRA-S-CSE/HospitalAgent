"""Regression tests for Defect D: uniform E2E latency measurement & snapshot immutability (STEP 13)."""

from datetime import datetime, timedelta, timezone

from intelligence.evaluation.simulation_benchmark import measure_allocation_latency_breakdown
from intelligence.optimization.bed_optimizer import optimize_bed_allocation
from intelligence.optimization.resource_optimizer import (
    optimize_hospital_resources,
    run_rule_based_baseline,
)
from intelligence.optimization.schemas import (
    BedResource,
    DepartmentInfo,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    PatientAllocationRequest,
)
from intelligence.simulation.digital_twin import run_hospital_simulation
from intelligence.simulation.hospital_environment import build_initial_hospital_state, load_raw_simulation_tables
from intelligence.simulation.resource_manager import build_simulation_policy
from intelligence.simulation.scenario_config import get_scenario_config
from intelligence.simulation.schemas import SimulationConfig


def test_consistent_e2e_latency_breakdown_and_snapshot_immutability() -> None:
    """Both greedy baseline and CP-SAT report symmetric E2E timings without mutating caller snapshot."""
    tables, _ = load_raw_simulation_tables()
    base_state, _ = build_initial_hospital_state(tables=tables)
    assert base_state.snapshot is not None
    snap = base_state.snapshot
    snap_before_dump = snap.model_dump()
    t0 = base_state.timestamp
    policy = build_simulation_policy(seed=42)

    reqs = [
        PatientAllocationRequest(
            request_id=f"LAT-{i + 1:02d}",
            patient_id=f"PAT-LAT-{i + 1:02d}",
            department_code=("ER", "MED", "ICU", "SURG", "PED")[i % 5],
            priority_level="urgent" if i % 2 == 0 else "standard",
            external_priority_weight=5 if i % 2 == 0 else 2,
            waiting_time_mins=float(i * 3),
            start_time=t0,
            end_time=t0 + timedelta(hours=4),
        )
        for i in range(10)
    ]

    rule_res = run_rule_based_baseline("bed", snap, policy=policy, bed_requests=reqs, reference_time=t0)
    # Caller snapshot strictly unmutated after greedy baseline!
    assert snap.model_dump() == snap_before_dump

    opt_bed = optimize_bed_allocation(snap, reqs, policy, reference_time=t0)
    opt_all = optimize_hospital_resources("bed", snap, policy=policy, bed_requests=reqs, reference_time=t0)

    for res in (rule_res, opt_bed, opt_all):
        assert res.execution_time_ms > 0.0
        bd = res.domain_details.get("latency_breakdown_ms", {})
        assert "end_to_end_decision_ms" in bd
        assert "validation_ms" in bd
        assert bd["end_to_end_decision_ms"] >= bd.get("solver_only_ms", 0.0) - 0.05

    assert "solver_only_ms" in opt_bed.domain_details["latency_breakdown_ms"]
    assert "model_build_ms" in opt_bed.domain_details["latency_breakdown_ms"]
    assert "greedy_only_ms" in rule_res.domain_details["latency_breakdown_ms"]
    assert "snapshot_prep_ms" in rule_res.domain_details["latency_breakdown_ms"]


def test_simulation_exposes_e2e_and_solver_only_latency_metrics_and_audit() -> None:
    """Simulation metrics expose consistent E2E latency distribution alongside solver-only mean."""
    scen = get_scenario_config("normal_operations", duration_hours=4.0)
    res = run_hospital_simulation(
        SimulationConfig(scenario_name="normal_operations", duration_hours=4.0, allocation_strategy="optimized", random_seed=42),
        scen,
    )
    m = res.metrics
    assert m.mean_allocation_latency_ms > 0.0
    assert m.median_allocation_latency_ms > 0.0
    assert m.p95_allocation_latency_ms >= m.median_allocation_latency_ms
    assert m.mean_solver_only_latency_ms > 0.0
    assert "total_e2e_decision_ms" in m.latency_breakdown_ms

    audit = measure_allocation_latency_breakdown(repeats=2, seed=42)
    assert "rule_based" in audit["breakdown_by_strategy"]
    assert "optimized" in audit["breakdown_by_strategy"]
    assert audit["breakdown_by_strategy"]["optimized"]["end_to_end_decision_mean_ms"] > 0.0
