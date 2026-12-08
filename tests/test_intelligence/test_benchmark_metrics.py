"""Pytest suite for evaluation metrics, zero-denominator handling, and queue conservation (STEP 12)."""

from datetime import datetime, timezone
import json
from pathlib import Path

from intelligence.evaluation.benchmark_config import BenchmarkConfig, sanitize_json_numbers, write_strict_json
from intelligence.evaluation.optimization_benchmark import audit_lexicographic_objective_scaling
from intelligence.evaluation.statistical_analysis import (
    compute_event_classification_metrics,
    compute_mae,
    compute_percentage_point_change,
    compute_r2,
    compute_relative_increase_pct,
    compute_relative_reduction_pct,
    compute_rmse,
    compute_wape,
)
from intelligence.optimization.schemas import BedResource, DepartmentInfo, OperationalResourceSnapshot
from intelligence.simulation.digital_twin import run_hospital_simulation
from intelligence.simulation.resource_manager import build_simulation_policy
from intelligence.simulation.schemas import (
    ExogenousEventTrace,
    ExogenousPatientArrival,
    ScenarioConfig,
    SimulationConfig,
)


def test_exact_error_metrics_and_zero_denominator_safety() -> None:
    """Verifies MAE, RMSE, WAPE, R², classification rates, and null safety on zero denominators."""
    assert compute_mae([2.0, 4.0], [1.0, 7.0]) == 2.0
    assert compute_rmse([2.0, 4.0], [1.0, 5.0]) == 1.0
    assert compute_wape([10.0, 10.0], [12.0, 8.0]) == 0.2
    assert compute_wape([0.0, 0.0], [1.0, 0.0]) is None
    assert compute_r2([1.0, 1.0], [1.0, 2.0]) is None
    assert compute_r2([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 1.0

    clf_zero = compute_event_classification_metrics([0, 0, 0], [0, 0, 0])
    assert clf_zero["precision"] is None
    assert clf_zero["recall"] is None
    assert clf_zero["false_negative_rate"] is None

    clf = compute_event_classification_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert clf["precision"] == 0.5
    assert clf["recall"] == 0.5
    assert clf["f1"] == 0.5
    assert clf["false_negative_rate"] == 0.5


def test_percentage_point_and_relative_improvement_math_including_negative() -> None:
    """Verifies positive and negative percentage-point and relative improvements + null on 0 baseline."""
    assert compute_percentage_point_change(0.50, 0.65, is_fraction=True) == 15.0
    assert compute_percentage_point_change(0.60, 0.55, is_fraction=True) == -5.0
    assert compute_relative_reduction_pct(100.0, 75.0) == 25.0
    assert compute_relative_reduction_pct(50.0, 75.0) == -50.0
    assert compute_relative_reduction_pct(0.0, 10.0) is None
    assert compute_relative_increase_pct(40.0, 50.0) == 25.0
    assert compute_relative_increase_pct(0.0, 5.0) is None


def test_restricted_waiting_time_and_queue_time_conservation() -> None:
    """All-arrival restricted wait total matches time-weighted queue integral across [0, T]."""
    t0 = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    snap = OperationalResourceSnapshot(
        snapshot_id="qcons",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="ER", ward_type="emergency", bed_capacity=1)],
        beds=[BedResource(bed_number="ER-1", department_code="ER", ward_type="emergency", status="available")],
    )
    # P1: [0, 60) -> wait=0. P2 (higher weight=5): arrives 10, admitted 60 for 120m -> wait=50.
    # P3 (weight=2): arrives 40, still waiting at 120 -> restricted wait=80.
    # Total accumulated wait = 0 + 50 + 80 = 130.0 mins; Restricted mean = 130/3 = 43.333 mins.
    arrivals = [
        ExogenousPatientArrival(request_id="Q1", patient_id="P1", department_code="ER", arrival_minute=0.0, priority_level="standard", external_priority_weight=2, required_ward_types=["emergency"], planned_los_mins=60.0),
        ExogenousPatientArrival(request_id="Q2", patient_id="P2", department_code="ER", arrival_minute=10.0, priority_level="urgent", external_priority_weight=5, required_ward_types=["emergency"], planned_los_mins=120.0),
        ExogenousPatientArrival(request_id="Q3", patient_id="P3", department_code="ER", arrival_minute=40.0, priority_level="standard", external_priority_weight=2, required_ward_types=["emergency"], planned_los_mins=30.0),
    ]
    trace = ExogenousEventTrace(scenario_name="qcons", random_seed=42, start_timestamp=t0, duration_hours=2.0, arrivals=arrivals)
    scen = ScenarioConfig(scenario_id="QC", scenario_name="qcons", description="qcons", duration_hours=2.0)
    res = run_hospital_simulation(
        SimulationConfig(scenario_name="qcons", duration_hours=2.0, allocation_strategy="optimized", start_timestamp=t0),
        scen,
        initial_snapshot=snap,
        exogenous_trace=trace,
        policy=build_simulation_policy(),
    )
    assert res.metrics.total_accumulated_waiting_mins == 130.0
    assert res.metrics.mean_all_arrival_restricted_waiting_time_mins == 43.333
    queue_integral = res.metrics.time_weighted_avg_queue_length * 120.0
    assert abs(res.metrics.total_accumulated_waiting_mins - queue_integral) < 0.05


def test_strict_json_sanitization_and_lexicographic_audit(tmp_path: Path) -> None:
    """Sanitizes NaN/Inf cleanly and verifies lexicographic audit reproduces findings deterministically."""
    raw = {"valid": 1.5, "nan_v": float("nan"), "inf_v": float("inf")}
    cleaned = sanitize_json_numbers(raw)
    assert cleaned == {"valid": 1.5, "nan_v": None, "inf_v": None}
    out_p = tmp_path / "strict.json"
    write_strict_json(out_p, raw)
    assert json.loads(out_p.read_text(encoding="utf-8"))["nan_v"] is None

    lex = audit_lexicographic_objective_scaling()
    assert lex["guarantee_holds_unbounded_waits"] is True
    assert lex["extreme_wait_test_fulfilled"] == 1
    assert isinstance(BenchmarkConfig().main_seeds, tuple)
