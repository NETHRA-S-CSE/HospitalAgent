"""Metrics verification: time-weighted utilization, queue integrals, JSON/CSV exports (STEP 11)."""

from datetime import datetime, timezone
import json
from pathlib import Path

from intelligence.optimization.schemas import BedResource, DepartmentInfo, OperationalResourceSnapshot
from intelligence.optimization.solver_utils import to_json_safe
from intelligence.simulation.digital_twin import run_hospital_simulation
from intelligence.simulation.resource_manager import build_simulation_policy
from intelligence.simulation.schemas import (
    ExogenousEventTrace,
    ExogenousPatientArrival,
    ScenarioConfig,
    SimulationConfig,
)


def test_exact_time_weighted_utilization_and_queue_length_and_exports(tmp_path: Path) -> None:
    """Verify time-weighted bed utilization and queue length math + event CSV/JSON export."""
    t0 = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    # 2 beds: ER-1 occupied for full 120m (1 patient at t=0 for 60m on ER-1 -> 50% of 1 bed * 2 beds = 25%!)
    # Better: 1 bed occupied during [0, 60) out of [0, 120) -> time-weighted bed util = 50.0% exact!
    # Also Patient B arrives at t=30 and stays queued [30, 60) -> queue len 1 for 30m out of 120m -> avg queue = 0.25!
    snap = OperationalResourceSnapshot(
        snapshot_id="met1",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="ER", ward_type="emergency", bed_capacity=1)],
        beds=[BedResource(bed_number="ER-1", department_code="ER", ward_type="emergency", status="available")],
    )
    trace = ExogenousEventTrace(
        scenario_name="exact_metrics",
        random_seed=42,
        start_timestamp=t0,
        duration_hours=2.0,
        arrivals=[
            ExogenousPatientArrival(
                request_id="R1", patient_id="P1", department_code="ER",
                arrival_minute=0.0, priority_level="standard", external_priority_weight=2,
                required_ward_types=["emergency"], planned_los_mins=60.0,
            ),
            ExogenousPatientArrival(
                request_id="R2", patient_id="P2", department_code="ER",
                arrival_minute=30.0, priority_level="standard", external_priority_weight=2,
                required_ward_types=["emergency"], planned_los_mins=15.0,
            ),
        ],
    )
    scen = ScenarioConfig(scenario_id="MET-1", scenario_name="exact_metrics", description="exact", duration_hours=2.0)
    csv_path = tmp_path / "events.csv"
    json_path = tmp_path / "events.json"

    res = run_hospital_simulation(
        SimulationConfig(scenario_name="exact_metrics", duration_hours=2.0, allocation_strategy="optimized", start_timestamp=t0),
        scen,
        initial_snapshot=snap,
        exogenous_trace=trace,
        policy=build_simulation_policy(),
        event_log_csv_path=csv_path,
        event_log_json_path=json_path,
    )
    # Total occupied bed-minutes = 60 + 15 = 75 out of 120 -> 75/120 * 100 = 62.5% exact!
    assert res.metrics.time_weighted_bed_utilization_pct == 62.5
    # Queue area = 1 patient * 30 mins / 120 mins = 0.25 exact!
    assert res.metrics.time_weighted_avg_queue_length == 0.25
    assert res.metrics.max_queue_length == 1
    assert csv_path.exists()
    assert json_path.exists()
    assert isinstance(json.dumps(to_json_safe(res)), str)
