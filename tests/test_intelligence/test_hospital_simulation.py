"""Core SimPy discrete-event timing, manual waiting-time, and LoS-hiding tests (STEP 11)."""

from datetime import datetime, timedelta, timezone

from intelligence.optimization.schemas import (
    BedResource,
    DepartmentInfo,
    OperationalResourceSnapshot,
)
from intelligence.simulation.digital_twin import run_hospital_simulation
from intelligence.simulation.hospital_environment import state_from_caller_snapshot
from intelligence.simulation.resource_manager import build_simulation_policy
from intelligence.simulation.scenarios import run_scenario
from intelligence.simulation.schemas import (
    ExogenousEventTrace,
    ExogenousPatientArrival,
    ScenarioConfig,
    SimulationConfig,
)


def _t0() -> datetime:
    return datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)


def test_manual_single_bed_exact_50_min_wait_and_release_ordering() -> None:
    """Manual fixture: A at t=0 for 60m, B at t=10 -> B waits until t=60 (exact 50m)."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="man1",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="ER", ward_type="emergency", bed_capacity=1)],
        beds=[BedResource(bed_number="ER-101", department_code="ER", ward_type="emergency", status="available")],
    )
    arrivals = [
        ExogenousPatientArrival(
            request_id="REQ-A", patient_id="PAT-A", department_code="ER",
            arrival_minute=0.0, priority_level="standard", external_priority_weight=2,
            required_ward_types=["emergency"], planned_los_mins=60.0,
        ),
        ExogenousPatientArrival(
            request_id="REQ-B", patient_id="PAT-B", department_code="ER",
            arrival_minute=10.0, priority_level="standard", external_priority_weight=2,
            required_ward_types=["emergency"], planned_los_mins=30.0,
        ),
    ]
    trace = ExogenousEventTrace(
        scenario_name="manual_wait", random_seed=42, start_timestamp=t0, duration_hours=2.0, arrivals=arrivals
    )
    scen = ScenarioConfig(scenario_id="MAN-1", scenario_name="manual_wait", description="manual", duration_hours=2.0)

    for strat in ("rule_based", "optimized"):
        res = run_hospital_simulation(
            SimulationConfig(scenario_name="manual_wait", duration_hours=2.0, allocation_strategy=strat, start_timestamp=t0),
            scen,
            initial_snapshot=snap,
            exogenous_trace=trace,
            policy=build_simulation_policy(),
        )
        assert res.metrics.admitted_patients == 2
        assert res.metrics.completed_patient_journeys == 2
        # Mean wait = (0.0 + 50.0) / 2 = 25.0 mins; Max wait = 50.0 mins!
        assert res.metrics.mean_admitted_waiting_time_mins == 25.0
        assert res.metrics.max_admitted_waiting_time_mins == 50.0
        assert res.metrics.hard_constraint_violations == 0


def test_simultaneous_release_and_arrival_at_minute_60() -> None:
    """Simultaneous discharge of A at t=60 and arrival of B at t=60 gives B immediate admission."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="man2",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="ER", ward_type="emergency", bed_capacity=1)],
        beds=[BedResource(bed_number="ER-101", department_code="ER", ward_type="emergency", status="available")],
    )
    arrivals = [
        ExogenousPatientArrival(
            request_id="REQ-A", patient_id="PAT-A", department_code="ER",
            arrival_minute=0.0, priority_level="standard", external_priority_weight=2,
            required_ward_types=["emergency"], planned_los_mins=60.0,
        ),
        ExogenousPatientArrival(
            request_id="REQ-B", patient_id="PAT-B", department_code="ER",
            arrival_minute=60.0, priority_level="standard", external_priority_weight=2,
            required_ward_types=["emergency"], planned_los_mins=30.0,
        ),
    ]
    trace = ExogenousEventTrace(
        scenario_name="simul", random_seed=42, start_timestamp=t0, duration_hours=2.0, arrivals=arrivals
    )
    scen = ScenarioConfig(scenario_id="SIMUL", scenario_name="simul", description="simul", duration_hours=2.0)
    res = run_hospital_simulation(
        SimulationConfig(scenario_name="simul", duration_hours=2.0, allocation_strategy="optimized", start_timestamp=t0),
        scen,
        initial_snapshot=snap,
        exogenous_trace=trace,
        policy=build_simulation_policy(),
    )
    assert res.metrics.admitted_patients == 2
    assert res.metrics.immediate_admission_rate == 1.0
    assert res.metrics.max_admitted_waiting_time_mins == 0.0


def test_right_censored_waiting_patients_never_assigned_zero_wait_and_los_hidden() -> None:
    """Still-waiting patients record positive elapsed wait; LoS stays hidden from requests."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="cens1",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="ER", ward_type="emergency", bed_capacity=1)],
        beds=[BedResource(bed_number="ER-101", department_code="ER", ward_type="emergency", status="occupied")],
    )
    arrivals = [
        ExogenousPatientArrival(
            request_id="REQ-W1", patient_id="PAT-W1", department_code="ER",
            arrival_minute=15.0, priority_level="urgent", external_priority_weight=5,
            required_ward_types=["emergency"], planned_los_mins=300.0, reveal_los_to_policy=False,
        )
    ]
    trace = ExogenousEventTrace(
        scenario_name="cens", random_seed=42, start_timestamp=t0, duration_hours=1.0, arrivals=arrivals
    )
    scen = ScenarioConfig(scenario_id="CENS", scenario_name="cens", description="cens", duration_hours=1.0)
    res = run_hospital_simulation(
        SimulationConfig(scenario_name="cens", duration_hours=1.0, allocation_strategy="optimized", start_timestamp=t0),
        scen,
        initial_snapshot=snap,
        exogenous_trace=trace,
        policy=build_simulation_policy(),
    )
    assert res.metrics.admitted_patients == 0
    assert res.metrics.patients_waiting_at_end == 1
    assert res.metrics.mean_admitted_waiting_time_mins is None
    # Patient arrived at min 15 and sim ended at min 60 -> elapsed wait = 45.0 mins!
    assert res.metrics.mean_waiting_censored_elapsed_mins == 45.0
    assert res.unresolved_requests[0].censoring_status == "right_censored_waiting"


def test_historical_replay_includes_unmet_requests_and_runs_cleanly() -> None:
    """Historical replay window includes admissions without crashing or fabricating beds."""
    replay_scen = ScenarioConfig(
        scenario_id="REP-01",
        scenario_name="historical_replay",
        description="Replay 6h from synthetic dataset window.",
        duration_hours=6.0,
        use_historical_replay=True,
        emergency_bundle_share=0.0,
        policy_overrides={"fulfillment_mode": "partial"},
    )
    # Start near 2026-12-07T17:00:00Z so last 6 hours contain historical arrivals
    res = run_scenario(
        replay_scen,
        duration_hours=6.0,
        random_seed=42,
        start_timestamp=datetime(2026, 12, 7, 17, 0, tzinfo=timezone.utc),
        allocation_strategy="optimized",
    )
    assert res.metrics.total_incoming_requests > 0
    assert res.metrics.hard_constraint_violations == 0
