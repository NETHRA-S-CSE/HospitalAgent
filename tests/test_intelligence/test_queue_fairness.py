"""Regression tests for Defect A: cross-department queue fairness & no starvation (STEP 13)."""

from datetime import datetime, timedelta, timezone

from intelligence.optimization.schemas import (
    BedResource,
    DepartmentInfo,
    OperationalResourceSnapshot,
)
from intelligence.simulation.digital_twin import (
    run_hospital_simulation,
    select_department_fair_batch,
)
from intelligence.simulation.resource_manager import build_simulation_policy
from intelligence.simulation.schemas import (
    ExogenousEventTrace,
    ExogenousPatientArrival,
    PatientJourney,
    ScenarioConfig,
    SimulationConfig,
)


def _journey(
    req_id: str,
    dept: str,
    arrival_min: float,
    *,
    priority: str = "standard",
    is_emerg: bool = False,
) -> PatientJourney:
    return PatientJourney(
        patient_id=f"PAT-{req_id}",
        request_id=req_id,
        department_code=dept,
        priority_level=priority,  # type: ignore[arg-type]
        is_emergency=is_emerg,
        is_emergency_bundle=False,
        requires_bed=True,
        requires_critical_bed=(dept == "ICU"),
        arrival_minute=arrival_min,
        planned_los_mins=120.0,
        waiting_time_mins=0.0,
        status="waiting",
        censoring_status="right_censored_waiting",
    )


def test_select_department_fair_batch_prevents_hol_starvation_with_26_blocked_waiters() -> None:
    """When MED/ER have >25 blocked waiters, eligible SURG/PED arrivals still enter batch."""
    waiting: list[PatientJourney] = []
    # 30 early MED waiters (t=0..29) + 10 early ER waiters (t=5..14)
    for i in range(30):
        waiting.append(_journey(f"MED-{i + 1:02d}", "MED", float(i)))
    for i in range(10):
        waiting.append(_journey(f"ER-{i + 1:02d}", "ER", float(5 + i), is_emerg=(i == 0), priority=("urgent" if i == 0 else "standard")))
    # Late SURG & PED arrivals (t=50, t=55)
    waiting.append(_journey("SURG-01", "SURG", 50.0))
    waiting.append(_journey("PED-01", "PED", 55.0))

    batch = select_department_fair_batch(waiting, batch_limit=25)
    assert len(batch) == 25
    batch_ids = [j.request_id for j in batch]
    # Zero duplicates
    assert len(batch_ids) == len(set(batch_ids))
    # Every active department received Round-1 representation -> zero cross-dept starvation
    assert "MED-01" in batch_ids
    assert "ER-01" in batch_ids
    assert "SURG-01" in batch_ids
    assert "PED-01" in batch_ids
    # Within ER, emergency/urgent head ER-01 strictly precedes standard ER waiters
    er_order = [j.request_id for j in batch if j.department_code == "ER"]
    assert er_order[0] == "ER-01"
    # Within MED, strict FIFO order is preserved
    med_arrs = [j.arrival_minute for j in batch if j.department_code == "MED"]
    assert med_arrs == sorted(med_arrs)


def test_select_department_fair_batch_zero_drops_when_within_limit() -> None:
    """Queues <= batch_limit include 100% of items without duplicates."""
    waiting = [
        _journey("A", "MED", 10.0),
        _journey("B", "PED", 5.0, priority="critical", is_emerg=True),
        _journey("C", "SURG", 2.0),
    ]
    batch = select_department_fair_batch(waiting, batch_limit=25)
    assert {j.request_id for j in batch} == {"A", "B", "C"}
    # Emergency/critical ranked first cleanly
    assert batch[0].request_id == "B"


def test_simulation_admits_free_ped_and_surg_despite_30_blocked_med_waiters() -> None:
    """Full SimPy runs under rule_based and optimized admit free PED & SURG beds despite blocked MED queue."""
    t0 = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    base_snap = OperationalResourceSnapshot(
        snapshot_id="hol-fairness-sim",
        snapshot_timestamp=t0,
        departments=[
            DepartmentInfo(code="MED", ward_type="general", bed_capacity=1),
            DepartmentInfo(code="SURG", ward_type="surgical", bed_capacity=1),
            DepartmentInfo(code="PED", ward_type="pediatric", bed_capacity=1),
        ],
        beds=[
            BedResource(bed_number="MED-1", department_code="MED", ward_type="general", status="occupied", confirmed_available_from=t0 + timedelta(hours=12)),
            BedResource(bed_number="SURG-1", department_code="SURG", ward_type="surgical", status="available"),
            BedResource(bed_number="PED-1", department_code="PED", ward_type="pediatric", status="available"),
        ],
    )
    arrivals = [
        ExogenousPatientArrival(
            request_id=f"MED-BLK-{i + 1:02d}",
            patient_id=f"PM-{i + 1:02d}",
            department_code="MED",
            arrival_minute=float(i),
            priority_level="standard",
            external_priority_weight=2,
            required_ward_types=["general"],
            planned_los_mins=300.0,
        )
        for i in range(30)
    ]
    # Later arrivals at free SURG & PED departments at t=40 and t=45
    arrivals.extend(
        [
            ExogenousPatientArrival(
                request_id="SURG-FREE-01",
                patient_id="PS-01",
                department_code="SURG",
                arrival_minute=40.0,
                priority_level="standard",
                external_priority_weight=2,
                required_ward_types=["surgical"],
                planned_los_mins=120.0,
            ),
            ExogenousPatientArrival(
                request_id="PED-FREE-01",
                patient_id="PP-01",
                department_code="PED",
                arrival_minute=45.0,
                priority_level="standard",
                external_priority_weight=2,
                required_ward_types=["pediatric"],
                planned_los_mins=120.0,
            ),
        ]
    )
    trace = ExogenousEventTrace(
        scenario_name="hol_fairness_test",
        random_seed=42,
        start_timestamp=t0,
        duration_hours=2.0,
        arrivals=arrivals,
    )
    scen = ScenarioConfig(
        scenario_id="HOL-TEST",
        scenario_name="hol_fairness_test",
        description="Verify 30 blocked MED requests cannot starve available SURG/PED beds.",
        duration_hours=2.0,
    )
    pol = build_simulation_policy(seed=42)
    pol = pol.model_copy(update={"allow_cross_department_bed_transfer": False})

    for strat in ("rule_based", "optimized"):
        res = run_hospital_simulation(
            SimulationConfig(
                scenario_name="hol_fairness_test",
                duration_hours=2.0,
                allocation_strategy=strat,  # type: ignore[arg-type]
                start_timestamp=t0,
            ),
            scen,
            initial_snapshot=base_snap.model_copy(deep=True),
            exogenous_trace=trace.model_copy(deep=True),
            policy=pol,
        )
        assert res.metrics.hard_constraint_violations == 0
        assert res.metrics.admitted_patients == 2, f"{strat} failed to admit free SURG/PED beds"
        assert res.department_metrics["SURG"].admitted_patients == 1
        assert res.department_metrics["PED"].admitted_patients == 1
        assert res.department_metrics["MED"].admitted_patients == 0
        assert res.metrics.patients_waiting_at_end == 30
        unresolved_ids = [j.request_id for j in res.unresolved_requests]
        assert len(unresolved_ids) == len(set(unresolved_ids)) == 30
        assert sum(1 for j in res.unresolved_requests if j.allocation_attempts >= 1) >= 23
