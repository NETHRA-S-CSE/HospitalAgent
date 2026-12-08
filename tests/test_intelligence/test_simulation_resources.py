"""Resource safety tests: beds, staff hours/rest/absences, equipment, bundles, inventory (STEP 11)."""

from datetime import datetime, timedelta, timezone

from intelligence.optimization.schemas import (
    BedResource,
    DepartmentInfo,
    EquipmentResource,
    OperationalResourceSnapshot,
    StaffResource,
)
from intelligence.simulation.digital_twin import run_hospital_simulation
from intelligence.simulation.hospital_environment import state_from_caller_snapshot
from intelligence.simulation.resource_manager import build_simulation_policy
from intelligence.simulation.schemas import (
    ExogenousEquipmentEvent,
    ExogenousEventTrace,
    ExogenousInventoryEvent,
    ExogenousPatientArrival,
    ExogenousStaffEvent,
    InventorySkuState,
    ScenarioConfig,
    SimulationConfig,
)


def _t0() -> datetime:
    return datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)


def test_staff_working_hours_historical_56h_protection_and_absences() -> None:
    """Staff at 56h historical excess get 0 hours; confirmed absence blocks admission until return."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="st_sim",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="ER", ward_type="emergency", bed_capacity=2)],
        beds=[
            BedResource(bed_number="ER-1", department_code="ER", ward_type="emergency", status="available", is_critical=True),
            BedResource(bed_number="ER-2", department_code="ER", ward_type="emergency", status="available", is_critical=True),
        ],
        staff=[
            StaffResource(
                employee_code="DOC-56", role="doctor", department_code="ER",
                confirmed_available=True, qualifications=["acls"], hours_worked_week_to_date=56.0,
            ),
            StaffResource(
                employee_code="DOC-OK", role="doctor", department_code="ER",
                confirmed_available=True, qualifications=["acls"], hours_worked_week_to_date=20.0,
            ),
            StaffResource(
                employee_code="NUR-OK", role="nurse", department_code="ER",
                confirmed_available=True, qualifications=["acls"], hours_worked_week_to_date=20.0,
            ),
        ],
    )
    # DOC-OK is absent during [0, 60); returns at t=60 -> arrival at t=10 waits until t=60!
    trace = ExogenousEventTrace(
        scenario_name="staff_abs_test",
        random_seed=42,
        start_timestamp=t0,
        duration_hours=4.0,
        staff_events=[
            ExogenousStaffEvent(
                event_id="ABS-1", employee_code="DOC-OK", department_code="ER",
                start_minute=0.0, end_minute=60.0, reason="sick_leave",
            )
        ],
        arrivals=[
            ExogenousPatientArrival(
                request_id="EMG-1", patient_id="PAT-1", department_code="ER",
                arrival_minute=10.0, priority_level="critical", external_priority_weight=10,
                is_emergency=True, is_emergency_bundle=True, requires_bed=True, requires_critical_bed=True,
                required_ward_types=["emergency"], required_staff_roles={"doctor": 1, "nurse": 1},
                required_qualifications=["acls"], planned_los_mins=60.0,
            )
        ],
    )
    scen = ScenarioConfig(scenario_id="ST-ABS", scenario_name="staff_abs_test", description="test", duration_hours=4.0)
    res = run_hospital_simulation(
        SimulationConfig(scenario_name="staff_abs_test", duration_hours=4.0, allocation_strategy="optimized", start_timestamp=t0),
        scen,
        initial_snapshot=snap,
        exogenous_trace=trace,
        policy=build_simulation_policy(),
    )
    assert res.metrics.staff_historical_violations_detected == 1
    assert res.metrics.staff_working_hour_violations_proposed == 0
    assert res.metrics.admitted_patients == 1
    # DOC-56 was never used; arrival at 10 waited until DOC-OK returned at 60 -> exact 50m wait!
    assert res.metrics.mean_admitted_waiting_time_mins == 50.0


def test_equipment_failure_repair_and_atomic_emergency_bundle() -> None:
    """Failed ventilator prevents orphan bed/staff commitment; repairs and admits bundle atomically."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="eq_sim",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="ICU", ward_type="icu", bed_capacity=1)],
        beds=[BedResource(bed_number="ICU-1", department_code="ICU", ward_type="icu", status="available", is_critical=True)],
        staff=[
            StaffResource(employee_code="DOC-I1", role="doctor", department_code="ICU", confirmed_available=True, hours_worked_week_to_date=10.0),
            StaffResource(employee_code="NUR-I1", role="nurse", department_code="ICU", confirmed_available=True, hours_worked_week_to_date=10.0),
        ],
        equipment=[
            EquipmentResource(asset_tag="VENT-1", equipment_type="ventilator", department_code="ICU", is_portable=True, status="available"),
        ],
    )
    trace = ExogenousEventTrace(
        scenario_name="eq_fail_atom",
        random_seed=42,
        start_timestamp=t0,
        duration_hours=4.0,
        equipment_events=[
            ExogenousEquipmentEvent(
                event_id="EQF-1", asset_tag="VENT-1", equipment_type="ventilator", department_code="ICU",
                failure_minute=0.0, repair_duration_mins=90.0,
            )
        ],
        arrivals=[
            ExogenousPatientArrival(
                request_id="EMG-ICU", patient_id="PAT-I1", department_code="ICU",
                arrival_minute=15.0, priority_level="critical", external_priority_weight=10,
                is_emergency=True, is_emergency_bundle=True, requires_bed=True, requires_critical_bed=True,
                required_ward_types=["icu"], required_staff_roles={"doctor": 1, "nurse": 1},
                required_equipment_types={"ventilator": 1}, planned_los_mins=60.0,
            )
        ],
    )
    scen = ScenarioConfig(scenario_id="EQ-ATOM", scenario_name="eq_fail_atom", description="atom", duration_hours=4.0)
    res = run_hospital_simulation(
        SimulationConfig(scenario_name="eq_fail_atom", duration_hours=4.0, allocation_strategy="optimized", start_timestamp=t0),
        scen,
        initial_snapshot=snap,
        exogenous_trace=trace,
        policy=build_simulation_policy(),
    )
    assert res.metrics.equipment_failures_count == 1
    assert res.metrics.equipment_total_downtime_mins == 90.0
    assert res.metrics.admitted_patients == 1
    # Arrived at 15, ventilator repaired at 90 -> wait = 75.0 mins!
    assert res.metrics.mean_admitted_waiting_time_mins == 75.0
    assert res.metrics.hard_constraint_violations == 0


def test_inventory_conservation_stockout_and_confirmed_replenishment() -> None:
    """Enforces stock conservation, non-negative stock, uncovered consumption, and confirmed replenishment."""
    t0 = _t0()
    snap = OperationalResourceSnapshot(
        snapshot_id="inv_sim",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="ER", ward_type="emergency", bed_capacity=10)],
        beds=[
            BedResource(bed_number=f"ER-{i}", department_code="ER", ward_type="emergency", status="occupied")
            for i in range(1, 11)
        ],
    )
    # Minimal inventory: SUP-SYR-003 has high burn rate (0.45/bed/day -> ~0.2/hr for 10 beds; set multiplier=10 -> 2/hr!)
    inv_map = {
        "SUP-SYR-003": InventorySkuState(
            sku="SUP-SYR-003", name="Syringes", category="consumables", unit="units",
            opening_stock=3, current_stock=3, reorder_threshold=5,
        )
    }
    init_state, _ = state_from_caller_snapshot(snap, inventory_by_sku=inv_map)
    trace = ExogenousEventTrace(
        scenario_name="inv_test",
        random_seed=42,
        start_timestamp=t0,
        duration_hours=5.0,
        inventory_events=[
            ExogenousInventoryEvent(
                event_id="REP-1", sku="SUP-SYR-003", unit="units", arrival_minute=150.0, quantity=10
            )
        ],
    )
    scen = ScenarioConfig(
        scenario_id="INV-T", scenario_name="inv_test", description="inv", duration_hours=5.0,
        inventory_consumption_multiplier=10.0,
    )
    res = run_hospital_simulation(
        SimulationConfig(scenario_name="inv_test", duration_hours=5.0, allocation_strategy="rule_based", start_timestamp=t0),
        scen,
        initial_state=init_state,
        exogenous_trace=trace,
        policy=build_simulation_policy(),
    )
    sku_m = res.resource_metrics["inventory_by_sku"]["SUP-SYR-003"]
    assert sku_m["stock_conservation_verified"] is True
    assert sku_m["opening_stock"] == 3
    assert sku_m["replenished_quantity"] == 10
    assert sku_m["closing_stock"] >= 0
    assert sku_m["stockout_events"] >= 1
    assert sku_m["uncovered_consumption"] > 0
