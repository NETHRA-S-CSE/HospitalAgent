"""Public integration signature, JSON serialization, and no-fallback audit across all modules (STEP 13)."""

from datetime import datetime, timedelta, timezone
import json

import pandas as pd
import pytest

from intelligence.evaluation.optimization_benchmark import audit_lexicographic_objective_scaling
from intelligence.forecasting.admission_forecast import predict_admission_demand, predict_hospital_admission_demand
from intelligence.forecasting.bed_forecast import InvalidOperationalInputError, forecast_bed_demand, predict_bed_demand
from intelligence.forecasting.inventory_forecast import predict_hospital_inventory_demand, predict_inventory_demand
from intelligence.forecasting.preprocessing import load_raw_datasets
from intelligence.forecasting.staff_forecast import predict_staff_demand
from intelligence.optimization.bed_optimizer import optimize_bed_allocation
from intelligence.optimization.emergency_optimizer import optimize_emergency_resources
from intelligence.optimization.equipment_optimizer import optimize_equipment_allocation
from intelligence.optimization.resource_optimizer import optimize_hospital_resources, run_rule_based_baseline
from intelligence.optimization.schemas import (
    BedResource,
    DepartmentInfo,
    EmergencyResourceRequest,
    EquipmentRequest,
    EquipmentResource,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    PatientAllocationRequest,
    StaffResource,
    StaffShiftRequirement,
)
from intelligence.optimization.staff_optimizer import optimize_staff_allocation
from intelligence.optimization.validation import validate_optimization_result
from intelligence.simulation.digital_twin import run_hospital_simulation
from intelligence.simulation.resource_manager import build_simulation_policy
from intelligence.simulation.scenario_config import get_scenario_config, get_scenario_registry
from intelligence.simulation.scenarios import compare_allocation_strategies, run_scenario, run_what_if_analysis
from intelligence.simulation.schemas import SimulationConfig


def test_forecasting_rejects_omitted_live_inputs_and_serializes_strict_json() -> None:
    """All 4 forecasting inference interfaces fail cleanly without live inputs & infer JSON-safely with live data."""
    # 1. Verify NO synthetic fallback when live state/history omitted
    with pytest.raises(InvalidOperationalInputError):
        predict_bed_demand("ER", 6)
    with pytest.raises(InvalidOperationalInputError):
        predict_admission_demand("ER", 6)
    with pytest.raises(InvalidOperationalInputError):
        predict_staff_demand("ER", 8)
    with pytest.raises(InvalidOperationalInputError):
        predict_inventory_demand("SUP-GLV-001", "ER", 7)

    # 2. Smoke-test trained models from intelligence/trained_models/ with explicit caller history
    raw = load_raw_datasets()
    occ = raw["bed_occupancy_history"].copy()
    adm = raw["patient_admissions"].copy()
    adm["timestamp"] = adm["admission_timestamp"]
    adm["emg_int"] = adm["is_emergency"].astype(int)
    emg_agg = adm.groupby(["department_code", "timestamp"], as_index=False)["emg_int"].sum().rename(
        columns={"emg_int": "emergency_arrivals_count"}
    )
    occ_with_emg = occ.merge(emg_agg, on=["department_code", "timestamp"], how="left")
    occ_with_emg["emergency_arrivals_count"] = occ_with_emg["emergency_arrivals_count"].fillna(0).astype(int)

    er_occ = occ_with_emg[occ_with_emg["department_code"] == "ER"].copy()
    issue_ts = pd.to_datetime(er_occ["timestamp"], utc=True).max()
    last_row = er_occ.sort_values("timestamp").iloc[-1]
    bed_state = {
        "department_code": "ER",
        "total_capacity": int(last_row["total_capacity"]),
        "occupied_beds": int(last_row["occupied_beds"]),
        "available_beds": int(last_row["available_beds"]),
        "reserved_beds": int(last_row["reserved_beds"]),
        "maintenance_beds": int(last_row["maintenance_beds"]),
        "captured_at": issue_ts.isoformat(),
        "admissions_count": int(last_row["admissions_count"]),
        "discharges_count": int(last_row["discharges_count"]),
        "unmet_bed_demand": int(last_row["unmet_bed_demand"]),
        "surge_active": bool(last_row["surge_active"]),
    }

    bed_1 = predict_bed_demand("ER", 1, operational_state=bed_state, history_df=er_occ, issue_timestamp=issue_ts)
    bed_6 = forecast_bed_demand("ER", 6, operational_state=bed_state, history_df=er_occ, issue_timestamp=issue_ts)
    assert 0 <= bed_1["predicted_occupied_beds"] <= bed_state["total_capacity"]
    assert 0 <= bed_6["predicted_occupied_beds"] <= bed_state["total_capacity"]
    assert json.dumps(bed_1, allow_nan=False)

    adm_6 = predict_admission_demand("ER", 6, issue_timestamp=issue_ts, history_df=er_occ, operational_state=bed_state)
    adm_24 = predict_admission_demand("ER", 24, issue_timestamp=issue_ts, history_df=er_occ, operational_state=bed_state)
    hosp_adm = predict_hospital_admission_demand(6, issue_timestamp=issue_ts, history_df=occ_with_emg)
    assert adm_24["predicted_admissions"] >= adm_6["predicted_admissions"] >= 0
    assert hosp_adm["total_predicted_admissions"] >= 0
    assert json.dumps(hosp_adm, allow_nan=False)

    # Shift forecast expects issuance after latest completed shift
    shifts = raw["staff_shift_history"].copy()
    max_shift_end = pd.to_datetime(shifts["shift_end_utc"], utc=True).max()
    staff_res = predict_staff_demand(
        "ER",
        8,
        role="nurse",
        issue_timestamp=(max_shift_end + timedelta(hours=1)).isoformat(),
        shift_history_df=shifts,
        hourly_occupancy_df=occ_with_emg,
        operational_state={"scheduled_roster_count": 6},
    )
    assert 0 <= staff_res["predicted_available_staff"] <= 6
    assert staff_res["staffing_policy_status"] == "policy_not_configured"
    assert json.dumps(staff_res, allow_nan=False)

    # Inventory forecast
    cons = raw["inventory_consumption_history"].copy()
    max_inv_ts = pd.to_datetime(cons["date"], utc=True).max()
    inv_dept = predict_inventory_demand(
        "SUP-GLV-001",
        "ER",
        7,
        issue_timestamp=max_inv_ts.isoformat(),
        consumption_history_df=cons,
        occupancy_history_df=occ_with_emg,
        current_stock=500,
        reorder_threshold=100,
        unit="boxes",
    )
    inv_hosp = predict_hospital_inventory_demand(
        "SUP-GLV-001",
        7,
        issue_timestamp=max_inv_ts.isoformat(),
        consumption_history_df=cons,
        occupancy_history_df=occ_with_emg,
        current_hospital_stock=2000,
        reorder_threshold=300,
        unit="boxes",
    )
    assert inv_dept["predicted_consumption"] >= 0
    assert inv_hosp["total_predicted_consumption"] >= 0
    assert json.dumps(inv_hosp, allow_nan=False)


def test_optimization_and_simulation_public_interfaces_and_json_contract() -> None:
    """All optimization, validation, and simulation public functions execute & serialize strictly."""
    t0 = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    snap = OperationalResourceSnapshot(
        snapshot_id="iface-snap",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="ER", ward_type="emergency", bed_capacity=1)],
        beds=[BedResource(bed_number="ER-1", department_code="ER", ward_type="emergency", is_critical=True, status="available")],
        staff=[StaffResource(employee_code="DOC-1", department_code="ER", role="doctor", availability_status="available", max_weekly_hours=48.0)],
        equipment=[EquipmentResource(asset_tag="EQ-1", department_code="ER", equipment_type="Ventilator", status="available")],
    )
    pol = build_simulation_policy(seed=42)
    bed_req = PatientAllocationRequest(request_id="BR-1", patient_id="P1", department_code="ER", start_time=t0, end_time=t0 + timedelta(hours=2))
    shift_req = StaffShiftRequirement(shift_id="SR-1", department_code="ER", role="doctor", required_count=1, start_time=t0, end_time=t0 + timedelta(hours=4))
    eq_req = EquipmentRequest(request_id="ER-1", department_code="ER", equipment_type="Ventilator", start_time=t0, end_time=t0 + timedelta(hours=2))
    emg_req = EmergencyResourceRequest(request_id="EM-1", patient_id="P2", department_code="ER", priority_level="critical", external_priority_weight=10, requires_critical_bed=True, required_staff_roles={"doctor": 1}, required_equipment_types={"ventilator": 1}, start_time=t0, end_time=t0 + timedelta(hours=2))

    r_bed = optimize_bed_allocation(snap, [bed_req], pol, reference_time=t0)
    r_stf = optimize_staff_allocation(snap, [shift_req], pol, reference_time=t0)
    r_eq = optimize_equipment_allocation(snap, [eq_req], pol, reference_time=t0)
    r_emg = optimize_emergency_resources(snap, [emg_req], pol, reference_time=t0)
    r_all = optimize_hospital_resources("bed", snap, policy=pol, bed_requests=[bed_req], reference_time=t0)
    r_base = run_rule_based_baseline("bed", snap, policy=pol, bed_requests=[bed_req], reference_time=t0)
    assert validate_optimization_result(r_bed, snap, policy=pol, bed_requests=[bed_req], reference_time=t0) == []
    for r in (r_bed, r_stf, r_eq, r_emg, r_all, r_base):
        assert json.dumps(r.model_dump(mode="json"), allow_nan=False)

    reg = get_scenario_registry(duration_hours=2.0)
    assert len(reg) == 10
    scen = get_scenario_config("normal_operations", duration_hours=2.0)
    s1 = run_hospital_simulation(SimulationConfig(scenario_name="normal_operations", duration_hours=2.0, random_seed=42), scen)
    s2 = run_scenario("normal_operations", duration_hours=2.0, random_seed=42)
    comp = compare_allocation_strategies("normal_operations", duration_hours=2.0, random_seed=42)
    wif = run_what_if_analysis([scen], duration_hours=2.0, random_seed=42)
    assert json.dumps(s1.metrics.model_dump(mode="json"), allow_nan=False)
    assert json.dumps(s2.metrics.model_dump(mode="json"), allow_nan=False)
    assert json.dumps(comp.comparison_summary, allow_nan=False)
    assert len(wif["scenarios"]) == 1
    assert audit_lexicographic_objective_scaling()["guarantee_holds_unbounded_waits"] is True
