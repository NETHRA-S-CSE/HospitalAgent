"""Deterministic scenario evaluation and rule-based baseline comparison for STEP 10.

Runs OR-Tools CP-SAT and the fair greedy rule-based baseline across Scenarios A-J,
collects measured latency, fulfillment, resource utilization, transfers, workload
distribution, and independent constraint-validation counts, and saves:
- ``intelligence/evaluation/optimization_metrics.json``
- ``intelligence/evaluation/optimization_report.md``
- ``intelligence/evaluation/plots/optimization_*.png``

Usage:
    python -m intelligence.evaluation.optimization_evaluation
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from intelligence.evaluation.bed_forecast_evaluation import DEFAULT_EVAL_DIR
from intelligence.optimization.bed_optimizer import optimize_bed_allocation
from intelligence.optimization.emergency_optimizer import optimize_emergency_resources
from intelligence.optimization.equipment_optimizer import optimize_equipment_allocation
from intelligence.optimization.resource_optimizer import (
    optimize_hospital_resources,
    run_rule_based_baseline,
)
from intelligence.optimization.schemas import (
    BedResource,
    DepartmentInfo,
    EmergencyResourceRequest,
    EquipmentRequest,
    EquipmentResource,
    MissingOptimizationPolicyError,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    OptimizationResult,
    PatientAllocationRequest,
    StaffResource,
    StaffShiftRequirement,
    StaleSnapshotError,
    TimeInterval,
)
from intelligence.optimization.solver_utils import to_json_safe
from intelligence.optimization.staff_optimizer import optimize_staff_allocation
from intelligence.optimization.validation import validate_optimization_result


DEFAULT_BED_RULES: dict[str, list[str]] = {
    "ER": ["emergency", "general"],
    "MED": ["general", "emergency"],
    "ICU": ["icu"],
    "SURG": ["surgical", "icu"],
    "PED": ["pediatric", "general"],
}


def _base_time() -> datetime:
    return datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)


def _standard_departments() -> list[DepartmentInfo]:
    return [
        DepartmentInfo(id=1, code="ER", name="Emergency", floor="Floor 1", ward_type="emergency", bed_capacity=10),
        DepartmentInfo(id=2, code="MED", name="General Medicine", floor="Floor 2", ward_type="general", bed_capacity=10),
        DepartmentInfo(id=3, code="ICU", name="ICU", floor="Floor 3", ward_type="icu", bed_capacity=8),
        DepartmentInfo(id=4, code="SURG", name="Surgery", floor="Floor 4", ward_type="surgical", bed_capacity=8),
        DepartmentInfo(id=5, code="PED", name="Pediatrics", floor="Floor 2", ward_type="pediatric", bed_capacity=8),
    ]


def _default_policy(*, fulfillment_mode: str = "partial", emergency: bool = True) -> OptimizationPolicyConfig:
    return OptimizationPolicyConfig(
        policy_version="synthetic_eval_policy_v0.1",
        policy_source="synthetic_test_policy",
        fulfillment_mode=fulfillment_mode,  # type: ignore[arg-type]
        bed_compatibility_rules=DEFAULT_BED_RULES,
        critical_bed_policy_configured=True,
        allow_cross_department_bed_transfer=True,
        min_reserve_beds_by_dept={"ICU": 1},
        staffing_requirements_configured=True,
        max_weekly_hours=48.0,
        min_rest_hours_between_shifts=12.0,
        allow_staff_cross_dept_reassignment=True,
        equipment_policy_configured=True,
        allow_equipment_transfers=True,
        max_transfer_time_mins=30,
        emergency_policy_configured=emergency,
        solver_time_limit_seconds=5.0,
        solver_num_workers=1,
        random_seed=42,
    )


def _extract_kpis(
    res: OptimizationResult,
    snapshot: OperationalResourceSnapshot,
    *,
    requested_units: int,
    fulfilled_units: int,
) -> dict[str, Any]:
    total_beds = len(snapshot.beds)
    bed_props = [p for p in res.proposed_assignments if p.resource_category == "bed"]
    occupied_beds = sum(1 for b in snapshot.beds if b.status in ("occupied", "reserved"))
    bed_util_pct = round(((occupied_beds + len(bed_props)) / total_beds) * 100.0, 2) if total_beds else 0.0

    total_eq = len(snapshot.equipment)
    eq_props = [p for p in res.proposed_assignments if p.resource_category == "equipment"]
    in_use_eq = sum(1 for e in snapshot.equipment if e.status in ("in_use", "reserved"))
    eq_util_pct = round(((in_use_eq + len(eq_props)) / total_eq) * 100.0, 2) if total_eq else 0.0

    staff_props = [p for p in res.proposed_assignments if p.resource_category == "staff"]
    staff_hours = []
    add_by_emp: dict[str, float] = {}
    for p in staff_props:
        add_by_emp[p.resource_id] = add_by_emp.get(p.resource_id, 0.0) + (p.end_time - p.start_time).total_seconds() / 3600.0
    for st in snapshot.staff:
        staff_hours.append(st.hours_worked_week_to_date + st.committed_hours_outside_horizon + add_by_emp.get(st.employee_code, 0.0))

    return {
        "solver_engine": res.solver_engine,
        "solver_status": res.solver_status,
        "fulfillment_status": res.fulfillment_status,
        "total_eligible_requests": requested_units,
        "fulfilled_requests": fulfilled_units,
        "unfulfilled_requests": max(0, requested_units - fulfilled_units),
        "fulfillment_rate": round(fulfilled_units / requested_units, 4) if requested_units else 1.0,
        "bed_utilization_pct": bed_util_pct,
        "staff_coverage_count": len(staff_props),
        "staff_workload_distribution": {
            "min_hours": round(min(staff_hours), 2) if staff_hours else 0.0,
            "mean_hours": round(sum(staff_hours) / len(staff_hours), 2) if staff_hours else 0.0,
            "max_hours": round(max(staff_hours), 2) if staff_hours else 0.0,
        },
        "equipment_utilization_pct": eq_util_pct,
        "proposed_transfers": sum(1 for p in res.proposed_assignments if p.is_transfer),
        "execution_time_ms": res.execution_time_ms,
        "hard_constraint_violations": len(res.constraint_violations),
        "historical_violations_detected": len(res.existing_historical_violations),
        "validation_passed": res.validation_passed,
        "objective_value": res.objective_value,
        "best_objective_bound": res.best_objective_bound,
        "optimality_gap": res.optimality_gap,
    }


def _build_scenario_a(t0: datetime) -> tuple[OperationalResourceSnapshot, dict[str, Any], OptimizationPolicyConfig]:
    """Scenario A: Normal hospital operations (beds, staff, equipment sufficient)."""
    snap = OperationalResourceSnapshot(
        snapshot_id="scen-A",
        snapshot_timestamp=t0,
        departments=_standard_departments(),
        beds=[
            BedResource(bed_number="ER-101", department_code="ER", ward_type="emergency", status="available"),
            BedResource(bed_number="ER-102", department_code="ER", ward_type="emergency", status="available"),
            BedResource(bed_number="MED-201", department_code="MED", ward_type="general", status="available"),
            BedResource(bed_number="ICU-301", department_code="ICU", ward_type="icu", status="available", is_critical=True),
        ],
        staff=[
            StaffResource(
                employee_code="DOC-A1", role="doctor", department_code="ER", home_shift="day",
                confirmed_available=True, qualifications=["acls", "emergency_medicine"],
                hours_worked_week_to_date=24.0,
            ),
            StaffResource(
                employee_code="NUR-A1", role="nurse", department_code="ER", home_shift="day",
                confirmed_available=True, qualifications=["triage", "acls"],
                hours_worked_week_to_date=24.0,
            ),
        ],
        equipment=[
            EquipmentResource(asset_tag="EQ-MON-A1", equipment_type="patient_monitor", department_code="ER", status="available"),
            EquipmentResource(asset_tag="EQ-INF-A1", equipment_type="infusion_pump", department_code="MED", status="available"),
        ],
    )
    bed_reqs = [
        PatientAllocationRequest(
            request_id="BR-A1", patient_id="PAT-A1", department_code="ER",
            priority_level="urgent", start_time=t0, end_time=t0 + timedelta(hours=6), waiting_time_mins=12.0,
        ),
        PatientAllocationRequest(
            request_id="BR-A2", patient_id="PAT-A2", department_code="MED",
            priority_level="standard", start_time=t0, end_time=t0 + timedelta(hours=8), waiting_time_mins=18.0,
        ),
    ]
    shifts = [
        StaffShiftRequirement(
            shift_id="SH-A1", department_code="ER", role="doctor", shift_category="day",
            start_time=t0, end_time=t0 + timedelta(hours=8), required_count=1, required_qualifications=["acls"],
        ),
        StaffShiftRequirement(
            shift_id="SH-A2", department_code="ER", role="nurse", shift_category="day",
            start_time=t0, end_time=t0 + timedelta(hours=8), required_count=1, required_qualifications=["triage"],
        ),
    ]
    eq_reqs = [
        EquipmentRequest(
            request_id="ER-A1", department_code="ER", equipment_type="patient_monitor",
            start_time=t0, end_time=t0 + timedelta(hours=6), required_quantity=1,
        )
    ]
    return snap, {"bed_requests": bed_reqs, "staff_shifts": shifts, "equipment_requests": eq_reqs}, _default_policy()


def _build_scenario_b(t0: datetime) -> tuple[OperationalResourceSnapshot, list[PatientAllocationRequest], OptimizationPolicyConfig]:
    """Scenario B: Bed shortage with transfer & priority competition."""
    snap = OperationalResourceSnapshot(
        snapshot_id="scen-B",
        snapshot_timestamp=t0,
        departments=_standard_departments(),
        beds=[
            BedResource(bed_number="ER-101", department_code="ER", ward_type="emergency", status="occupied"),
            BedResource(bed_number="ER-102", department_code="ER", ward_type="emergency", status="available"),
            BedResource(bed_number="MED-201", department_code="MED", ward_type="general", status="available"),
            BedResource(bed_number="ICU-301", department_code="ICU", ward_type="icu", status="maintenance", is_critical=True),
            BedResource(bed_number="ICU-302", department_code="ICU", ward_type="icu", status="available", is_critical=True),
        ],
    )
    # 5 requests compete for 3 available beds (MED-201 fits ER/MED; ER-102 fits ER/MED; ICU-302 fits ICU only)
    reqs = [
        PatientAllocationRequest(
            request_id="BR-B1", patient_id="PAT-B1", department_code="ER", priority_level="scheduled",
            start_time=t0, end_time=t0 + timedelta(hours=6), waiting_time_mins=5.0,
        ),
        PatientAllocationRequest(
            request_id="BR-B2", patient_id="PAT-B2", department_code="ER", priority_level="critical",
            start_time=t0, end_time=t0 + timedelta(hours=6), waiting_time_mins=25.0,
        ),
        PatientAllocationRequest(
            request_id="BR-B3", patient_id="PAT-B3", department_code="MED", priority_level="urgent",
            start_time=t0, end_time=t0 + timedelta(hours=8), waiting_time_mins=15.0,
        ),
        PatientAllocationRequest(
            request_id="BR-B4", patient_id="PAT-B4", department_code="ICU", requires_critical=True, priority_level="critical",
            start_time=t0, end_time=t0 + timedelta(hours=12), waiting_time_mins=30.0,
        ),
        PatientAllocationRequest(
            request_id="BR-B5", patient_id="PAT-B5", department_code="ICU", requires_critical=True, priority_level="urgent",
            start_time=t0, end_time=t0 + timedelta(hours=12), waiting_time_mins=10.0,
        ),
    ]
    pol = _default_policy(fulfillment_mode="partial")
    pol.baseline_ordering_policy = "fifo_arrival_order"  # tests conflict when arrival order != weighted optimization
    return snap, reqs, pol


def _build_scenario_c(t0: datetime) -> tuple[OperationalResourceSnapshot, list[StaffShiftRequirement], OptimizationPolicyConfig]:
    """Scenario C: Staff shortage (insufficient confirmed qualified staff)."""
    snap = OperationalResourceSnapshot(
        snapshot_id="scen-C",
        snapshot_timestamp=t0,
        departments=_standard_departments(),
        staff=[
            StaffResource(
                employee_code="DOC-C1", role="doctor", department_code="ER", home_shift="day",
                confirmed_available=True, qualifications=["acls", "trauma"], hours_worked_week_to_date=16.0,
            ),
            StaffResource(
                employee_code="DOC-C2", role="doctor", department_code="MED", home_shift="day",
                confirmed_available=False, availability_status="off_duty", qualifications=["internal_medicine"],
                hours_worked_week_to_date=16.0,
            ),
            StaffResource(
                employee_code="NUR-C1", role="nurse", department_code="ICU", home_shift="night",
                confirmed_available=True, is_on_leave_or_absent=True, availability_status="on_leave",
                qualifications=["icu_care"], hours_worked_week_to_date=0.0,
            ),
        ],
    )
    shifts = [
        StaffShiftRequirement(
            shift_id="SH-C1", department_code="ER", role="doctor", shift_category="day",
            start_time=t0, end_time=t0 + timedelta(hours=8), required_count=2, required_qualifications=["acls"],
        ),
        StaffShiftRequirement(
            shift_id="SH-C2", department_code="ICU", role="nurse", shift_category="night",
            start_time=t0 + timedelta(hours=14), end_time=t0 + timedelta(hours=22), required_count=1, required_qualifications=["icu_care"],
        ),
    ]
    return snap, shifts, _default_policy(fulfillment_mode="partial")


def _build_scenario_d(t0: datetime) -> tuple[OperationalResourceSnapshot, list[StaffShiftRequirement], OptimizationPolicyConfig]:
    """Scenario D: Working-hour constraints (historical 56h excess vs 48h cap + balance)."""
    snap = OperationalResourceSnapshot(
        snapshot_id="scen-D",
        snapshot_timestamp=t0,
        departments=_standard_departments(),
        staff=[
            StaffResource(
                employee_code="NUR-D-OVER56", role="nurse", department_code="ER", home_shift="day",
                confirmed_available=True, qualifications=["triage"],
                hours_worked_week_to_date=56.0,  # Already > 48h synthetic cap
            ),
            StaffResource(
                employee_code="NUR-D-AT40", role="nurse", department_code="ER", home_shift="day",
                confirmed_available=True, qualifications=["triage"],
                hours_worked_week_to_date=40.0,  # Can take max 1 x 8h shift -> 48h
            ),
            StaffResource(
                employee_code="NUR-D-AT24", role="nurse", department_code="MED", home_shift="day",
                confirmed_available=True, qualifications=["triage"],
                hours_worked_week_to_date=24.0,  # Can take multiple shifts cleanly
            ),
        ],
    )
    shifts = [
        StaffShiftRequirement(
            shift_id="SH-D1", department_code="ER", role="nurse", shift_category="day",
            start_time=t0, end_time=t0 + timedelta(hours=8), required_count=1, required_qualifications=["triage"],
        ),
        StaffShiftRequirement(
            shift_id="SH-D2", department_code="ER", role="nurse", shift_category="night",
            start_time=t0 + timedelta(hours=20), end_time=t0 + timedelta(hours=28), required_count=1, required_qualifications=["triage"],
        ),
    ]
    return snap, shifts, _default_policy(fulfillment_mode="partial")


def _build_scenario_e(t0: datetime) -> tuple[OperationalResourceSnapshot, list[EquipmentRequest], OptimizationPolicyConfig]:
    """Scenario E: Equipment maintenance, active patient use, and non-portable restriction."""
    snap = OperationalResourceSnapshot(
        snapshot_id="scen-E",
        snapshot_timestamp=t0,
        departments=_standard_departments(),
        equipment=[
            EquipmentResource(asset_tag="EQ-VENT-E1", equipment_type="ventilator", department_code="ICU", is_portable=True, status="maintenance"),
            EquipmentResource(asset_tag="EQ-VENT-E2", equipment_type="ventilator", department_code="ER", is_portable=False, status="available"),
            EquipmentResource(asset_tag="EQ-VENT-E3", equipment_type="ventilator", department_code="SURG", is_portable=True, status="available", transfer_setup_mins=15),
            EquipmentResource(asset_tag="EQ-VENT-E4", equipment_type="ventilator", department_code="ICU", is_portable=True, status="in_use", utilization_pct=35.0, supporting_patient_id="PAT-ACTIVE-9"),
        ],
    )
    reqs = [
        EquipmentRequest(
            request_id="EQ-REQ-E1", department_code="ICU", equipment_type="ventilator",
            start_time=t0, end_time=t0 + timedelta(hours=6), required_quantity=1,
        ),
        EquipmentRequest(
            request_id="EQ-REQ-E2", department_code="ER", equipment_type="ventilator",
            start_time=t0, end_time=t0 + timedelta(hours=6), required_quantity=1,
        ),
    ]
    return snap, reqs, _default_policy(fulfillment_mode="partial")


def _build_scenario_f(t0: datetime) -> tuple[OperationalResourceSnapshot, list[EmergencyResourceRequest], OptimizationPolicyConfig]:
    """Scenario F: Simultaneous emergency surge bundles (priority + resource sharing)."""
    snap = OperationalResourceSnapshot(
        snapshot_id="scen-F",
        snapshot_timestamp=t0,
        departments=_standard_departments(),
        beds=[
            BedResource(bed_number="ICU-F1", department_code="ICU", ward_type="icu", status="available", is_critical=True),
            BedResource(bed_number="ER-F1", department_code="ER", ward_type="emergency", status="available", is_critical=False),
            BedResource(bed_number="ER-F2", department_code="ER", ward_type="emergency", status="available", is_critical=True),
        ],
        staff=[
            StaffResource(employee_code="DOC-F1", role="doctor", department_code="ER", confirmed_available=True, qualifications=["acls"], hours_worked_week_to_date=16.0),
            StaffResource(employee_code="DOC-F2", role="doctor", department_code="ICU", confirmed_available=True, qualifications=["acls", "icu"], hours_worked_week_to_date=16.0),
            StaffResource(employee_code="NUR-F1", role="nurse", department_code="ER", confirmed_available=True, qualifications=["triage", "acls"], hours_worked_week_to_date=16.0),
            StaffResource(employee_code="NUR-F2", role="nurse", department_code="ICU", confirmed_available=True, qualifications=["icu", "acls"], hours_worked_week_to_date=16.0),
        ],
        equipment=[
            EquipmentResource(asset_tag="EQ-VENT-F1", equipment_type="ventilator", department_code="ER", is_portable=True, status="available"),
            EquipmentResource(asset_tag="EQ-VENT-F2", equipment_type="ventilator", department_code="ICU", is_portable=True, status="available"),
            EquipmentResource(asset_tag="EQ-MON-F1", equipment_type="patient_monitor", department_code="ER", is_portable=True, status="available"),
        ],
    )
    reqs = [
        # Lower-priority request that would waste a critical bed if greedy picks first
        EmergencyResourceRequest(
            request_id="EMG-F1", patient_id="PAT-F1", department_code="ER",
            priority_level="urgent", external_priority_weight=3,
            start_time=t0, end_time=t0 + timedelta(hours=4),
            requires_bed=True, requires_critical_bed=False,
            required_staff_roles={"doctor": 1, "nurse": 1}, required_qualifications=["acls"],
            required_equipment_types={"ventilator": 1}, allow_cross_dept_resources=True,
        ),
        EmergencyResourceRequest(
            request_id="EMG-F2", patient_id="PAT-F2", department_code="ER",
            priority_level="critical", external_priority_weight=10,
            start_time=t0, end_time=t0 + timedelta(hours=4),
            requires_bed=True, requires_critical_bed=True,
            required_staff_roles={"doctor": 1, "nurse": 1}, required_qualifications=["acls"],
            required_equipment_types={"ventilator": 1}, allow_cross_dept_resources=True,
        ),
        EmergencyResourceRequest(
            request_id="EMG-F3", patient_id="PAT-F3", department_code="ICU",
            priority_level="critical", external_priority_weight=10,
            start_time=t0, end_time=t0 + timedelta(hours=4),
            requires_bed=True, requires_critical_bed=True,
            required_staff_roles={"doctor": 1, "nurse": 1}, required_qualifications=["acls"],
            required_equipment_types={"ventilator": 1}, allow_cross_dept_resources=True,
        ),
    ]
    pol = _default_policy(fulfillment_mode="partial")
    pol.baseline_ordering_policy = "fifo_arrival_order"
    return snap, reqs, pol


def _build_scenario_g(t0: datetime) -> tuple[OperationalResourceSnapshot, list[EquipmentRequest], OptimizationPolicyConfig]:
    """Scenario G: Multiple departments competing for scarce portable ventilators."""
    snap = OperationalResourceSnapshot(
        snapshot_id="scen-G",
        snapshot_timestamp=t0,
        departments=_standard_departments(),
        equipment=[
            EquipmentResource(asset_tag="EQ-VENT-G1", equipment_type="ventilator", department_code="MED", is_portable=True, status="available", transfer_setup_mins=10),
            EquipmentResource(asset_tag="EQ-VENT-G2", equipment_type="ventilator", department_code="SURG", is_portable=True, status="available", transfer_setup_mins=20),
        ],
    )
    reqs = [
        EquipmentRequest(
            request_id="EQ-G1", department_code="PED", equipment_type="ventilator",
            start_time=t0, end_time=t0 + timedelta(hours=6), required_quantity=1, external_priority_weight=2,
        ),
        EquipmentRequest(
            request_id="EQ-G2", department_code="ER", equipment_type="ventilator",
            start_time=t0, end_time=t0 + timedelta(hours=6), required_quantity=1, external_priority_weight=8,
        ),
        EquipmentRequest(
            request_id="EQ-G3", department_code="ICU", equipment_type="ventilator",
            start_time=t0, end_time=t0 + timedelta(hours=6), required_quantity=1, external_priority_weight=10,
        ),
    ]
    pol = _default_policy(fulfillment_mode="partial")
    pol.baseline_ordering_policy = "fifo_arrival_order"
    return snap, reqs, pol


def run_optimization_evaluation(
    eval_dir: Path | None = None,
    *,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Execute OR-Tools CP-SAT vs rule-based baseline across Scenarios A-J."""
    out_dir = Path(eval_dir) if eval_dir is not None else DEFAULT_EVAL_DIR
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    if generate_plots:
        plots_dir.mkdir(parents=True, exist_ok=True)

    t0 = _base_time()
    scenario_records: dict[str, Any] = {}

    # Scenario A: Normal multi-resource
    snap_a, reqs_a, pol_a = _build_scenario_a(t0)
    or_a = optimize_hospital_resources("multi_resource", snap_a, policy=pol_a, **reqs_a, reference_time=t0)
    # Run baseline by component on the same working snapshot sequentially for Scenario A
    bl_bed = run_rule_based_baseline("bed", snap_a, policy=pol_a, bed_requests=reqs_a["bed_requests"], reference_time=t0)
    bl_staff = run_rule_based_baseline("staff", snap_a, policy=pol_a, staff_shifts=reqs_a["staff_shifts"], reference_time=t0)
    bl_eq = run_rule_based_baseline("equipment", snap_a, policy=pol_a, equipment_requests=reqs_a["equipment_requests"], reference_time=t0)
    total_a_reqs = 2 + 2 + 1
    scenario_records["Scenario_A_Normal_Operations"] = {
        "description": "Sufficient compatible beds, qualified staff, and equipment across departments.",
        "ortools": _extract_kpis(or_a, snap_a, requested_units=total_a_reqs, fulfilled_units=len(or_a.proposed_assignments)),
        "baseline": {
            "solver_status": "FEASIBLE",
            "fulfillment_status": "COMPLETE",
            "total_eligible_requests": total_a_reqs,
            "fulfilled_requests": len(bl_bed.proposed_assignments) + len(bl_staff.proposed_assignments) + len(bl_eq.proposed_assignments),
            "fulfillment_rate": round((len(bl_bed.proposed_assignments) + len(bl_staff.proposed_assignments) + len(bl_eq.proposed_assignments)) / total_a_reqs, 4),
            "execution_time_ms": round(bl_bed.execution_time_ms + bl_staff.execution_time_ms + bl_eq.execution_time_ms, 3),
            "hard_constraint_violations": len(bl_bed.constraint_violations) + len(bl_staff.constraint_violations) + len(bl_eq.constraint_violations),
            "proposed_transfers": bl_bed.resource_utilization["transfers_count"] + bl_staff.resource_utilization["transfers_count"] + bl_eq.resource_utilization["transfers_count"],
        },
    }

    # Scenario B: Bed shortage
    snap_b, reqs_b, pol_b = _build_scenario_b(t0)
    or_b = optimize_bed_allocation(snap_b, reqs_b, pol_b, reference_time=t0)
    bl_b = run_rule_based_baseline("bed", snap_b, policy=pol_b, bed_requests=reqs_b, reference_time=t0)
    scenario_records["Scenario_B_Bed_Shortage"] = {
        "description": "More eligible bed requests (5) than compatible available beds (3); FIFO baseline vs priority-weighted CP-SAT.",
        "ortools": _extract_kpis(or_b, snap_b, requested_units=len(reqs_b), fulfilled_units=len(or_b.proposed_assignments)),
        "baseline": _extract_kpis(bl_b, snap_b, requested_units=len(reqs_b), fulfilled_units=len(bl_b.proposed_assignments)),
    }

    # Scenario C: Staff shortage
    snap_c, reqs_c, pol_c = _build_scenario_c(t0)
    or_c = optimize_staff_allocation(snap_c, reqs_c, pol_c, reference_time=t0)
    bl_c = run_rule_based_baseline("staff", snap_c, policy=pol_c, staff_shifts=reqs_c, reference_time=t0)
    tot_c_slots = sum(s.required_count for s in reqs_c)
    scenario_records["Scenario_C_Staff_Shortage"] = {
        "description": "Confirmed available qualified staff fewer than required shift slots (unconfirmed off-duty & on-leave rejected).",
        "ortools": _extract_kpis(or_c, snap_c, requested_units=tot_c_slots, fulfilled_units=len(or_c.proposed_assignments)),
        "baseline": _extract_kpis(bl_c, snap_c, requested_units=tot_c_slots, fulfilled_units=len(bl_c.proposed_assignments)),
    }

    # Scenario D: Working-hour limits
    snap_d, reqs_d, pol_d = _build_scenario_d(t0)
    or_d = optimize_staff_allocation(snap_d, reqs_d, pol_d, reference_time=t0)
    bl_d = run_rule_based_baseline("staff", snap_d, policy=pol_d, staff_shifts=reqs_d, reference_time=t0)
    tot_d_slots = sum(s.required_count for s in reqs_d)
    scenario_records["Scenario_D_Working_Hour_Constraints"] = {
        "description": "56h already-worked nurse excluded from new shifts (historical violation logged); 40h & 24h nurses balanced under 48h cap and 12h rest.",
        "ortools": _extract_kpis(or_d, snap_d, requested_units=tot_d_slots, fulfilled_units=len(or_d.proposed_assignments)),
        "baseline": _extract_kpis(bl_d, snap_d, requested_units=tot_d_slots, fulfilled_units=len(bl_d.proposed_assignments)),
        "staff_hours_detail": or_d.domain_details["scheduled_hours_per_staff"],
    }

    # Scenario E: Equipment failure
    snap_e, reqs_e, pol_e = _build_scenario_e(t0)
    or_e = optimize_equipment_allocation(snap_e, reqs_e, pol_e, reference_time=t0)
    bl_e = run_rule_based_baseline("equipment", snap_e, policy=pol_e, equipment_requests=reqs_e, reference_time=t0)
    tot_e = sum(r.required_quantity for r in reqs_e)
    scenario_records["Scenario_E_Equipment_Failure"] = {
        "description": "Ventilators under maintenance/patient-support rejected; non-portable ER unit stays in ER; SURG portable transfers cleanly.",
        "ortools": _extract_kpis(or_e, snap_e, requested_units=tot_e, fulfilled_units=len(or_e.proposed_assignments)),
        "baseline": _extract_kpis(bl_e, snap_e, requested_units=tot_e, fulfilled_units=len(bl_e.proposed_assignments)),
    }

    # Scenario F: Emergency surge
    snap_f, reqs_f, pol_f = _build_scenario_f(t0)
    or_f = optimize_emergency_resources(snap_f, reqs_f, pol_f, reference_time=t0)
    bl_f = run_rule_based_baseline("emergency", snap_f, policy=pol_f, emergency_requests=reqs_f, reference_time=t0)
    or_f_full = len(or_f.domain_details["fully_fulfilled_request_ids"])
    bl_f_full = len(reqs_f) - len(bl_f.unallocated_requests)
    scenario_records["Scenario_F_Emergency_Surge"] = {
        "description": "3 simultaneous emergency bundles competing for 2 critical beds, doctors, nurses, and 2 ventilators; joint CP-SAT preserves critical bundles.",
        "ortools": _extract_kpis(or_f, snap_f, requested_units=len(reqs_f), fulfilled_units=or_f_full),
        "baseline": _extract_kpis(bl_f, snap_f, requested_units=len(reqs_f), fulfilled_units=bl_f_full),
    }

    # Scenario G: Conflicting scarce equipment requests
    snap_g, reqs_g, pol_g = _build_scenario_g(t0)
    or_g = optimize_equipment_allocation(snap_g, reqs_g, pol_g, reference_time=t0)
    bl_g = run_rule_based_baseline("equipment", snap_g, policy=pol_g, equipment_requests=reqs_g, reference_time=t0)
    scenario_records["Scenario_G_Conflicting_Resource_Requests"] = {
        "description": "3 departments request 2 scarce portable ventilators simultaneously; CP-SAT prioritizes highest external weights (ICU & ER).",
        "ortools": _extract_kpis(or_g, snap_g, requested_units=len(reqs_g), fulfilled_units=len(or_g.proposed_assignments)),
        "baseline": _extract_kpis(bl_g, snap_g, requested_units=len(reqs_g), fulfilled_units=len(bl_g.proposed_assignments)),
    }

    # Scenario H: Strict Infeasible hospital state
    pol_h = _default_policy(fulfillment_mode="strict")
    or_h = optimize_bed_allocation(snap_b, reqs_b, pol_h, reference_time=t0)
    bl_h = run_rule_based_baseline("bed", snap_b, policy=pol_h, bed_requests=reqs_b, reference_time=t0)
    scenario_records["Scenario_H_Infeasible_Strict_State"] = {
        "description": "Strict fulfillment mode with 5 requests and 3 compatible beds -> proven INFEASIBLE, 0 fabricated beds.",
        "ortools": _extract_kpis(or_h, snap_b, requested_units=len(reqs_b), fulfilled_units=len(or_h.proposed_assignments)),
        "baseline": _extract_kpis(bl_h, snap_b, requested_units=len(reqs_b), fulfilled_units=len(bl_h.proposed_assignments)),
    }

    # Scenario I: Missing policy
    missing_pol = OptimizationPolicyConfig(
        policy_version=None,
        policy_source="unconfigured",
        bed_compatibility_rules=None,
        critical_bed_policy_configured=False,
        staffing_requirements_configured=False,
    )
    missing_err = ""
    try:
        optimize_bed_allocation(snap_b, reqs_b, missing_pol, reference_time=t0)
    except MissingOptimizationPolicyError as exc:
        missing_err = str(exc)
    scenario_records["Scenario_I_Missing_Policy"] = {
        "description": "Unconfigured compatibility / staffing policies fail fast with MissingOptimizationPolicyError instead of inventing defaults.",
        "expected_error_raised": bool(missing_err),
        "error_type": "MissingOptimizationPolicyError",
        "error_message": missing_err,
    }

    # Scenario J: Stale snapshot & revalidation failure after live state change
    stale_err = ""
    try:
        optimize_bed_allocation(snap_a, reqs_a["bed_requests"], pol_a, reference_time=t0 + timedelta(hours=3))
    except StaleSnapshotError as exc:
        stale_err = str(exc)

    valid_plan = optimize_bed_allocation(snap_a, reqs_a["bed_requests"], pol_a, reference_time=t0)
    mutated_snap = snap_a.model_copy(deep=True)
    # Bed allocated in valid_plan becomes occupied in live hospital before execution
    assigned_bed_num = valid_plan.proposed_assignments[0].resource_id
    for b in mutated_snap.beds:
        if b.bed_number == assigned_bed_num:
            b.status = "occupied"
    reval_violations = validate_optimization_result(
        valid_plan,
        mutated_snap,
        policy=pol_a,
        bed_requests=reqs_a["bed_requests"],
        reference_time=t0,
    )
    scenario_records["Scenario_J_Stale_Snapshot_And_Revalidation"] = {
        "description": "Detects stale snapshot age and rejects previously valid plan when live bed status changes to occupied.",
        "stale_error_raised": bool(stale_err),
        "stale_error_message": stale_err,
        "revalidation_violations_detected": len(reval_violations),
        "revalidation_codes": [v.violation_code for v in reval_violations],
    }

    plot_paths: list[str] = []
    if generate_plots:
        plot_paths = _generate_evaluation_plots(scenario_records, plots_dir)

    summary = {
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "synthetic_only": True,
        "is_clinically_validated": False,
        "scenarios": scenario_records,
        "plot_paths": plot_paths,
    }

    (out_dir / "optimization_metrics.json").write_text(
        json.dumps(to_json_safe(summary), indent=2),
        encoding="utf-8",
    )
    _write_markdown_report(summary, out_dir / "optimization_report.md")
    return summary


def _generate_evaluation_plots(scenarios: dict[str, Any], plots_dir: Path) -> list[str]:
    comparable_keys = [
        "Scenario_A_Normal_Operations",
        "Scenario_B_Bed_Shortage",
        "Scenario_C_Staff_Shortage",
        "Scenario_D_Working_Hour_Constraints",
        "Scenario_E_Equipment_Failure",
        "Scenario_F_Emergency_Surge",
        "Scenario_G_Conflicting_Resource_Requests",
    ]
    short_labels = ["Scen A\nNormal", "Scen B\nBed Short", "Scen C\nStaff Short", "Scen D\nWork Hrs", "Scen E\nEquip Fail", "Scen F\nEmg Surge", "Scen G\nConflict"]

    or_rates = [scenarios[k]["ortools"]["fulfillment_rate"] * 100.0 for k in comparable_keys]
    bl_rates = [scenarios[k]["baseline"]["fulfillment_rate"] * 100.0 for k in comparable_keys]
    or_lat = [scenarios[k]["ortools"]["execution_time_ms"] for k in comparable_keys]
    bl_lat = [scenarios[k]["baseline"]["execution_time_ms"] for k in comparable_keys]
    or_obj = [scenarios[k]["ortools"].get("objective_value") or 0.0 for k in comparable_keys]

    x = np.arange(len(short_labels))
    width = 0.36
    saved: list[str] = []

    # 1. Fulfillment Comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, bl_rates, width, label="Rule-Based Baseline", color="#64748b")
    ax.bar(x + width / 2, or_rates, width, label="OR-Tools CP-SAT", color="#0f766e")
    ax.set_ylabel("Fulfillment Rate (%)")
    ax.set_title("Deterministic Scenario Fulfillment: OR-Tools CP-SAT vs Rule-Based Baseline")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.set_ylim(0, 112)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    p1 = plots_dir / "optimization_fulfillment_comparison.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Latency Comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, bl_lat, width, label="Rule-Based Baseline (ms)", color="#94a3b8")
    ax.bar(x + width / 2, or_lat, width, label="OR-Tools CP-SAT (ms)", color="#2563eb")
    ax.set_ylabel("Execution Time (ms)")
    ax.set_title("Allocation Latency Across Scenarios (Bounded CP-SAT vs Baseline)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    p2 = plots_dir / "optimization_latency_comparison.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Resource Utilization & Transfers
    bed_utils = [scenarios[k]["ortools"]["bed_utilization_pct"] for k in comparable_keys]
    eq_utils = [scenarios[k]["ortools"]["equipment_utilization_pct"] for k in comparable_keys]
    transfers = [scenarios[k]["ortools"]["proposed_transfers"] for k in comparable_keys]
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.bar(x - width / 2, bed_utils, width, label="Bed Utilization (%)", color="#0284c7")
    ax1.bar(x + width / 2, eq_utils, width, label="Equipment Utilization (%)", color="#7c3aed")
    ax1.set_ylabel("Utilization (%)")
    ax1.set_ylim(0, 110)
    ax2 = ax1.twinx()
    ax2.plot(x, transfers, color="#dc2626", marker="o", linewidth=2, label="Proposed Transfers")
    ax2.set_ylabel("Proposed Transfers (count)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels)
    ax1.set_title("OR-Tools Post-Allocation Bed & Equipment Utilization vs Transfers")
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    p3 = plots_dir / "optimization_resource_utilization.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Staff Weekly Hours in Scenario D
    staff_detail = scenarios["Scenario_D_Working_Hour_Constraints"]["staff_hours_detail"]
    emp_names = sorted(staff_detail.keys())
    prior_h = [staff_detail[e]["prior_committed_hours"] for e in emp_names]
    added_h = [staff_detail[e]["newly_assigned_hours"] for e in emp_names]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sx = np.arange(len(emp_names))
    ax.bar(sx, prior_h, label="Prior Worked/Committed Hours", color="#64748b")
    ax.bar(sx, added_h, bottom=prior_h, label="OR-Tools Newly Scheduled Hours", color="#0f766e")
    ax.axhline(48.0, color="#dc2626", linestyle="--", linewidth=1.8, label="Provisional Weekly Limit (48h)")
    ax.set_xticks(sx)
    ax.set_xticklabels(emp_names)
    ax.set_ylabel("Weekly Hours")
    ax.set_title("Scenario D: Staff Weekly Hours Enforcement (Historical Excess Protected)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    p4 = plots_dir / "optimization_staff_hours_distribution.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(str(p4))

    return saved


def _write_markdown_report(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Resource Allocation Optimization — Deterministic Scenario Evaluation Report",
        "",
        "> **Synthetic Prototype Disclaimer:** Evaluated strictly on deterministic synthetic hospital scenarios (`policy_source='synthetic_test_policy'`). Not clinically validated; all proposals require human approval and live backend revalidation.",
        "",
        "## 1. OR-Tools CP-SAT vs Rule-Based Baseline Summary",
        "",
        "| Scenario | Solver | Status / Fulfillment | Fulfilled / Eligible | Rate | Latency (ms) | Transfers | Hard Violations |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, data in summary["scenarios"].items():
        if "ortools" not in data:
            continue
        for label, row in (("OR-Tools CP-SAT", data["ortools"]), ("Rule Baseline", data["baseline"])):
            lines.append(
                f"| `{name}` | {label} | `{row['solver_status']}` / `{row['fulfillment_status']}` | "
                f"{row['fulfilled_requests']} / {row['total_eligible_requests']} | "
                f"{row['fulfillment_rate']:.2%} | {row['execution_time_ms']:.3f} | "
                f"{row['proposed_transfers']} | {row['hard_constraint_violations']} |"
            )

    scen_i = summary["scenarios"]["Scenario_I_Missing_Policy"]
    scen_j = summary["scenarios"]["Scenario_J_Stale_Snapshot_And_Revalidation"]
    lines.extend(
        [
            "",
            "## 2. Policy & Snapshot Safeguards (Scenarios I & J)",
            f"- **Scenario I (Missing Policy):** `expected_error_raised={scen_i['expected_error_raised']}` (`{scen_i['error_type']}`: {scen_i['error_message']})",
            f"- **Scenario J (Stale Snapshot & Live State Change):** `stale_error_raised={scen_j['stale_error_raised']}`, post-mutation independent revalidation violations=`{scen_j['revalidation_violations_detected']}` (`{scen_j['revalidation_codes']}`).",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run STEP 10 deterministic optimization scenarios.")
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    summary = run_optimization_evaluation(eval_dir=args.eval_dir, generate_plots=not args.no_plots)
    print(f"Optimization evaluation complete across {len(summary['scenarios'])} scenarios; plots={len(summary['plot_paths'])}")


if __name__ == "__main__":
    main()
