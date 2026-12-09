"""Shared synthetic fixture builders for STEP 14 runnable integration examples.

These helpers assemble caller-supplied DataFrames, operational dictionaries, and
OperationalResourceSnapshot objects strictly from local synthetic data so every example
executes reproducibly without connecting to live PostgreSQL or calling external LLMs.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from intelligence.forecasting.preprocessing import load_raw_datasets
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
from intelligence.simulation.resource_manager import build_simulation_policy

REPO_ROOT = Path(__file__).resolve().parents[3]
SAMPLE_OUTPUT_DIR = Path(__file__).resolve().parent / "sample_outputs"


def build_caller_forecast_inputs() -> dict[str, Any]:
    """Assemble explicit caller history DataFrames and operational states from synthetic data."""
    raw = load_raw_datasets()
    occ = raw["bed_occupancy_history"].copy()
    adm = raw["patient_admissions"].copy()
    adm["timestamp"] = adm["admission_timestamp"]
    adm["emg_int"] = adm["is_emergency"].astype(int)
    emg_agg = (
        adm.groupby(["department_code", "timestamp"], as_index=False)["emg_int"]
        .sum()
        .rename(columns={"emg_int": "emergency_arrivals_count"})
    )
    occ_with_emg = occ.merge(emg_agg, on=["department_code", "timestamp"], how="left")
    occ_with_emg["emergency_arrivals_count"] = occ_with_emg["emergency_arrivals_count"].fillna(0).astype(int)

    er_occ = occ_with_emg[occ_with_emg["department_code"] == "ER"].copy()
    issue_ts = pd.to_datetime(er_occ["timestamp"], utc=True).max()
    last_er = er_occ.sort_values("timestamp").iloc[-1]

    er_bed_state = {
        "department_code": "ER",
        "total_capacity": int(last_er["total_capacity"]),
        "occupied_beds": int(last_er["occupied_beds"]),
        "available_beds": int(last_er["available_beds"]),
        "reserved_beds": int(last_er["reserved_beds"]),
        "maintenance_beds": int(last_er["maintenance_beds"]),
        "captured_at": issue_ts.isoformat(),
        "admissions_count": int(last_er["admissions_count"]),
        "discharges_count": int(last_er["discharges_count"]),
        "unmet_bed_demand": int(last_er["unmet_bed_demand"]),
        "surge_active": bool(last_er["surge_active"]),
    }

    shifts_df = raw["staff_shift_history"].copy()
    staff_issue_ts = (pd.to_datetime(shifts_df["shift_end_utc"], utc=True).max() + timedelta(hours=1)).isoformat()

    cons_df = raw["inventory_consumption_history"].copy()
    inv_issue_ts = pd.to_datetime(cons_df["date"], utc=True).max().isoformat()

    return {
        "issue_ts": issue_ts.isoformat(),
        "er_occ": er_occ,
        "occ_with_emg": occ_with_emg,
        "er_bed_state": er_bed_state,
        "shifts_df": shifts_df,
        "staff_issue_ts": staff_issue_ts,
        "cons_df": cons_df,
        "inv_issue_ts": inv_issue_ts,
    }


def build_sample_optimization_bundle() -> tuple[
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    list[PatientAllocationRequest],
    list[StaffShiftRequirement],
    list[EquipmentRequest],
    list[EmergencyResourceRequest],
    datetime,
]:
    """Construct a deterministic synthetic snapshot, policy, and domain request lists."""
    t0 = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    snapshot = OperationalResourceSnapshot(
        snapshot_id="example-snap-001",
        snapshot_timestamp=t0,
        departments=[
            DepartmentInfo(code="ER", ward_type="emergency", bed_capacity=2),
            DepartmentInfo(code="MED", ward_type="general", bed_capacity=2),
            DepartmentInfo(code="ICU", ward_type="icu", bed_capacity=1),
        ],
        beds=[
            BedResource(bed_number="ER-101", department_code="ER", ward_type="emergency", is_critical=True, status="available"),
            BedResource(bed_number="ER-102", department_code="ER", ward_type="emergency", is_critical=False, status="occupied"),
            BedResource(bed_number="MED-201", department_code="MED", ward_type="general", is_critical=False, status="available"),
            BedResource(bed_number="MED-202", department_code="MED", ward_type="general", is_critical=False, status="available"),
            BedResource(bed_number="ICU-301", department_code="ICU", ward_type="icu", is_critical=True, status="available"),
        ],
        staff=[
            StaffResource(
                employee_code="DOC-ER-01",
                full_name="Synthetic ER Physician 1",
                role="doctor",
                department_code="ER",
                home_shift="day",
                availability_status="available",
                confirmed_available=True,
                qualifications=["acls", "emergency_medicine"],
                hours_worked_week_to_date=24.0,
                max_weekly_hours=48.0,
            ),
            StaffResource(
                employee_code="NUR-ER-01",
                full_name="Synthetic ER Nurse 1",
                role="nurse",
                department_code="ER",
                home_shift="day",
                availability_status="available",
                confirmed_available=True,
                qualifications=["triage", "acls"],
                hours_worked_week_to_date=30.0,
                max_weekly_hours=48.0,
            ),
            StaffResource(
                employee_code="NUR-MED-01",
                full_name="Synthetic MED Nurse 1",
                role="nurse",
                department_code="MED",
                home_shift="day",
                availability_status="available",
                confirmed_available=True,
                qualifications=["general_ward"],
                hours_worked_week_to_date=28.0,
                max_weekly_hours=48.0,
            ),
        ],
        equipment=[
            EquipmentResource(
                asset_tag="EQ-VENT-001",
                name="Synthetic Transport Ventilator",
                equipment_type="ventilator",
                department_code="ER",
                is_portable=True,
                status="available",
            ),
            EquipmentResource(
                asset_tag="EQ-MON-001",
                name="Synthetic Patient Monitor",
                equipment_type="patient_monitor",
                department_code="MED",
                is_portable=True,
                status="available",
            ),
        ],
    )

    policy = build_simulation_policy(seed=42)
    bed_requests = [
        PatientAllocationRequest(
            request_id="REQ-BED-MED-01",
            patient_id="PAT-101",
            department_code="MED",
            required_ward_types=["general"],
            priority_level="urgent",
            external_priority_weight=5,
            waiting_time_mins=45.0,
            start_time=t0,
            end_time=t0 + timedelta(hours=6),
        ),
        PatientAllocationRequest(
            request_id="REQ-BED-ICU-01",
            patient_id="PAT-102",
            department_code="ICU",
            required_ward_types=["icu"],
            requires_critical=True,
            priority_level="critical",
            external_priority_weight=10,
            waiting_time_mins=15.0,
            start_time=t0,
            end_time=t0 + timedelta(hours=8),
        ),
    ]
    shift_requirements = [
        StaffShiftRequirement(
            shift_id="SHIFT-MED-DAY-01",
            department_code="MED",
            role="nurse",
            shift_category="day",
            required_count=1,
            required_qualifications=["general_ward"],
            start_time=t0,
            end_time=t0 + timedelta(hours=8),
        )
    ]
    equipment_requests = [
        EquipmentRequest(
            request_id="REQ-EQ-MON-01",
            department_code="MED",
            equipment_type="patient_monitor",
            required_quantity=1,
            start_time=t0,
            end_time=t0 + timedelta(hours=4),
        )
    ]
    emergency_requests = [
        EmergencyResourceRequest(
            request_id="REQ-EMG-ER-01",
            patient_id="PAT-999",
            department_code="ER",
            priority_level="critical",
            external_priority_weight=10,
            requires_critical_bed=True,
            required_ward_types=["emergency"],
            required_staff_roles={"doctor": 1, "nurse": 1},
            required_qualifications=["acls"],
            required_equipment_types={"ventilator": 1},
            start_time=t0,
            end_time=t0 + timedelta(hours=4),
        )
    ]
    return snapshot, policy, bed_requests, shift_requirements, equipment_requests, emergency_requests, t0
