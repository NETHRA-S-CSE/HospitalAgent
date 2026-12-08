"""SimPy virtual clock and authoritative synthetic dataset initializer for STEP 11."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import simpy

from datasets.generate_data import DEFAULT_OUTPUT_DIR, DEPARTMENT_SPECS, INVENTORY_SPECS, SHIFT_WINDOWS
from intelligence.optimization.schemas import (
    BedResource,
    DepartmentInfo,
    EquipmentResource,
    OperationalResourceSnapshot,
    StaffResource,
)
from intelligence.optimization.solver_utils import to_json_safe
from intelligence.simulation.schemas import HospitalState, InventoryConsumptionRule, InventorySkuState


DEFAULT_RAW_DIR = DEFAULT_OUTPUT_DIR
DEFAULT_INVENTORY_RULES: dict[str, InventoryConsumptionRule] = {
    spec["sku"]: InventoryConsumptionRule(
        sku=spec["sku"],
        unit=spec["unit"],
        per_occupied_bed_per_day=float(spec["per_occupied_bed_rate"]),
        per_admission_rate=float(spec["per_admission_rate"]),
    )
    for spec in INVENTORY_SPECS
}

REQUIRED_RAW_FILES: tuple[str, ...] = (
    "departments.csv",
    "beds.csv",
    "staff_members.csv",
    "staff_shift_history.csv",
    "equipment_items.csv",
    "equipment_availability_history.csv",
    "inventory_items.csv",
    "inventory_consumption_history.csv",
    "patient_admissions.csv",
    "bed_occupancy_history.csv",
    "emergency_demand_history.csv",
    "waiting_time_observations.csv",
)


def compute_files_sha256(paths: list[Path]) -> str:
    """Compute reproducible SHA-256 fingerprint across input dataset CSVs."""
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()


def compute_object_sha256(obj: Any) -> str:
    """Compute SHA-256 fingerprint over a canonical JSON-serialized object."""
    payload = json.dumps(to_json_safe(obj), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_raw_simulation_tables(raw_dir: Path | None = None) -> tuple[dict[str, pd.DataFrame], str]:
    """Load all 12 required operational CSV datasets without mutating or mixing schemas."""
    root = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR
    paths = [root / fname for fname in REQUIRED_RAW_FILES]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required synthetic dataset CSV(s): {missing}")

    tables = {p.stem: pd.read_csv(p) for p in paths}
    fingerprint = compute_files_sha256(paths)
    return tables, fingerprint


def build_initial_hospital_state(
    *,
    raw_dir: Path | None = None,
    tables: dict[str, pd.DataFrame] | None = None,
    dataset_fingerprint: str | None = None,
    start_timestamp: datetime | None = None,
    use_raw_prior_hours: bool = False,
    target_bed_occupancy_pct: dict[str, float] | None = None,
    inventory_initial_ratio: float = 1.0,
    additional_beds: list[BedResource] | None = None,
    additional_staff: list[StaffResource] | None = None,
    additional_equipment: list[EquipmentResource] | None = None,
) -> tuple[HospitalState, dict[str, Any]]:
    """Construct one coherent initial HospitalState anchored at a single UTC timestamp."""
    if tables is None:
        tables, fp = load_raw_simulation_tables(raw_dir)
    else:
        fp = dataset_fingerprint or compute_object_sha256({k: len(v) for k, v in tables.items()})

    depts_df = tables["departments"]
    beds_df = tables["beds"].copy()
    staff_df = tables["staff_members"].copy()
    shift_hist_df = tables["staff_shift_history"]
    eq_df = tables["equipment_items"].copy()
    inv_df = tables["inventory_items"].copy()
    occ_df = tables["bed_occupancy_history"]

    max_occ_ts = pd.to_datetime(occ_df["timestamp"], utc=True).max().to_pydatetime().astimezone(timezone.utc)
    sim_start = start_timestamp.astimezone(timezone.utc) if start_timestamp is not None else max_occ_ts

    # Verify conservation at matching occupancy timestamp if present
    occ_match = occ_df[pd.to_datetime(occ_df["timestamp"], utc=True) == pd.Timestamp(sim_start)]
    occ_by_dept_row: dict[str, dict[str, int]] = {}
    if not occ_match.empty:
        for _, row in occ_match.iterrows():
            occ_cnt = int(row["occupied_beds"])
            av_cnt = int(row["available_beds"])
            res_cnt = int(row["reserved_beds"])
            mnt_cnt = int(row["maintenance_beds"])
            cap = int(row["total_capacity"])
            if occ_cnt + av_cnt + res_cnt + mnt_cnt != cap:
                raise ValueError(f"Bed state conservation violated at {sim_start} for {row['department_code']}.")
            occ_by_dept_row[str(row["department_code"]).upper()] = {
                "occupied": occ_cnt,
                "available": av_cnt,
                "reserved": res_cnt,
                "maintenance": mnt_cnt,
                "total": cap,
            }

    extra_bed_counts: dict[str, int] = {}
    for b in additional_beds or []:
        extra_bed_counts[b.department_code] = extra_bed_counts.get(b.department_code, 0) + 1

    departments: list[DepartmentInfo] = []
    for _, row in depts_df.iterrows():
        code = str(row["code"]).strip().upper()
        departments.append(
            DepartmentInfo(
                id=int(row["id"]),
                code=code,
                name=str(row["name"]),
                floor=str(row["floor"]) if pd.notna(row["floor"]) else None,
                ward_type=str(row["ward_type"]).strip().lower(),
                bed_capacity=int(row["bed_capacity"]) + extra_bed_counts.get(code, 0),
            )
        )

    # Align bed statuses to matching timestamp or scenario occupancy overrides
    beds: list[BedResource] = []
    for _, row in beds_df.iterrows():
        beds.append(
            BedResource(
                id=int(row["id"]),
                bed_number=str(row["bed_number"]),
                department_id=int(row["department_id"]),
                department_code=str(row["department_code"]).strip().upper(),
                ward_type=str(row["ward_type"]).strip().lower(),
                status=str(row["status"]).strip().lower(),  # type: ignore[arg-type]
                is_critical=bool(row["is_critical"]),
                updated_at=sim_start,
            )
        )
    if additional_beds:
        beds.extend(b.model_copy(deep=True) for b in additional_beds)

    # Apply explicit timestamp alignment if sim_start != max_occ_ts
    if occ_by_dept_row and sim_start != max_occ_ts:
        for dept_code, counts in occ_by_dept_row.items():
            dept_beds = [b for b in beds if b.department_code == dept_code]
            for idx, b in enumerate(dept_beds):
                if idx < counts["occupied"]:
                    b.status = "occupied"
                elif idx < counts["occupied"] + counts["reserved"]:
                    b.status = "reserved"
                elif idx < counts["occupied"] + counts["reserved"] + counts["maintenance"]:
                    b.status = "maintenance"
                else:
                    b.status = "available"

    # Scenario-level initial occupancy overrides (keeps total physical capacity invariant!)
    if target_bed_occupancy_pct:
        for dept_code, pct in target_bed_occupancy_pct.items():
            d_code = dept_code.strip().upper()
            dept_beds = sorted([b for b in beds if b.department_code == d_code], key=lambda x: x.bed_number)
            target_occ = min(len(dept_beds), max(0, int(round(len(dept_beds) * float(pct)))))
            for idx, b in enumerate(dept_beds):
                b.status = "occupied" if idx < target_occ else "available"

    # Compute raw historical staff-week violation counts truthfully while initializing roster
    worked_rows = shift_hist_df[~shift_hist_df["is_absent"].astype(bool)].copy()
    worked_rows["week_idx"] = pd.to_datetime(worked_rows["shift_date"]).dt.isocalendar().week.astype(int)
    worked_rows["year"] = pd.to_datetime(worked_rows["shift_date"]).dt.isocalendar().year.astype(int)
    weekly_worked = worked_rows.groupby(["employee_code", "year", "week_idx"])["shift_duration_hours"].sum()
    historical_excess_worked_weeks = int((weekly_worked > 48.0).sum())

    prior_hours_by_emp: dict[str, float] = {}
    if use_raw_prior_hours:
        last_date = pd.to_datetime(shift_hist_df["shift_date"]).max()
        trailing = worked_rows[pd.to_datetime(worked_rows["shift_date"]) > (last_date - pd.Timedelta(days=7))]
        prior_hours_by_emp = trailing.groupby("employee_code")["shift_duration_hours"].sum().to_dict()

    staff_list: list[StaffResource] = []
    for _, row in staff_df.iterrows():
        emp_code = str(row["employee_code"])
        quals = [q.strip().lower() for q in str(row["qualifications"]).split("|") if q.strip()]
        avail_stat = str(row["availability_status"]).strip().lower()
        prior_h = float(prior_hours_by_emp.get(emp_code, 16.0))
        staff_list.append(
            StaffResource(
                id=int(row["id"]),
                employee_code=emp_code,
                full_name=str(row["full_name"]),
                role=str(row["role"]).strip().lower(),  # type: ignore[arg-type]
                department_id=int(row["department_id"]),
                department_code=str(row["department_code"]).strip().upper(),
                home_shift=str(row["shift"]).strip().lower(),  # type: ignore[arg-type]
                availability_status=avail_stat,  # type: ignore[arg-type]
                confirmed_available=(avail_stat != "on_leave"),
                is_on_leave_or_absent=(avail_stat == "on_leave"),
                qualifications=quals,
                hours_worked_week_to_date=prior_h,
                max_weekly_hours=float(row["max_weekly_hours"]),
                workload_score=float(row["workload_score"]),
            )
        )
    if additional_staff:
        staff_list.extend(s.model_copy(deep=True) for s in additional_staff)

    equipment_list: list[EquipmentResource] = []
    for _, row in eq_df.iterrows():
        status_val = str(row["status"]).strip().lower()
        equipment_list.append(
            EquipmentResource(
                id=int(row["id"]),
                asset_tag=str(row["asset_tag"]),
                name=str(row["name"]),
                equipment_type=str(row["equipment_type"]).strip().lower(),
                department_id=int(row["department_id"]) if pd.notna(row["department_id"]) else None,
                department_code=str(row["department_code"]).strip().upper(),
                is_portable=bool(row["is_portable"]),
                status=status_val,  # type: ignore[arg-type]
                utilization_pct=float(row["utilization_pct"]),
                supporting_patient_id=("SIM-INITIAL-PATIENT" if status_val == "in_use" else None),
                updated_at=sim_start,
            )
        )
    if additional_equipment:
        equipment_list.extend(e.model_copy(deep=True) for e in additional_equipment)

    inventory_by_sku: dict[str, InventorySkuState] = {}
    for _, row in inv_df.iterrows():
        sku = str(row["sku"]).strip().upper()
        base_qty = int(row["quantity"])
        scaled_qty = max(0, int(round(base_qty * float(inventory_initial_ratio))))
        inventory_by_sku[sku] = InventorySkuState(
            sku=sku,
            name=str(row["name"]),
            category=str(row["category"]),
            unit=str(row["unit"]),
            opening_stock=scaled_qty,
            current_stock=scaled_qty,
            reorder_threshold=int(row["reorder_threshold"]),
        )

    snapshot = OperationalResourceSnapshot(
        snapshot_id=f"sim-init-{sim_start.strftime('%Y%m%dT%H%M%SZ')}",
        snapshot_timestamp=sim_start,
        snapshot_version="simpy_v1",
        max_snapshot_staleness_mins=100_000.0,
        departments=departments,
        beds=beds,
        staff=staff_list,
        equipment=equipment_list,
    )

    state = HospitalState(
        timestamp=sim_start,
        departments=departments,
        total_beds=len(beds),
        available_beds=sum(1 for b in beds if b.status == "available"),
        occupied_beds=sum(1 for b in beds if b.status == "occupied"),
        reserved_beds=sum(1 for b in beds if b.status == "reserved"),
        maintenance_beds=sum(1 for b in beds if b.status == "maintenance"),
        total_staff=len(staff_list),
        confirmed_available_staff=sum(1 for s in staff_list if s.confirmed_available and not s.is_on_leave_or_absent),
        total_equipment=len(equipment_list),
        available_equipment=sum(1 for e in equipment_list if e.status == "available"),
        inventory_by_sku=inventory_by_sku,
        snapshot=snapshot,
    )

    meta = {
        "input_dataset_fingerprint": fp,
        "initial_snapshot_fingerprint": compute_object_sha256(snapshot),
        "raw_staff_historical_worked_weeks_gt_48h": historical_excess_worked_weeks,
        "shift_windows": SHIFT_WINDOWS,
        "department_specs": {s["code"]: s for s in DEPARTMENT_SPECS},
    }
    return state, meta


def state_from_caller_snapshot(
    snapshot: OperationalResourceSnapshot,
    inventory_by_sku: dict[str, InventorySkuState] | None = None,
) -> tuple[HospitalState, dict[str, Any]]:
    """Wrap a caller-supplied OperationalResourceSnapshot into an initial HospitalState cleanly."""
    snap_copy = snapshot.model_copy(deep=True)
    # Caller snapshots running inside SimPy advance virtual time past snapshot_timestamp cleanly
    snap_copy.max_snapshot_staleness_mins = max(snap_copy.max_snapshot_staleness_mins, 100_000.0)
    inv_map = {k: v.model_copy(deep=True) for k, v in (inventory_by_sku or {}).items()}
    state = HospitalState(
        timestamp=snap_copy.snapshot_timestamp,
        departments=snap_copy.departments,
        total_beds=len(snap_copy.beds),
        available_beds=sum(1 for b in snap_copy.beds if b.status == "available"),
        occupied_beds=sum(1 for b in snap_copy.beds if b.status == "occupied"),
        reserved_beds=sum(1 for b in snap_copy.beds if b.status == "reserved"),
        maintenance_beds=sum(1 for b in snap_copy.beds if b.status == "maintenance"),
        total_staff=len(snap_copy.staff),
        confirmed_available_staff=sum(1 for s in snap_copy.staff if s.confirmed_available and not s.is_on_leave_or_absent),
        total_equipment=len(snap_copy.equipment),
        available_equipment=sum(1 for e in snap_copy.equipment if e.status == "available"),
        inventory_by_sku=inv_map,
        snapshot=snap_copy,
    )
    meta = {
        "input_dataset_fingerprint": "caller_supplied_snapshot",
        "initial_snapshot_fingerprint": compute_object_sha256(snap_copy),
        "raw_staff_historical_worked_weeks_gt_48h": 0,
    }
    return state, meta


class SimulationClock:
    """Deterministic SimPy environment wrapper operating in virtual minutes -> UTC ISO."""

    def __init__(self, start_timestamp: datetime, duration_hours: float) -> None:
        self.start_timestamp = start_timestamp.astimezone(timezone.utc)
        self.duration_hours = float(duration_hours)
        self.duration_minutes = float(duration_hours) * 60.0
        self.env = simpy.Environment(initial_time=0.0)

    @property
    def now_minute(self) -> float:
        return float(self.env.now)

    @property
    def now_utc(self) -> datetime:
        return self.to_utc(self.env.now)

    def to_utc(self, minute: float) -> datetime:
        return self.start_timestamp + timedelta(minutes=float(minute))
