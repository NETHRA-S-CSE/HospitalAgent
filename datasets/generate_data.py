"""Reproducible synthetic hospital operational dataset generator for HospitalAgent.

Generates coherent, synthetic multi-table hospital operational datasets inside
``datasets/raw/`` aligned with Member 3's provisional PostgreSQL schema and
Member 2's forecasting, OR-Tools optimization, and SimPy simulation needs.

All generated records are 100% synthetic and must never be treated as clinically
validated statistics or real patient data.

Usage:
    python -m datasets.generate_data --days 365 --seed 42
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from faker import Faker


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = REPO_ROOT / "datasets" / "raw"

DEPARTMENT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": 1,
        "code": "ER",
        "name": "Emergency",
        "floor": "Floor 1",
        "ward_type": "emergency",
        "default_capacity": 20,
        "base_hourly_arrival_rate": 1.35,
        "mean_los_hours": 10.0,
        "emergency_share": 0.90,
        "staff_counts": {"doctor": 5, "nurse": 10, "support": 3},
    },
    {
        "id": 2,
        "code": "MED",
        "name": "General Medicine",
        "floor": "Floor 2",
        "ward_type": "general",
        "default_capacity": 50,
        "base_hourly_arrival_rate": 0.72,
        "mean_los_hours": 54.0,
        "emergency_share": 0.35,
        "staff_counts": {"doctor": 5, "nurse": 12, "support": 4},
    },
    {
        "id": 3,
        "code": "ICU",
        "name": "ICU",
        "floor": "Floor 3",
        "ward_type": "icu",
        "default_capacity": 16,
        "base_hourly_arrival_rate": 0.18,
        "mean_los_hours": 72.0,
        "emergency_share": 0.65,
        "staff_counts": {"doctor": 4, "nurse": 9, "support": 2},
    },
    {
        "id": 4,
        "code": "SURG",
        "name": "Surgery",
        "floor": "Floor 4",
        "ward_type": "surgical",
        "default_capacity": 24,
        "base_hourly_arrival_rate": 0.42,
        "mean_los_hours": 44.0,
        "emergency_share": 0.20,
        "staff_counts": {"doctor": 4, "nurse": 7, "support": 2},
    },
    {
        "id": 5,
        "code": "PED",
        "name": "Pediatrics",
        "floor": "Floor 2",
        "ward_type": "pediatric",
        "default_capacity": 20,
        "base_hourly_arrival_rate": 0.40,
        "mean_los_hours": 36.0,
        "emergency_share": 0.40,
        "staff_counts": {"doctor": 3, "nurse": 6, "support": 2},
    },
)

SHIFT_WINDOWS: dict[str, tuple[int, int]] = {
    "day": (7, 8),
    "evening": (15, 8),
    "night": (23, 8),
}

PRIORITY_LEVELS: tuple[str, ...] = ("critical", "urgent", "standard", "scheduled")

QUALIFICATIONS_BY_DEPT_ROLE: dict[tuple[str, str], str] = {
    ("ER", "doctor"): "emergency_medicine|acls|atls",
    ("ER", "nurse"): "triage_certified|bls|acls",
    ("ER", "support"): "patient_transport|decontamination",
    ("MED", "doctor"): "internal_medicine|bls",
    ("MED", "nurse"): "general_ward_care|bls",
    ("MED", "support"): "ward_logistics|patient_transport",
    ("ICU", "doctor"): "critical_care|ventilator_management|acls",
    ("ICU", "nurse"): "icu_certified|ventilator_care|acls",
    ("ICU", "support"): "icu_sanitation|equipment_prep",
    ("SURG", "doctor"): "surgical_care|perioperative_acls",
    ("SURG", "nurse"): "perioperative_nursing|sterile_field",
    ("SURG", "support"): "or_turnover|sterile_transport",
    ("PED", "doctor"): "pediatrics|pals",
    ("PED", "nurse"): "pediatric_nursing|pals",
    ("PED", "support"): "pediatric_ward_support",
}

EQUIPMENT_SPECS: tuple[dict[str, Any], ...] = (
    {"prefix": "EQ-VENT", "name": "Mechanical Ventilator", "equipment_type": "ventilator", "is_portable": True, "dept_counts": {"ICU": 8, "ER": 3, "SURG": 2, "PED": 1}},
    {"prefix": "EQ-MON", "name": "Multi-Parameter Patient Monitor", "equipment_type": "patient_monitor", "is_portable": True, "dept_counts": {"ICU": 6, "ER": 5, "MED": 4, "SURG": 3, "PED": 3}},
    {"prefix": "EQ-INF", "name": "Smart Infusion Pump", "equipment_type": "infusion_pump", "is_portable": True, "dept_counts": {"ICU": 5, "MED": 5, "SURG": 4, "ER": 3, "PED": 2}},
    {"prefix": "EQ-WCH", "name": "Standard Patient Wheelchair", "equipment_type": "wheelchair", "is_portable": True, "dept_counts": {"ER": 5, "MED": 5, "SURG": 2, "PED": 2}},
)

INVENTORY_SPECS: tuple[dict[str, Any], ...] = (
    {"id": 1, "sku": "SUP-GLV-001", "name": "Nitrile Examination Gloves", "category": "ppe", "initial_qty": 900, "reorder_threshold": 250, "restock_qty": 600, "unit": "boxes", "per_occupied_bed_rate": 0.18, "per_admission_rate": 0.35},
    {"id": 2, "sku": "SUP-MSK-002", "name": "N95 Respirator Masks", "category": "ppe", "initial_qty": 420, "reorder_threshold": 120, "restock_qty": 320, "unit": "boxes", "per_occupied_bed_rate": 0.08, "per_admission_rate": 0.15},
    {"id": 3, "sku": "SUP-SYR-003", "name": "Sterile Syringes 10ml", "category": "consumables", "initial_qty": 1500, "reorder_threshold": 400, "restock_qty": 1000, "unit": "units", "per_occupied_bed_rate": 0.45, "per_admission_rate": 0.80},
    {"id": 4, "sku": "SUP-IVF-004", "name": "IV Normal Saline 0.9% (500ml)", "category": "iv_fluids", "initial_qty": 480, "reorder_threshold": 120, "restock_qty": 360, "unit": "bags", "per_occupied_bed_rate": 0.14, "per_admission_rate": 0.25},
    {"id": 5, "sku": "SUP-SUT-005", "name": "Absorbable Surgical Sutures", "category": "surgical", "initial_qty": 260, "reorder_threshold": 70, "restock_qty": 200, "unit": "packs", "per_occupied_bed_rate": 0.03, "per_admission_rate": 0.14},
    {"id": 6, "sku": "SUP-OXY-006", "name": "Adult Oxygen Face Masks", "category": "respiratory", "initial_qty": 320, "reorder_threshold": 90, "restock_qty": 240, "unit": "units", "per_occupied_bed_rate": 0.07, "per_admission_rate": 0.14},
    {"id": 7, "sku": "SUP-SAN-007", "name": "Alcohol Hand Sanitizer (500ml)", "category": "hygiene", "initial_qty": 300, "reorder_threshold": 80, "restock_qty": 220, "unit": "bottles", "per_occupied_bed_rate": 0.06, "per_admission_rate": 0.08},
    {"id": 8, "sku": "SUP-BCT-008", "name": "Vacuum Blood Collection Tubes", "category": "diagnostics", "initial_qty": 950, "reorder_threshold": 250, "restock_qty": 700, "unit": "tubes", "per_occupied_bed_rate": 0.25, "per_admission_rate": 0.65},
)

HOURLY_DEMAND_CURVE: tuple[float, ...] = (
    0.58, 0.52, 0.48, 0.46, 0.50, 0.62,
    0.82, 1.05, 1.24, 1.32, 1.35, 1.30,
    1.22, 1.25, 1.28, 1.20, 1.15, 1.12,
    1.08, 1.00, 0.92, 0.84, 0.74, 0.65,
)


def _default_capacities() -> dict[str, int]:
    return {spec["code"]: int(spec["default_capacity"]) for spec in DEPARTMENT_SPECS}


def _default_arrival_multipliers() -> dict[str, float]:
    return {spec["code"]: 1.0 for spec in DEPARTMENT_SPECS}


def _default_los_multipliers() -> dict[str, float]:
    return {spec["code"]: 1.0 for spec in DEPARTMENT_SPECS}


@dataclass(frozen=True)
class HospitalGenerationConfig:
    """Configurable parameters controlling synthetic hospital data generation."""

    seed: int = 42
    days: int = 365
    start_date: str = "2025-12-08"
    department_capacities: dict[str, int] = field(default_factory=_default_capacities)
    arrival_rate_multipliers: dict[str, float] = field(default_factory=_default_arrival_multipliers)
    los_multipliers: dict[str, float] = field(default_factory=_default_los_multipliers)
    weekend_demand_multiplier: float = 0.88
    er_weekend_multiplier: float = 1.14
    emergency_surge_prob_per_day: float = 0.06
    emergency_surge_multiplier: float = 1.65
    bed_maintenance_prob_per_day: float = 0.025
    bed_reserved_ratio_cap: float = 0.08
    staff_absence_rate: float = 0.08
    equipment_maintenance_prob_per_day: float = 0.04
    inventory_consumption_noise_std: float = 0.15

    def __post_init__(self) -> None:
        if self.days < 1:
            raise ValueError("days must be >= 1.")
        for code, cap in self.department_capacities.items():
            if cap < 1:
                raise ValueError(f"Department {code} capacity must be >= 1.")
        if not 0.0 <= self.staff_absence_rate < 1.0:
            raise ValueError("staff_absence_rate must be in [0, 1).")

    @property
    def start_datetime(self) -> datetime:
        parsed = datetime.fromisoformat(self.start_date)
        return datetime(parsed.year, parsed.month, parsed.day, 0, 0, 0, tzinfo=timezone.utc)

    @property
    def end_datetime(self) -> datetime:
        return self.start_datetime + timedelta(days=self.days) - timedelta(hours=1)


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).isoformat()


def _build_departments_df(config: HospitalGenerationConfig) -> pd.DataFrame:
    created_at = _iso(config.start_datetime)
    rows = []
    for spec in DEPARTMENT_SPECS:
        code = spec["code"]
        rows.append(
            {
                "id": spec["id"],
                "code": code,
                "name": spec["name"],
                "floor": spec["floor"],
                "ward_type": spec["ward_type"],
                "bed_capacity": int(config.department_capacities[code]),
                "created_at": created_at,
            }
        )
    return pd.DataFrame(rows)


def _build_beds_df(config: HospitalGenerationConfig) -> pd.DataFrame:
    updated_at = _iso(config.end_datetime)
    rows = []
    bed_id = 1
    for spec in DEPARTMENT_SPECS:
        code = spec["code"]
        cap = int(config.department_capacities[code])
        base_num = spec["id"] * 100
        for idx in range(1, cap + 1):
            is_critical = code == "ICU" or (code == "ER" and idx <= max(2, cap // 4)) or (
                code == "SURG" and idx <= max(2, cap // 6)
            )
            rows.append(
                {
                    "id": bed_id,
                    "bed_number": f"{code}-{base_num + idx}",
                    "department_id": spec["id"],
                    "department_code": code,
                    "ward_type": spec["ward_type"],
                    "status": "available",
                    "is_critical": bool(is_critical),
                    "updated_at": updated_at,
                }
            )
            bed_id += 1
    return pd.DataFrame(rows)


def _build_staff_members_df(
    config: HospitalGenerationConfig,
    faker: Faker,
    rng: np.random.Generator,
) -> pd.DataFrame:
    updated_at = _iso(config.end_datetime)
    shift_names = tuple(SHIFT_WINDOWS.keys())
    rows = []
    staff_id = 1
    role_counters = {"doctor": 100, "nurse": 200, "support": 300}
    role_prefixes = {"doctor": "DOC", "nurse": "NRS", "support": "SUP"}

    for spec in DEPARTMENT_SPECS:
        code = spec["code"]
        for role, count in spec["staff_counts"].items():
            for idx in range(count):
                role_counters[role] += 1
                shift = shift_names[idx % len(shift_names)]
                raw_name = faker.name()
                full_name = f"Dr. {raw_name}" if role == "doctor" else raw_name
                rows.append(
                    {
                        "id": staff_id,
                        "employee_code": f"{role_prefixes[role]}-{role_counters[role]}",
                        "full_name": full_name,
                        "role": role,
                        "department_id": spec["id"],
                        "department_code": code,
                        "shift": shift,
                        "shift_duration_hours": SHIFT_WINDOWS[shift][1],
                        "availability_status": "available",
                        "workload_score": float(np.round(rng.uniform(30.0, 60.0), 1)),
                        "qualifications": QUALIFICATIONS_BY_DEPT_ROLE[(code, role)],
                        "max_weekly_hours": 48,
                        "updated_at": updated_at,
                    }
                )
                staff_id += 1
    return pd.DataFrame(rows)


def _build_equipment_df(config: HospitalGenerationConfig) -> pd.DataFrame:
    updated_at = _iso(config.end_datetime)
    dept_id_by_code = {spec["code"]: spec["id"] for spec in DEPARTMENT_SPECS}
    rows = []
    eq_id = 1
    for eq_spec in EQUIPMENT_SPECS:
        counter = 1
        for dept_code, count in eq_spec["dept_counts"].items():
            for _ in range(count):
                rows.append(
                    {
                        "id": eq_id,
                        "asset_tag": f"{eq_spec['prefix']}-{counter:03d}",
                        "name": f"{dept_code} {eq_spec['name']} {counter}",
                        "equipment_type": eq_spec["equipment_type"],
                        "department_id": dept_id_by_code[dept_code],
                        "department_code": dept_code,
                        "is_portable": bool(eq_spec["is_portable"]),
                        "status": "available",
                        "utilization_pct": 0.0,
                        "updated_at": updated_at,
                    }
                )
                eq_id += 1
                counter += 1
    return pd.DataFrame(rows)


def _build_inventory_df(config: HospitalGenerationConfig) -> pd.DataFrame:
    updated_at = _iso(config.end_datetime)
    rows = [
        {
            "id": spec["id"],
            "sku": spec["sku"],
            "name": spec["name"],
            "category": spec["category"],
            "quantity": int(spec["initial_qty"]),
            "reorder_threshold": int(spec["reorder_threshold"]),
            "unit": spec["unit"],
            "updated_at": updated_at,
        }
        for spec in INVENTORY_SPECS
    ]
    return pd.DataFrame(rows)


def _sample_priority(
    dept_code: str,
    is_emergency: bool,
    surge_active: bool,
    rng: np.random.Generator,
) -> str:
    if dept_code == "ICU":
        probs = [0.55, 0.35, 0.10, 0.00]
    elif is_emergency:
        probs = [0.24, 0.44, 0.32, 0.00] if surge_active else [0.16, 0.42, 0.42, 0.00]
    elif dept_code == "SURG":
        probs = [0.05, 0.18, 0.27, 0.50]
    else:
        probs = [0.04, 0.16, 0.45, 0.35]
    return str(rng.choice(PRIORITY_LEVELS, p=probs))


def _estimate_wait_minutes(
    dept_code: str,
    priority: str,
    occ_ratio: float,
    surge_active: bool,
    unmet: bool,
    rng: np.random.Generator,
) -> float:
    base_by_priority = {"critical": 4.0, "urgent": 14.0, "standard": 28.0, "scheduled": 15.0}
    congestion = max(0.0, occ_ratio - 0.55) * (75.0 if priority != "critical" else 14.0)
    surge_add = 18.0 if (surge_active and priority in ("urgent", "standard")) else 0.0
    unmet_add = 45.0 if unmet else 0.0
    dept_offset = 6.0 if dept_code == "ER" else 0.0
    raw_wait = base_by_priority[priority] + congestion + surge_add + unmet_add + dept_offset
    noisy = raw_wait * rng.uniform(0.80, 1.25)
    return float(np.round(max(1.0, noisy), 1))


def _simulate_hospital_flow(
    config: HospitalGenerationConfig,
    beds_df: pd.DataFrame,
    faker: Faker,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Simulate hourly admissions, bed occupancy, wait times, and emergency demand."""
    total_hours = config.days * 24
    start_dt = config.start_datetime

    # Precompute daily emergency surges (last 2-6 hours within a surge day)
    surge_hours: set[int] = set()
    for day_idx in range(config.days):
        if rng.random() < config.emergency_surge_prob_per_day:
            surge_start = day_idx * 24 + int(rng.integers(8, 20))
            surge_len = int(rng.integers(3, 7))
            for h in range(surge_start, min(total_hours, surge_start + surge_len)):
                surge_hours.add(h)

    # Precompute per-bed maintenance windows (deterministic synthetic intervals)
    bed_ids_by_dept: dict[str, list[int]] = {}
    bed_num_by_id: dict[int, str] = {}
    bed_dept_by_id: dict[int, str] = {}
    for row in beds_df.itertuples(index=False):
        bed_ids_by_dept.setdefault(row.department_code, []).append(int(row.id))
        bed_num_by_id[int(row.id)] = row.bed_number
        bed_dept_by_id[int(row.id)] = row.department_code

    # Track bed occupancy release hour (None if vacant) and maintenance end hour
    bed_occupied_until: dict[int, int | None] = {int(bid): None for bid in beds_df["id"]}
    bed_maint_until: dict[int, int | None] = {int(bid): None for bid in beds_df["id"]}
    bed_reserved_until: dict[int, int | None] = {int(bid): None for bid in beds_df["id"]}

    spec_by_code = {spec["code"]: spec for spec in DEPARTMENT_SPECS}

    patients_rows: list[dict[str, Any]] = []
    admissions_rows: list[dict[str, Any]] = []
    occupancy_rows: list[dict[str, Any]] = []
    emergency_rows: list[dict[str, Any]] = []
    waiting_rows: list[dict[str, Any]] = []

    active_admission_idx_by_bed: dict[int, int] = {}
    patient_seq = 1
    admission_seq = 1
    occ_seq = 1
    emg_seq = 1
    wait_seq = 1

    for hour_idx in range(total_hours):
        ts = start_dt + timedelta(hours=hour_idx)
        ts_iso = _iso(ts)
        hour_of_day = ts.hour
        is_weekend = ts.weekday() >= 5
        surge_active = hour_idx in surge_hours
        hour_mult = HOURLY_DEMAND_CURVE[hour_of_day]

        # 1. Process discharges and maintenance/reservation expirations at hour_idx
        discharges_this_hour = {spec["code"]: 0 for spec in DEPARTMENT_SPECS}
        for bid, release_hr in bed_occupied_until.items():
            if release_hr is not None and release_hr <= hour_idx:
                bed_occupied_until[bid] = None
                dept_code = bed_dept_by_id[bid]
                discharges_this_hour[dept_code] += 1
                adm_idx = active_admission_idx_by_bed.pop(bid, None)
                if adm_idx is not None:
                    admissions_rows[adm_idx]["status"] = "discharged"

        for bid, end_hr in bed_maint_until.items():
            if end_hr is not None and end_hr <= hour_idx:
                bed_maint_until[bid] = None

        for bid, end_hr in bed_reserved_until.items():
            if end_hr is not None and end_hr <= hour_idx:
                bed_reserved_until[bid] = None

        # 2. Daily maintenance / step-down reservation scheduling at 06:00 UTC
        if hour_of_day == 6:
            for code, bids in bed_ids_by_dept.items():
                cap = len(bids)
                max_reserved = max(0, int(cap * config.bed_reserved_ratio_cap))
                cur_reserved = sum(1 for b in bids if bed_reserved_until[b] is not None)
                for b in bids:
                    if (
                        bed_occupied_until[b] is None
                        and bed_maint_until[b] is None
                        and bed_reserved_until[b] is None
                    ):
                        if rng.random() < config.bed_maintenance_prob_per_day:
                            bed_maint_until[b] = hour_idx + int(rng.integers(3, 9))
                        elif cur_reserved < max_reserved and rng.random() < 0.20:
                            bed_reserved_until[b] = hour_idx + int(rng.integers(2, 6))
                            cur_reserved += 1

        # 3. Generate arrivals per department and update bed assignments
        er_emergency_arrivals = 0
        er_critical_arrivals = 0
        er_urgent_arrivals = 0
        er_unmet = 0

        for spec in DEPARTMENT_SPECS:
            code = spec["code"]
            dept_id = spec["id"]
            bids = bed_ids_by_dept[code]
            cap = len(bids)

            day_mult = (
                config.er_weekend_multiplier
                if (code == "ER" and is_weekend)
                else (config.weekend_demand_multiplier if is_weekend else 1.0)
            )
            surge_mult = (
                config.emergency_surge_multiplier
                if (surge_active and code in ("ER", "ICU"))
                else (1.15 if surge_active else 1.0)
            )
            lam = (
                spec["base_hourly_arrival_rate"]
                * config.arrival_rate_multipliers[code]
                * hour_mult
                * day_mult
                * surge_mult
            )
            arrivals = int(rng.poisson(max(0.01, lam)))

            free_beds = [
                b
                for b in bids
                if bed_occupied_until[b] is None
                and bed_maint_until[b] is None
                and bed_reserved_until[b] is None
            ]
            occupied_before = sum(1 for b in bids if bed_occupied_until[b] is not None)
            occ_ratio_before = occupied_before / cap if cap > 0 else 0.0

            admitted_this_hour = 0
            unmet_this_hour = 0

            for _ in range(arrivals):
                is_emergency = bool(rng.random() < spec["emergency_share"])
                if surge_active and code == "ER":
                    is_emergency = True
                priority = _sample_priority(code, is_emergency, surge_active, rng)

                # Create synthetic patient
                age_group = (
                    "pediatric"
                    if code == "PED"
                    else str(rng.choice(["adult", "senior"], p=[0.62, 0.38]))
                )
                sex = str(rng.choice(["F", "M", "O"], p=[0.49, 0.49, 0.02]))
                patient_id = f"PAT-{patient_seq:06d}"
                patients_rows.append(
                    {
                        "patient_id": patient_id,
                        "synthetic_name": faker.name(),
                        "age_group": age_group,
                        "sex": sex,
                        "primary_department_code": code,
                        "is_synthetic": True,
                        "created_at": ts_iso,
                    }
                )
                patient_seq += 1

                if free_beds:
                    assigned_bed_id = free_beds.pop(0)
                    assigned_bed_num = bed_num_by_id[assigned_bed_id]
                    mean_los = spec["mean_los_hours"] * config.los_multipliers[code]
                    los_hours = int(
                        np.clip(np.round(rng.gamma(shape=2.2, scale=mean_los / 2.2)), 2, 240)
                    )
                    discharge_hr = hour_idx + los_hours
                    discharge_dt = start_dt + timedelta(hours=discharge_hr)
                    bed_occupied_until[assigned_bed_id] = discharge_hr
                    unmet = False
                    admitted_this_hour += 1
                    adm_status = "admitted"
                else:
                    assigned_bed_id = None
                    assigned_bed_num = None
                    los_hours = None
                    discharge_dt = None
                    unmet = True
                    unmet_this_hour += 1
                    adm_status = "unmet_demand"

                wait_mins = _estimate_wait_minutes(
                    code, priority, occ_ratio_before, surge_active, unmet, rng
                )
                adm_id = f"ADM-{admission_seq:06d}"
                admission_seq += 1

                adm_record = {
                    "admission_id": adm_id,
                    "patient_id": patient_id,
                    "department_id": dept_id,
                    "department_code": code,
                    "bed_id": assigned_bed_id,
                    "bed_number": assigned_bed_num,
                    "priority_level": priority,
                    "is_emergency": is_emergency,
                    "admission_timestamp": ts_iso,
                    "discharge_timestamp": _iso(discharge_dt),
                    "length_of_stay_hours": los_hours,
                    "waiting_time_mins": wait_mins,
                    "status": adm_status,
                    "unmet_bed_demand": unmet,
                }
                admissions_rows.append(adm_record)
                if assigned_bed_id is not None:
                    active_admission_idx_by_bed[assigned_bed_id] = len(admissions_rows) - 1

                if priority != "scheduled":
                    waiting_rows.append(
                        {
                            "observation_id": f"WAIT-{wait_seq:06d}",
                            "admission_id": adm_id,
                            "patient_id": patient_id,
                            "timestamp": ts_iso,
                            "department_id": dept_id,
                            "department_code": code,
                            "priority_level": priority,
                            "occupancy_rate_pct_at_arrival": round(occ_ratio_before * 100.0, 2),
                            "waiting_time_mins": wait_mins,
                            "surge_active": surge_active,
                        }
                    )
                    wait_seq += 1

                if code == "ER":
                    if is_emergency:
                        er_emergency_arrivals += 1
                    if priority == "critical":
                        er_critical_arrivals += 1
                    elif priority == "urgent":
                        er_urgent_arrivals += 1
                    if unmet:
                        er_unmet += 1

            # 4. Record hourly bed occupancy snapshot from exact bed state
            occupied_cnt = sum(1 for b in bids if bed_occupied_until[b] is not None)
            maint_cnt = sum(1 for b in bids if bed_maint_until[b] is not None)
            reserved_cnt = sum(1 for b in bids if bed_reserved_until[b] is not None)
            available_cnt = cap - occupied_cnt - maint_cnt - reserved_cnt

            occupancy_rows.append(
                {
                    "record_id": occ_seq,
                    "timestamp": ts_iso,
                    "department_id": dept_id,
                    "department_code": code,
                    "total_capacity": cap,
                    "occupied_beds": occupied_cnt,
                    "available_beds": available_cnt,
                    "reserved_beds": reserved_cnt,
                    "maintenance_beds": maint_cnt,
                    "admissions_count": admitted_this_hour,
                    "discharges_count": discharges_this_hour[code],
                    "unmet_bed_demand": unmet_this_hour,
                    "occupancy_rate_pct": round((occupied_cnt / cap) * 100.0, 2),
                    "is_weekend": is_weekend,
                    "surge_active": surge_active,
                }
            )
            occ_seq += 1

        # Record ER emergency demand snapshot
        er_bids = bed_ids_by_dept["ER"]
        er_occ = sum(1 for b in er_bids if bed_occupied_until[b] is not None)
        er_cap = len(er_bids)
        er_ratio = er_occ / er_cap if er_cap > 0 else 0.0
        surge_level = (
            "critical"
            if (surge_active or er_unmet > 0 or er_ratio >= 0.90)
            else ("elevated" if er_ratio >= 0.75 else "normal")
        )
        emergency_rows.append(
            {
                "record_id": emg_seq,
                "timestamp": ts_iso,
                "department_code": "ER",
                "emergency_arrivals": er_emergency_arrivals,
                "critical_arrivals": er_critical_arrivals,
                "urgent_arrivals": er_urgent_arrivals,
                "surge_active": surge_active,
                "surge_level": surge_level,
                "er_beds_occupied": er_occ,
                "er_beds_total": er_cap,
                "unmet_emergency_demand": er_unmet,
            }
        )
        emg_seq += 1

    # Sync final bed statuses back to beds_df
    updated_beds = beds_df.copy()
    final_statuses = []
    for bid in updated_beds["id"]:
        bid_int = int(bid)
        if bed_occupied_until[bid_int] is not None:
            final_statuses.append("occupied")
        elif bed_maint_until[bid_int] is not None:
            final_statuses.append("maintenance")
        elif bed_reserved_until[bid_int] is not None:
            final_statuses.append("reserved")
        else:
            final_statuses.append("available")
    updated_beds["status"] = final_statuses

    admissions_df = pd.DataFrame(admissions_rows)
    if not admissions_df.empty:
        admissions_df["bed_id"] = admissions_df["bed_id"].astype("Int64")
        admissions_df["length_of_stay_hours"] = admissions_df["length_of_stay_hours"].astype("Int64")

    return (
        updated_beds,
        pd.DataFrame(patients_rows),
        admissions_df,
        pd.DataFrame(occupancy_rows),
        pd.DataFrame(emergency_rows),
        pd.DataFrame(waiting_rows),
    )


def _simulate_staff_shifts(
    config: HospitalGenerationConfig,
    staff_df: pd.DataFrame,
    occupancy_df: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate daily shift records aligned with departmental occupancy."""
    occ = occupancy_df.copy()
    occ["date"] = pd.to_datetime(occ["timestamp"], utc=True).dt.strftime("%Y-%m-%d")
    daily_occ = (
        occ.groupby(["date", "department_code"], as_index=False)
        .agg(
            mean_occ_pct=("occupancy_rate_pct", "mean"),
            mean_occupied=("occupied_beds", "mean"),
        )
    )
    occ_lookup = {
        (row.date, row.department_code): (float(row.mean_occ_pct), float(row.mean_occupied))
        for row in daily_occ.itertuples(index=False)
    }

    rows: list[dict[str, Any]] = []
    shift_seq = 1
    last_status_by_staff: dict[int, tuple[str, float]] = {}

    for day_idx in range(config.days):
        day_dt = config.start_datetime + timedelta(days=day_idx)
        day_str = day_dt.strftime("%Y-%m-%d")
        is_weekend = day_dt.weekday() >= 5
        absence_prob = config.staff_absence_rate * (1.15 if is_weekend else 1.0)

        for staff in staff_df.itertuples(index=False):
            shift = staff.shift
            start_hr, duration_hrs = SHIFT_WINDOWS[shift]
            shift_start = day_dt + timedelta(hours=start_hr)
            shift_end = shift_start + timedelta(hours=duration_hrs)
            occ_pct, mean_occupied = occ_lookup.get((day_str, staff.department_code), (50.0, 5.0))

            is_absent = bool(rng.random() < absence_prob)
            if is_absent:
                avail_status = str(rng.choice(["on_leave", "off_duty"], p=[0.45, 0.55]))
                workload = 0.0
                patients_assigned = 0
            else:
                workload = float(np.clip(occ_pct * 0.85 + rng.normal(8.0, 7.0), 15.0, 99.0))
                workload = round(workload, 1)
                if workload >= 80.0:
                    avail_status = "busy"
                elif workload >= 45.0:
                    avail_status = "on_duty"
                else:
                    avail_status = "available"
                patients_assigned = max(1, int(round(mean_occupied / 4.0)))

            rows.append(
                {
                    "shift_record_id": shift_seq,
                    "shift_date": day_str,
                    "department_id": int(staff.department_id),
                    "department_code": staff.department_code,
                    "staff_id": int(staff.id),
                    "employee_code": staff.employee_code,
                    "role": staff.role,
                    "shift": shift,
                    "shift_start_utc": _iso(shift_start),
                    "shift_end_utc": _iso(shift_end),
                    "shift_duration_hours": duration_hrs,
                    "availability_status": avail_status,
                    "is_absent": is_absent,
                    "workload_score": workload,
                    "patients_assigned": patients_assigned,
                }
            )
            last_status_by_staff[int(staff.id)] = (avail_status, workload)
            shift_seq += 1

    updated_staff = staff_df.copy()
    updated_staff["availability_status"] = [
        last_status_by_staff[int(sid)][0] for sid in updated_staff["id"]
    ]
    updated_staff["workload_score"] = [
        last_status_by_staff[int(sid)][1] for sid in updated_staff["id"]
    ]
    return updated_staff, pd.DataFrame(rows)


def _simulate_equipment_history(
    config: HospitalGenerationConfig,
    equipment_df: pd.DataFrame,
    occupancy_df: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate daily equipment availability and maintenance logs consistent with occupancy."""
    occ = occupancy_df.copy()
    occ["date"] = pd.to_datetime(occ["timestamp"], utc=True).dt.strftime("%Y-%m-%d")
    daily_occ = occ.groupby(["date", "department_code"], as_index=False)["occupancy_rate_pct"].mean()
    occ_lookup = {
        (row.date, row.department_code): float(row.occupancy_rate_pct)
        for row in daily_occ.itertuples(index=False)
    }

    rows: list[dict[str, Any]] = []
    rec_seq = 1
    maint_days_left: dict[int, int] = {int(eid): 0 for eid in equipment_df["id"]}
    final_state: dict[int, tuple[str, float]] = {}

    for day_idx in range(config.days):
        day_str = (config.start_datetime + timedelta(days=day_idx)).strftime("%Y-%m-%d")
        for eq in equipment_df.itertuples(index=False):
            eid = int(eq.id)
            if maint_days_left[eid] > 0:
                status = "maintenance"
                downtime_hours = 24
                util = 0.0
                maint_days_left[eid] -= 1
            elif rng.random() < config.equipment_maintenance_prob_per_day:
                status = "maintenance"
                downtime_hours = int(rng.integers(4, 24))
                util = 0.0
                maint_days_left[eid] = int(rng.integers(0, 2))
            else:
                dept_occ = occ_lookup.get((day_str, eq.department_code), 50.0)
                util = float(np.round(np.clip(dept_occ * rng.uniform(0.65, 1.10), 5.0, 98.0), 1))
                downtime_hours = 0
                if util >= 60.0:
                    status = "in_use"
                elif rng.random() < 0.12:
                    status = "reserved"
                else:
                    status = "available"

            rows.append(
                {
                    "record_id": rec_seq,
                    "date": day_str,
                    "equipment_id": eid,
                    "asset_tag": eq.asset_tag,
                    "equipment_type": eq.equipment_type,
                    "department_id": int(eq.department_id),
                    "department_code": eq.department_code,
                    "status": status,
                    "utilization_pct": util,
                    "downtime_hours": downtime_hours,
                    "is_available_for_use": status != "maintenance",
                }
            )
            final_state[eid] = (status, util)
            rec_seq += 1

    updated_eq = equipment_df.copy()
    updated_eq["status"] = [final_state[int(eid)][0] for eid in updated_eq["id"]]
    updated_eq["utilization_pct"] = [final_state[int(eid)][1] for eid in updated_eq["id"]]
    return updated_eq, pd.DataFrame(rows)


def _simulate_inventory_consumption(
    config: HospitalGenerationConfig,
    inventory_df: pd.DataFrame,
    occupancy_df: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate daily SKU consumption by department with stock balance conservation."""
    occ = occupancy_df.copy()
    occ["date"] = pd.to_datetime(occ["timestamp"], utc=True).dt.strftime("%Y-%m-%d")
    daily_stats = (
        occ.groupby(["date", "department_code"], as_index=False)
        .agg(
            mean_occupied=("occupied_beds", "mean"),
            daily_admissions=("admissions_count", "sum"),
        )
    )
    stats_lookup = {
        (row.date, row.department_code): (float(row.mean_occupied), int(row.daily_admissions))
        for row in daily_stats.itertuples(index=False)
    }

    stock_by_sku = {spec["sku"]: int(spec["initial_qty"]) for spec in INVENTORY_SPECS}
    spec_by_sku = {spec["sku"]: spec for spec in INVENTORY_SPECS}

    rows: list[dict[str, Any]] = []
    rec_seq = 1

    for day_idx in range(config.days):
        day_str = (config.start_datetime + timedelta(days=day_idx)).strftime("%Y-%m-%d")
        for spec in INVENTORY_SPECS:
            sku = spec["sku"]
            opening_stock = stock_by_sku[sku]

            dept_consumptions: list[tuple[int, str, int]] = []
            for dept in DEPARTMENT_SPECS:
                occ_beds, adm_cnt = stats_lookup.get((day_str, dept["code"]), (5.0, 2))
                expected = (
                    occ_beds * spec["per_occupied_bed_rate"]
                    + adm_cnt * spec["per_admission_rate"]
                )
                noise = rng.normal(1.0, config.inventory_consumption_noise_std)
                raw_consumed = max(0, int(round(expected * max(0.3, noise))))
                dept_consumptions.append((dept["id"], dept["code"], raw_consumed))

            # Cap total daily consumption to available opening stock + planned restock
            total_requested = sum(c for _, _, c in dept_consumptions)
            restock_qty = (
                int(spec["restock_qty"])
                if opening_stock <= int(spec["reorder_threshold"])
                else 0
            )
            max_consumable = opening_stock + restock_qty
            if total_requested > max_consumable and total_requested > 0:
                scale = max_consumable / total_requested
                dept_consumptions = [
                    (did, dcode, int(np.floor(c * scale)))
                    for did, dcode, c in dept_consumptions
                ]

            running_stock = opening_stock
            for idx, (did, dcode, consumed) in enumerate(dept_consumptions):
                dept_restock = restock_qty if idx == 0 else 0
                closing = running_stock + dept_restock - consumed
                rows.append(
                    {
                        "consumption_id": rec_seq,
                        "date": day_str,
                        "inventory_item_id": int(spec["id"]),
                        "sku": sku,
                        "department_id": did,
                        "department_code": dcode,
                        "opening_stock": running_stock,
                        "quantity_consumed": consumed,
                        "restocked_quantity": dept_restock,
                        "closing_stock": closing,
                        "unit": spec["unit"],
                        "reorder_triggered": closing <= int(spec["reorder_threshold"]),
                    }
                )
                running_stock = closing
                rec_seq += 1

            stock_by_sku[sku] = running_stock

    updated_inv = inventory_df.copy()
    updated_inv["quantity"] = [stock_by_sku[sku] for sku in updated_inv["sku"]]
    return updated_inv, pd.DataFrame(rows)


def validate_generated_datasets(datasets: dict[str, pd.DataFrame]) -> None:
    """Assert referential integrity, non-negativity, and capacity invariants."""
    depts = datasets["departments"]
    beds = datasets["beds"]
    patients = datasets["patients"]
    admissions = datasets["patient_admissions"]
    occ = datasets["bed_occupancy_history"]
    staff = datasets["staff_members"]
    shifts = datasets["staff_shift_history"]
    equipment = datasets["equipment_items"]
    eq_hist = datasets["equipment_availability_history"]
    inventory = datasets["inventory_items"]
    inv_hist = datasets["inventory_consumption_history"]

    dept_ids = set(depts["id"])
    dept_codes = set(depts["code"])
    assert beds["id"].is_unique and beds["bed_number"].is_unique
    assert set(beds["department_id"]).issubset(dept_ids)
    assert set(beds["department_code"]).issubset(dept_codes)

    assert patients["patient_id"].is_unique
    assert admissions["admission_id"].is_unique
    assert set(admissions["patient_id"]).issubset(set(patients["patient_id"]))
    assert set(admissions["department_code"]).issubset(dept_codes)

    admitted = admissions[~admissions["unmet_bed_demand"]]
    assert admitted["bed_id"].notna().all()
    assert (
        pd.to_datetime(admitted["discharge_timestamp"])
        > pd.to_datetime(admitted["admission_timestamp"])
    ).all()

    # Exact capacity and non-negativity invariant on every occupancy row
    for col in (
        "total_capacity",
        "occupied_beds",
        "available_beds",
        "reserved_beds",
        "maintenance_beds",
        "admissions_count",
        "discharges_count",
        "unmet_bed_demand",
    ):
        assert (occ[col] >= 0).all(), f"Negative count in {col}"

    accounted = (
        occ["occupied_beds"]
        + occ["available_beds"]
        + occ["reserved_beds"]
        + occ["maintenance_beds"]
    )
    assert (accounted == occ["total_capacity"]).all()
    assert (occ["occupied_beds"] <= occ["total_capacity"]).all()

    # Staff invariants
    assert staff["id"].is_unique and staff["employee_code"].is_unique
    assert (shifts["shift_duration_hours"] == 8).all()
    assert (
        (pd.to_datetime(shifts["shift_end_utc"]) - pd.to_datetime(shifts["shift_start_utc"]))
        == pd.Timedelta(hours=8)
    ).all()
    assert ((shifts["workload_score"] >= 0.0) & (shifts["workload_score"] <= 100.0)).all()

    # Equipment invariants
    assert equipment["id"].is_unique and equipment["asset_tag"].is_unique
    maint_rows = eq_hist[eq_hist["status"] == "maintenance"]
    assert (~maint_rows["is_available_for_use"]).all()

    # Inventory conservation invariants
    assert inventory["id"].is_unique and inventory["sku"].is_unique
    assert (inventory["quantity"] >= 0).all()
    assert (inv_hist["quantity_consumed"] >= 0).all()
    assert (inv_hist["closing_stock"] >= 0).all()
    expected_closing = (
        inv_hist["opening_stock"] + inv_hist["restocked_quantity"] - inv_hist["quantity_consumed"]
    )
    assert (inv_hist["closing_stock"] == expected_closing).all()


def generate_all_datasets(
    config: HospitalGenerationConfig | None = None,
    output_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Generate, validate, and write all synthetic hospital datasets to CSV."""
    cfg = config or HospitalGenerationConfig()
    target_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    faker = Faker("en_US")
    faker.seed_instance(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    departments_df = _build_departments_df(cfg)
    beds_df = _build_beds_df(cfg)
    staff_df = _build_staff_members_df(cfg, faker, rng)
    equipment_df = _build_equipment_df(cfg)
    inventory_df = _build_inventory_df(cfg)

    (
        beds_df,
        patients_df,
        admissions_df,
        occupancy_df,
        emergency_df,
        waiting_df,
    ) = _simulate_hospital_flow(cfg, beds_df, faker, rng)

    staff_df, staff_shifts_df = _simulate_staff_shifts(cfg, staff_df, occupancy_df, rng)
    equipment_df, eq_hist_df = _simulate_equipment_history(cfg, equipment_df, occupancy_df, rng)
    inventory_df, inv_hist_df = _simulate_inventory_consumption(cfg, inventory_df, occupancy_df, rng)

    datasets: dict[str, pd.DataFrame] = {
        "departments": departments_df,
        "beds": beds_df,
        "patients": patients_df,
        "patient_admissions": admissions_df,
        "bed_occupancy_history": occupancy_df,
        "staff_members": staff_df,
        "staff_shift_history": staff_shifts_df,
        "equipment_items": equipment_df,
        "equipment_availability_history": eq_hist_df,
        "inventory_items": inventory_df,
        "inventory_consumption_history": inv_hist_df,
        "emergency_demand_history": emergency_df,
        "waiting_time_observations": waiting_df,
    }

    validate_generated_datasets(datasets)

    for name, df in datasets.items():
        df.to_csv(target_dir / f"{name}.csv", index=False)

    return datasets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic hospital operational datasets.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--days", type=int, default=365, help="Historical simulation days.")
    parser.add_argument("--start-date", type=str, default="2025-12-08", help="UTC start date (YYYY-MM-DD).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for raw CSV outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = HospitalGenerationConfig(
        seed=args.seed,
        days=args.days,
        start_date=args.start_date,
    )
    datasets = generate_all_datasets(config=config, output_dir=args.output_dir)
    print(f"Generated {len(datasets)} synthetic datasets in {args.output_dir} (seed={config.seed}, days={config.days}):")
    for name, df in datasets.items():
        print(f"  - {name}.csv: {len(df)} rows, {len(df.columns)} columns")


if __name__ == "__main__":
    main()
