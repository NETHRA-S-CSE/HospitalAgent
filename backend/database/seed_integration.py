"""Idempotent integration extension & synthetic UTC history seeder (Stages 2–8).

Populates missing Stage 2 extension tables (`department_extensions`,
`bed_extensions`, `staff_extensions`, `equipment_extensions`) for existing
operational resources and seeds rolling UTC synthetic history (`is_synthetic=True`)
into `bed_occupancy_history`, `staff_shift_history`, and
`inventory_consumption_history` so Member 2 XGBoost forecasting and Member 1
BedAgent/StaffAgent work live without altering the 15-bed/12-staff/10-equipment
operational core seed.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import sin

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database.connection import SessionLocal
from backend.database.integration_models import (
    BedExtension,
    BedOccupancyHistory,
    DepartmentExtension,
    EquipmentExtension,
    InventoryConsumptionHistory,
    StaffExtension,
    StaffShiftHistory,
)
from backend.database.models import Bed, Department, EquipmentItem, InventoryItem, StaffMember

WARD_TYPE_MAP = {
    "ER": "emergency",
    "MED": "general",
    "ICU": "icu",
    "SURG": "surgical",
    "PED": "pediatric",
}

ASSET_PREFIX_TO_TYPE = {
    "VENT": "ventilator",
    "MON": "patient_monitor",
    "INF": "infusion_pump",
    "WCH": "wheelchair",
}

ROLE_QUALIFICATIONS = {
    "doctor": ["acls", "emergency_triage", "icu_cert"],
    "nurse": ["triage", "acls", "icu_cert"],
    "support": ["bls", "patient_transport"],
}


def seed_extensions_idempotent(db: Session, *, now_utc: datetime) -> dict[str, int]:
    """Ensure Stage 2 extension rows exist for all seeded departments, beds, staff, equipment."""
    depts = list(db.scalars(select(Department)).all())
    all_dept_codes = sorted(d.code.strip().upper() for d in depts)
    counts = {"departments": 0, "beds": 0, "staff": 0, "equipment": 0}

    existing_depts = {ext.department_id for ext in db.scalars(select(DepartmentExtension)).all()}
    for dept in depts:
        if dept.id not in existing_depts:
            code = dept.code.strip().upper()
            db.add(DepartmentExtension(department_id=dept.id, ward_type=WARD_TYPE_MAP.get(code, "general")))
            counts["departments"] += 1

    existing_beds = {ext.bed_id for ext in db.scalars(select(BedExtension)).all()}
    for bed in db.scalars(select(Bed)).all():
        if bed.id not in existing_beds:
            db.add(BedExtension(bed_id=bed.id))
            counts["beds"] += 1

    existing_staff = {ext.staff_id for ext in db.scalars(select(StaffExtension)).all()}
    for staff in db.scalars(select(StaffMember)).all():
        if staff.id not in existing_staff:
            role_norm = staff.role.strip().lower()
            db.add(
                StaffExtension(
                    staff_id=staff.id,
                    qualifications=ROLE_QUALIFICATIONS.get(role_norm, ["bls"]),
                    confirmed_available=(staff.availability_status.strip().lower() != "on_leave"),
                    hours_worked_week_to_date=16.0,
                    max_weekly_hours=48.0,
                    last_shift_end_utc=now_utc - timedelta(hours=16),
                    allowed_departments=all_dept_codes,
                )
            )
            counts["staff"] += 1

    existing_equip = {ext.equipment_id for ext in db.scalars(select(EquipmentExtension)).all()}
    for eq in db.scalars(select(EquipmentItem)).all():
        if eq.id not in existing_equip:
            prefix = eq.asset_tag.split("-")[1] if "-" in eq.asset_tag else ""
            eq_type = ASSET_PREFIX_TO_TYPE.get(prefix, "patient_monitor")
            db.add(
                EquipmentExtension(
                    equipment_id=eq.id,
                    equipment_type=eq_type,
                    is_portable=True,
                    transfer_setup_mins=10,
                    allowed_transfer_departments=all_dept_codes,
                )
            )
            counts["equipment"] += 1

    db.flush()
    return counts


def seed_synthetic_history_window(db: Session, *, now_utc: datetime | None = None) -> dict[str, int]:
    """Seed rolling UTC synthetic history window ending at now_utc across all departments & SKUs."""
    ref_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(
        minute=0, second=0, microsecond=0
    )
    depts = list(db.scalars(select(Department).order_by(Department.code.asc())).all())
    if not depts:
        raise RuntimeError("Departments must be seeded first (python -m backend.database.seed).")

    ext_counts = seed_extensions_idempotent(db, now_utc=ref_utc)

    # 1. Seed 36 days (864 hours) of UTC hourly bed occupancy history per department
    hours_total = 36 * 24
    start_hour = ref_utc - timedelta(hours=hours_total - 1)
    existing_occ = {
        (row_dept, ts.astimezone(timezone.utc) if ts.tzinfo else ts.replace(tzinfo=timezone.utc))
        for row_dept, ts in db.execute(
            select(BedOccupancyHistory.department_code, BedOccupancyHistory.timestamp)
        ).all()
    }

    occ_added = 0
    for dept in depts:
        code = dept.code.strip().upper()
        elevated = code in {"ER", "ICU"}
        cap = 20 if elevated else 25
        for h_idx in range(hours_total):
            ts = start_hour + timedelta(hours=h_idx)
            if (code, ts) in existing_occ:
                continue
            wave = sin((h_idx % 24) / 24.0 * 6.283)
            occ = (17 if elevated else 15) + (2 if wave > 0.35 else 0)
            occ = min(cap - 1, max(1, occ))
            avail = cap - occ - 1
            reserved = 1
            maint = 0
            db.add(
                BedOccupancyHistory(
                    timestamp=ts,
                    department_id=dept.id,
                    department_code=code,
                    total_capacity=cap,
                    occupied_beds=occ,
                    available_beds=avail,
                    reserved_beds=reserved,
                    maintenance_beds=maint,
                    occupancy_rate_pct=round(occ / cap * 100.0, 2),
                    admissions_count=4 if elevated else 2,
                    discharges_count=2,
                    unmet_bed_demand=2 if elevated and h_idx >= hours_total - 24 else 0,
                    emergency_arrivals_count=4 if elevated else 1,
                    is_weekend=ts.weekday() >= 5,
                    surge_active=elevated and (h_idx >= hours_total - 12),
                    data_source="synthetic_dataset",
                    is_synthetic=True,
                )
            )
            occ_added += 1

    # 2. Seed 30 completed 8-hour UTC shifts aligned to 07:00, 15:00, 23:00 UTC across all depts/roles
    shifted_hour = (ref_utc.hour - 7) % 24
    latest_shift_end = ref_utc - timedelta(hours=(shifted_hour % 8))
    shift_names = {7: "day", 15: "evening", 23: "night"}
    existing_shifts = {
        (
            s_start.astimezone(timezone.utc) if s_start.tzinfo else s_start.replace(tzinfo=timezone.utc),
            emp,
        )
        for s_start, emp in db.execute(
            select(StaffShiftHistory.shift_start_utc, StaffShiftHistory.employee_code)
        ).all()
    }

    shifts_added = 0
    for dept in depts:
        code = dept.code.strip().upper()
        for shift_idx in range(30):
            s_end = latest_shift_end - timedelta(hours=shift_idx * 8)
            s_start = s_end - timedelta(hours=8)
            shift_cat = shift_names[s_start.hour]
            for r_idx, role in enumerate(("doctor", "nurse", "support")):
                emp_code = f"SIM-{code[:2]}-{role[:3].upper()}-{r_idx + 1}"
                if (s_start, emp_code) in existing_shifts:
                    continue
                db.add(
                    StaffShiftHistory(
                        shift_date=s_start.date(),
                        department_id=dept.id,
                        department_code=code,
                        employee_code=emp_code,
                        role=role,
                        shift=shift_cat,
                        shift_start_utc=s_start,
                        shift_end_utc=s_end,
                        shift_duration_hours=8.0,
                        availability_status="on_duty",
                        is_absent=False,
                        workload_score=84.0 if code in {"ER", "ICU"} else 62.0,
                        patients_assigned=5 if code in {"ER", "ICU"} else 3,
                        data_source="synthetic_dataset",
                        is_synthetic=True,
                    )
                )
                shifts_added += 1

    # 3. Seed 35 consecutive UTC daily rows across all 8 inventory SKUs and 5 departments
    inv_items = list(db.scalars(select(InventoryItem).order_by(InventoryItem.sku.asc())).all())
    start_day = ref_utc.date() - timedelta(days=34)
    existing_inv = set(
        db.execute(
            select(
                InventoryConsumptionHistory.date,
                InventoryConsumptionHistory.sku,
                InventoryConsumptionHistory.department_code,
            )
        ).all()
    )
    inv_added = 0
    for item in inv_items:
        for day_off in range(35):
            d_val = start_day + timedelta(days=day_off)
            for dept in depts:
                code = dept.code.strip().upper()
                if (d_val, item.sku, code) in existing_inv:
                    continue
                opening = max(item.reorder_threshold * 3, item.quantity)
                consumed = 10 if code in {"ER", "ICU"} else 6
                restock = 30 if day_off % 7 == 0 else 0
                closing = max(0, opening - consumed + restock)
                db.add(
                    InventoryConsumptionHistory(
                        date=d_val,
                        department_id=dept.id,
                        department_code=code,
                        inventory_item_id=item.id,
                        sku=item.sku,
                        opening_stock=opening,
                        quantity_consumed=consumed,
                        restocked_quantity=restock,
                        closing_stock=closing,
                        unit=item.unit,
                        reorder_triggered=closing <= item.reorder_threshold,
                        data_source="synthetic_dataset",
                        is_synthetic=True,
                    )
                )
                inv_added += 1

    db.commit()
    return {
        "extensions_added": sum(ext_counts.values()),
        "bed_occupancy_rows_added": occ_added,
        "staff_shift_rows_added": shifts_added,
        "inventory_history_rows_added": inv_added,
    }


def main() -> None:
    with SessionLocal() as db:
        summary = seed_synthetic_history_window(db)
        print("Integration seed complete (is_synthetic=True):", summary)


if __name__ == "__main__":
    main()
