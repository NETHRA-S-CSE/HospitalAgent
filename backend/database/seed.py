"""Idempotent synthetic operational seed data for HospitalAgent (Milestone 4).

Generates non-confidential synthetic operational records for local development
and testing. Running `seed_database` multiple times will not duplicate records
and will never delete existing data.

Usage:
    python -m backend.database.seed
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database.connection import SessionLocal
from backend.database.models import (
    ApprovalAction,
    Bed,
    Department,
    EquipmentItem,
    InventoryItem,
    StaffMember,
)

DEPARTMENTS_SEED = (
    {"code": "ER", "name": "Emergency", "floor": "Floor 1"},
    {"code": "MED", "name": "General Medicine", "floor": "Floor 2"},
    {"code": "ICU", "name": "ICU", "floor": "Floor 3"},
    {"code": "SURG", "name": "Surgery", "floor": "Floor 4"},
    {"code": "PED", "name": "Pediatrics", "floor": "Floor 2"},
)

BEDS_SEED = (
    {"bed_number": "ER-101", "department_code": "ER", "ward_type": "emergency", "status": "occupied", "is_critical": True},
    {"bed_number": "ER-102", "department_code": "ER", "ward_type": "emergency", "status": "available", "is_critical": False},
    {"bed_number": "ER-103", "department_code": "ER", "ward_type": "emergency", "status": "reserved", "is_critical": False},
    {"bed_number": "MED-201", "department_code": "MED", "ward_type": "general", "status": "occupied", "is_critical": False},
    {"bed_number": "MED-202", "department_code": "MED", "ward_type": "general", "status": "available", "is_critical": False},
    {"bed_number": "MED-203", "department_code": "MED", "ward_type": "general", "status": "available", "is_critical": False},
    {"bed_number": "MED-204", "department_code": "MED", "ward_type": "general", "status": "maintenance", "is_critical": False},
    {"bed_number": "ICU-301", "department_code": "ICU", "ward_type": "icu", "status": "occupied", "is_critical": True},
    {"bed_number": "ICU-302", "department_code": "ICU", "ward_type": "icu", "status": "occupied", "is_critical": True},
    {"bed_number": "ICU-303", "department_code": "ICU", "ward_type": "icu", "status": "available", "is_critical": True},
    {"bed_number": "SURG-401", "department_code": "SURG", "ward_type": "surgical", "status": "occupied", "is_critical": True},
    {"bed_number": "SURG-402", "department_code": "SURG", "ward_type": "surgical", "status": "reserved", "is_critical": False},
    {"bed_number": "SURG-403", "department_code": "SURG", "ward_type": "surgical", "status": "available", "is_critical": False},
    {"bed_number": "PED-211", "department_code": "PED", "ward_type": "pediatric", "status": "available", "is_critical": False},
    {"bed_number": "PED-212", "department_code": "PED", "ward_type": "pediatric", "status": "occupied", "is_critical": False},
)

STAFF_SEED = (
    {"employee_code": "DOC-101", "full_name": "Dr. Synthetic Physician 1", "role": "doctor", "department_code": "ER", "shift": "day", "availability_status": "on_duty", "workload_score": 78.0},
    {"employee_code": "DOC-102", "full_name": "Dr. Synthetic Physician 2", "role": "doctor", "department_code": "ICU", "shift": "day", "availability_status": "available", "workload_score": 52.0},
    {"employee_code": "DOC-103", "full_name": "Dr. Synthetic Physician 3", "role": "doctor", "department_code": "SURG", "shift": "evening", "availability_status": "on_duty", "workload_score": 68.5},
    {"employee_code": "DOC-104", "full_name": "Dr. Synthetic Physician 4", "role": "doctor", "department_code": "MED", "shift": "day", "availability_status": "available", "workload_score": 45.0},
    {"employee_code": "DOC-105", "full_name": "Dr. Synthetic Physician 5", "role": "doctor", "department_code": "PED", "shift": "night", "availability_status": "available", "workload_score": 35.0},
    {"employee_code": "NRS-201", "full_name": "Nurse Synthetic Staff 1", "role": "nurse", "department_code": "ER", "shift": "day", "availability_status": "busy", "workload_score": 84.0},
    {"employee_code": "NRS-202", "full_name": "Nurse Synthetic Staff 2", "role": "nurse", "department_code": "ICU", "shift": "day", "availability_status": "on_duty", "workload_score": 74.0},
    {"employee_code": "NRS-203", "full_name": "Nurse Synthetic Staff 3", "role": "nurse", "department_code": "MED", "shift": "evening", "availability_status": "available", "workload_score": 40.0},
    {"employee_code": "NRS-204", "full_name": "Nurse Synthetic Staff 4", "role": "nurse", "department_code": "SURG", "shift": "day", "availability_status": "available", "workload_score": 50.0},
    {"employee_code": "NRS-205", "full_name": "Nurse Synthetic Staff 5", "role": "nurse", "department_code": "PED", "shift": "day", "availability_status": "on_leave", "workload_score": 0.0},
    {"employee_code": "SUP-301", "full_name": "Support Synthetic Staff 1", "role": "support", "department_code": "ER", "shift": "day", "availability_status": "available", "workload_score": 30.0},
    {"employee_code": "SUP-302", "full_name": "Support Synthetic Staff 2", "role": "support", "department_code": "MED", "shift": "night", "availability_status": "available", "workload_score": 25.0},
)

INVENTORY_SEED = (
    {"sku": "SUP-GLV-001", "name": "Nitrile Examination Gloves", "category": "ppe", "quantity": 450, "reorder_threshold": 150, "unit": "boxes"},
    {"sku": "SUP-MSK-002", "name": "N95 Respirator Masks", "category": "ppe", "quantity": 40, "reorder_threshold": 50, "unit": "boxes"},
    {"sku": "SUP-SYR-003", "name": "Sterile Syringes 10ml", "category": "consumables", "quantity": 600, "reorder_threshold": 200, "unit": "units"},
    {"sku": "SUP-IVF-004", "name": "IV Normal Saline 0.9% (500ml)", "category": "iv_fluids", "quantity": 18, "reorder_threshold": 30, "unit": "bags"},
    {"sku": "SUP-SUT-005", "name": "Absorbable Surgical Sutures", "category": "surgical", "quantity": 95, "reorder_threshold": 40, "unit": "packs"},
    {"sku": "SUP-OXY-006", "name": "Adult Oxygen Face Masks", "category": "respiratory", "quantity": 25, "reorder_threshold": 25, "unit": "units"},
    {"sku": "SUP-SAN-007", "name": "Alcohol Hand Sanitizer (500ml)", "category": "hygiene", "quantity": 110, "reorder_threshold": 35, "unit": "bottles"},
    {"sku": "SUP-BCT-008", "name": "Vacuum Blood Collection Tubes", "category": "diagnostics", "quantity": 320, "reorder_threshold": 100, "unit": "tubes"},
)

EQUIPMENT_SEED = (
    {"asset_tag": "EQ-VENT-001", "name": "ICU Mechanical Ventilator A1", "department_code": "ICU", "status": "in_use", "utilization_pct": 88.0},
    {"asset_tag": "EQ-VENT-002", "name": "ICU Mechanical Ventilator A2", "department_code": "ICU", "status": "available", "utilization_pct": 22.0},
    {"asset_tag": "EQ-VENT-003", "name": "Emergency Transport Ventilator E1", "department_code": "ER", "status": "available", "utilization_pct": 35.0},
    {"asset_tag": "EQ-WCH-001", "name": "Standard Patient Wheelchair W1", "department_code": "ER", "status": "available", "utilization_pct": 40.0},
    {"asset_tag": "EQ-WCH-002", "name": "Standard Patient Wheelchair W2", "department_code": "MED", "status": "in_use", "utilization_pct": 65.0},
    {"asset_tag": "EQ-MON-001", "name": "Multi-Parameter Patient Monitor M1", "department_code": "ICU", "status": "in_use", "utilization_pct": 92.0},
    {"asset_tag": "EQ-MON-002", "name": "Multi-Parameter Patient Monitor M2", "department_code": "SURG", "status": "available", "utilization_pct": 18.0},
    {"asset_tag": "EQ-MON-003", "name": "Pediatric Patient Monitor M3", "department_code": "PED", "status": "maintenance", "utilization_pct": 0.0},
    {"asset_tag": "EQ-INF-001", "name": "Smart Infusion Pump P1", "department_code": "MED", "status": "available", "utilization_pct": 30.0},
    {"asset_tag": "EQ-INF-002", "name": "Smart Infusion Pump P2", "department_code": "SURG", "status": "in_use", "utilization_pct": 75.0},
)

APPROVAL_SEED = (
    {
        "plan_reference": "PLAN-SYNTH-001",
        "requested_by_agent": "bed_agent",
        "action_type": "bed_reallocation_proposal",
        "summary": "Reserve MED-202 as overflow step-down bed for Emergency triage",
        "reasoning": "Synthetic seed sample: ER occupancy is elevated while MED has available capacity.",
        "proposed_payload": {"bed_number": "MED-202", "target_status": "reserved"},
        "status": "pending",
    },
)


def seed_database(db: Session) -> dict[str, int]:
    """Insert synthetic operational records idempotently and return insert counts."""
    inserted = {
        "departments": 0,
        "beds": 0,
        "staff_members": 0,
        "inventory_items": 0,
        "equipment_items": 0,
        "approval_actions": 0,
    }

    try:
        # 1. Departments
        existing_depts = {
            dept.code: dept for dept in db.scalars(select(Department)).all()
        }
        for dept_data in DEPARTMENTS_SEED:
            if dept_data["code"] not in existing_depts:
                dept = Department(**dept_data)
                db.add(dept)
                db.flush()
                existing_depts[dept.code] = dept
                inserted["departments"] += 1

        # 2. Beds
        existing_beds = set(db.scalars(select(Bed.bed_number)).all())
        for bed_data in BEDS_SEED:
            if bed_data["bed_number"] not in existing_beds:
                dept = existing_depts[bed_data["department_code"]]
                db.add(
                    Bed(
                        bed_number=bed_data["bed_number"],
                        department_id=dept.id,
                        ward_type=bed_data["ward_type"],
                        status=bed_data["status"],
                        is_critical=bed_data["is_critical"],
                    )
                )
                inserted["beds"] += 1

        # 3. Staff Members
        existing_staff = set(db.scalars(select(StaffMember.employee_code)).all())
        for staff_data in STAFF_SEED:
            if staff_data["employee_code"] not in existing_staff:
                dept = existing_depts[staff_data["department_code"]]
                db.add(
                    StaffMember(
                        employee_code=staff_data["employee_code"],
                        full_name=staff_data["full_name"],
                        role=staff_data["role"],
                        department_id=dept.id,
                        shift=staff_data["shift"],
                        availability_status=staff_data["availability_status"],
                        workload_score=staff_data["workload_score"],
                    )
                )
                inserted["staff_members"] += 1

        # 4. Inventory Items
        existing_skus = set(db.scalars(select(InventoryItem.sku)).all())
        for item_data in INVENTORY_SEED:
            if item_data["sku"] not in existing_skus:
                db.add(InventoryItem(**item_data))
                inserted["inventory_items"] += 1

        # 5. Equipment Items
        existing_tags = set(db.scalars(select(EquipmentItem.asset_tag)).all())
        for equip_data in EQUIPMENT_SEED:
            if equip_data["asset_tag"] not in existing_tags:
                dept = existing_depts.get(equip_data["department_code"])
                db.add(
                    EquipmentItem(
                        asset_tag=equip_data["asset_tag"],
                        name=equip_data["name"],
                        department_id=dept.id if dept else None,
                        status=equip_data["status"],
                        utilization_pct=equip_data["utilization_pct"],
                    )
                )
                inserted["equipment_items"] += 1

        # 6. Sample pending approval action
        existing_plans = set(db.scalars(select(ApprovalAction.plan_reference)).all())
        for plan_data in APPROVAL_SEED:
            if plan_data["plan_reference"] not in existing_plans:
                db.add(ApprovalAction(**plan_data))
                inserted["approval_actions"] += 1

        db.commit()
        return inserted
    except Exception:
        db.rollback()
        raise


def main() -> None:
    """CLI entry point for seeding the configured database."""
    with SessionLocal() as session:
        counts = seed_database(session)
        print("Synthetic seed completed:", counts)


if __name__ == "__main__":
    main()
