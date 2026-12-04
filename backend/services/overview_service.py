"""Service layer for computing HospitalAgent overview KPIs from PostgreSQL."""

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from backend.database.models import (
    ApprovalAction,
    Bed,
    Department,
    EquipmentItem,
    InventoryItem,
    StaffMember,
)
from backend.schemas.overview import HospitalOverviewResponse


def get_hospital_overview(db: Session) -> HospitalOverviewResponse:
    """Compute operational KPIs directly from current database records."""
    total_departments = db.scalar(select(func.count(Department.id))) or 0

    bed_counts = db.execute(
        select(
            func.count(Bed.id),
            func.coalesce(func.sum(case((Bed.status == "available", 1), else_=0)), 0),
            func.coalesce(func.sum(case((Bed.status == "occupied", 1), else_=0)), 0),
            func.coalesce(func.sum(case((Bed.status == "reserved", 1), else_=0)), 0),
            func.coalesce(func.sum(case((Bed.status == "maintenance", 1), else_=0)), 0),
        )
    ).one()
    total_beds, available_beds, occupied_beds, reserved_beds, maintenance_beds = (
        int(val) for val in bed_counts
    )
    occupancy_rate = (
        round((occupied_beds / total_beds) * 100.0, 2) if total_beds > 0 else 0.0
    )

    staff_counts = db.execute(
        select(
            func.count(StaffMember.id),
            func.coalesce(
                func.sum(case((StaffMember.availability_status == "available", 1), else_=0)),
                0,
            ),
        )
    ).one()
    total_staff, available_staff = (int(val) for val in staff_counts)

    inventory_counts = db.execute(
        select(
            func.count(InventoryItem.id),
            func.coalesce(
                func.sum(
                    case(
                        (InventoryItem.quantity <= InventoryItem.reorder_threshold, 1),
                        else_=0,
                    )
                ),
                0,
            ),
        )
    ).one()
    total_inventory_items, low_stock_inventory_count = (int(val) for val in inventory_counts)

    equipment_counts = db.execute(
        select(
            func.count(EquipmentItem.id),
            func.coalesce(
                func.sum(case((EquipmentItem.status == "available", 1), else_=0)), 0
            ),
            func.coalesce(
                func.sum(case((EquipmentItem.status == "maintenance", 1), else_=0)), 0
            ),
        )
    ).one()
    total_equipment, available_equipment, maintenance_equipment = (
        int(val) for val in equipment_counts
    )

    pending_approvals = int(
        db.scalar(
            select(func.count(ApprovalAction.id)).where(
                ApprovalAction.status == "pending"
            )
        )
        or 0
    )

    return HospitalOverviewResponse(
        total_departments=int(total_departments),
        total_beds=total_beds,
        available_beds=available_beds,
        occupied_beds=occupied_beds,
        reserved_beds=reserved_beds,
        maintenance_beds=maintenance_beds,
        bed_occupancy_rate_pct=occupancy_rate,
        total_staff=total_staff,
        available_staff=available_staff,
        total_inventory_items=total_inventory_items,
        low_stock_inventory_count=low_stock_inventory_count,
        total_equipment=total_equipment,
        available_equipment=available_equipment,
        maintenance_equipment=maintenance_equipment,
        pending_approvals=pending_approvals,
    )
