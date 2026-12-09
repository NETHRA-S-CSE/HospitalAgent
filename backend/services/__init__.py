"""Service package exports for HospitalAgent."""

from backend.services.approval_service import (
    create_bed_booking_request,
    list_approval_actions,
    list_audit_logs,
    process_approval_decision,
)
from backend.services.bed_service import get_bed_by_id, list_beds
from backend.services.equipment_service import get_equipment_by_id, list_equipment
from backend.services.inventory_service import get_inventory_item_by_id, list_inventory
from backend.services.overview_service import get_hospital_overview
from backend.services.staff_service import get_staff_by_id, list_staff

__all__ = [
    "get_bed_by_id",
    "get_equipment_by_id",
    "get_hospital_overview",
    "get_inventory_item_by_id",
    "get_staff_by_id",
    "list_approval_actions",
    "list_audit_logs",
    "list_beds",
    "list_equipment",
    "list_inventory",
    "list_staff",
    "process_approval_decision",
]
