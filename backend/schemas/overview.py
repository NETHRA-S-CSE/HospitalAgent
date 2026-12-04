"""Pydantic v2 schemas for the HospitalAgent overview KPIs (provisional)."""

from pydantic import BaseModel


class HospitalOverviewResponse(BaseModel):
    """Provisional operational KPI summary computed from database records."""

    total_departments: int
    total_beds: int
    available_beds: int
    occupied_beds: int
    reserved_beds: int
    maintenance_beds: int
    bed_occupancy_rate_pct: float
    total_staff: int
    available_staff: int
    total_inventory_items: int
    low_stock_inventory_count: int
    total_equipment: int
    available_equipment: int
    maintenance_equipment: int
    pending_approvals: int
    contract_status: str = "provisional"
