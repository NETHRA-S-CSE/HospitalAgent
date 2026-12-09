"""Pydantic v2 schema exports for HospitalAgent."""

from backend.schemas.approvals import (
    ApprovalActionRead,
    ApprovalDecision,
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    AuditLogRead,
    BedBookingRequestCreate,
)
from backend.schemas.auth import (
    AuthCapabilities,
    AuthProfileResponse,
    UpdateUserRoleRequest,
    UserRoleAssignmentRead,
    UserRoleName,
)
from backend.schemas.bed import BedCreate, BedRead, BedUpdate
from backend.schemas.department import (
    DepartmentCreate,
    DepartmentRead,
    DepartmentSummary,
    DepartmentUpdate,
)
from backend.schemas.equipment import EquipmentCreate, EquipmentRead, EquipmentUpdate
from backend.schemas.inventory import InventoryCreate, InventoryRead, InventoryUpdate
from backend.schemas.overview import HospitalOverviewResponse
from backend.schemas.staff import StaffCreate, StaffRead, StaffUpdate

__all__ = [
    "ApprovalActionRead",
    "ApprovalDecision",
    "ApprovalDecisionRequest",
    "ApprovalDecisionResponse",
    "AuditLogRead",
    "BedCreate",
    "BedRead",
    "BedUpdate",
    "DepartmentCreate",
    "DepartmentRead",
    "DepartmentSummary",
    "DepartmentUpdate",
    "EquipmentCreate",
    "EquipmentRead",
    "EquipmentUpdate",
    "HospitalOverviewResponse",
    "InventoryCreate",
    "InventoryRead",
    "InventoryUpdate",
    "StaffCreate",
    "StaffRead",
    "StaffUpdate",
]
