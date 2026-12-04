"""Internal enumerations for HospitalAgent.

Resource status values follow the current provisional backend schemas.
Workflow values are internal to Member 1 and are not final API contracts.
"""

from enum import StrEnum


class AgentName(StrEnum):
    BED = "bed_agent"
    STAFF = "staff_agent"
    EMERGENCY = "emergency_agent"
    INVENTORY = "inventory_agent"
    EQUIPMENT = "equipment_agent"
    PATIENT_FLOW = "patient_flow_agent"
    ORCHESTRATOR = "orchestrator"


class EventType(StrEnum):
    RESOURCE_CHECK = "resource_check"
    BED_SHORTAGE = "bed_shortage"
    STAFF_SHORTAGE = "staff_shortage"
    EMERGENCY_SURGE = "emergency_surge"
    INVENTORY_ALERT = "inventory_alert"
    EQUIPMENT_ALERT = "equipment_alert"
    PATIENT_FLOW_ALERT = "patient_flow_alert"


class BedStatus(StrEnum):
    AVAILABLE = "available"
    OCCUPIED = "occupied"
    RESERVED = "reserved"
    MAINTENANCE = "maintenance"


class StaffStatus(StrEnum):
    AVAILABLE = "available"
    ON_DUTY = "on_duty"
    BUSY = "busy"
    OFF_DUTY = "off_duty"
    ON_LEAVE = "on_leave"


class StaffShift(StrEnum):
    DAY = "day"
    EVENING = "evening"
    NIGHT = "night"


class EquipmentStatus(StrEnum):
    AVAILABLE = "available"
    IN_USE = "in_use"
    MAINTENANCE = "maintenance"
    RESERVED = "reserved"


class WorkflowStatus(StrEnum):
    INITIALIZED = "initialized"
    ANALYZING = "analyzing"
    AWAITING_APPROVAL = "awaiting_approval"
    APPROVED_PENDING_BACKEND_VALIDATION = (
        "approved_pending_backend_validation"
    )
    REJECTED = "rejected"
    NO_ACTION_REQUIRED = "no_action_required"
    REPLANNING = "replanning"
    COMPLETED = "completed"
    FAILED = "failed"


class FindingSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class DataSource(StrEnum):
    SYNTHETIC_MOCK = "synthetic_mock"
    BACKEND = "backend"
    INTELLIGENCE = "intelligence"


class FindingStatus(StrEnum):
    SUCCESS = "success"
    INSUFFICIENT_DATA = "insufficient_data"
    INFEASIBLE = "infeasible"
    FAILED = "failed"


class ApprovalStatus(StrEnum):
    NOT_REQUESTED = "not_requested"
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
