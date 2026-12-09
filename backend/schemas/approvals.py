"""Pydantic v2 schemas for HospitalAgent approvals and audit logs (provisional)."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ApprovalDecision = Literal["approve", "reject"]
RequestPriority = Literal["routine", "urgent", "emergency"]


class ApprovalActionRead(BaseModel):
    """Response schema for a proposed agent/resource approval action."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    plan_reference: str
    requested_by_agent: str
    action_type: str
    summary: str
    reasoning: str | None = None
    proposed_payload: dict[str, Any]
    status: str
    reviewed_by: str | None = None
    review_note: str | None = None
    created_at: datetime
    reviewed_at: datetime | None = None


class BedBookingRequestCreate(BaseModel):
    """Payload for an authenticated user submitting a bed booking/reallocation request."""

    bed_number: str = Field(..., min_length=2, max_length=32)
    target_status: Literal["reserved", "occupied"] = "reserved"
    priority: RequestPriority = "routine"
    reason: str = Field(..., min_length=5, max_length=500)


class ApprovalDecisionRequest(BaseModel):
    """Payload for an authorized human approve/reject decision."""

    decision: ApprovalDecision
    reviewed_by: str | None = Field(default=None, max_length=120)
    review_note: str = Field(..., min_length=3, max_length=1000)


class AuditLogRead(BaseModel):
    """Response schema for an immutable audit log entry."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    actor: str
    action_type: str
    entity_type: str
    entity_id: str
    details: dict[str, Any]
    created_at: datetime


class ApprovalDecisionResponse(BaseModel):
    """Response returned after processing an approval decision and audit entry."""

    approval: ApprovalActionRead
    audit_log: AuditLogRead
    revalidation_passed: bool
    executed: bool
    contract_status: str = "provisional"

