"""Provisional REST routes for human-in-the-loop approvals, booking requests, and audit logs."""

from typing import Literal

from fastapi import APIRouter, Depends, Query, status as http_status
from sqlalchemy.orm import Session

from backend.auth.dependencies import ALLOWED_ROLES, AuthenticatedUser, require_roles
from backend.database.connection import get_db
from backend.routes.ws import build_overview_event
from backend.schemas.approvals import (
    ApprovalActionRead,
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    AuditLogRead,
    BedBookingRequestCreate,
)
from backend.services.approval_service import (
    create_bed_booking_request,
    list_approval_actions,
    list_audit_logs,
    process_approval_decision,
)
from backend.services.ws_manager import ws_manager

router = APIRouter(prefix="/api/v1", tags=["Approvals & Audit (Provisional)"])

ApprovalStatusFilter = Literal["pending", "approved", "rejected"]


@router.get("/approvals", response_model=list[ApprovalActionRead])
def read_approvals(
    status: ApprovalStatusFilter | None = Query(
        default=None, description="Filter approval actions by status"
    ),
    current_user: AuthenticatedUser = Depends(
        require_roles("coordinator", "operations_manager", "admin")
    ),
    db: Session = Depends(get_db),
) -> list[ApprovalActionRead]:
    """List approval actions (coordinators see own requests; managers/admins see all)."""
    return list_approval_actions(db, status=status, current_user=current_user)


@router.post(
    "/approvals",
    response_model=ApprovalActionRead,
    status_code=http_status.HTTP_201_CREATED,
)
async def submit_bed_booking_request(
    payload: BedBookingRequestCreate,
    current_user: AuthenticatedUser = Depends(
        require_roles("coordinator", "operations_manager", "admin")
    ),
    db: Session = Depends(get_db),
) -> ApprovalActionRead:
    """Submit a pending bed booking/reallocation request for admin review."""
    approval = create_bed_booking_request(db, payload=payload, requester=current_user)
    await ws_manager.broadcast_json(build_overview_event())
    return approval


@router.post(
    "/approvals/{approval_id}/decision",
    response_model=ApprovalDecisionResponse,
)
async def decide_approval(
    approval_id: int,
    payload: ApprovalDecisionRequest,
    current_user: AuthenticatedUser = Depends(require_roles("operations_manager", "admin")),
    db: Session = Depends(get_db),
) -> ApprovalDecisionResponse:
    """Approve or reject a pending proposal (operations_manager/admin only)."""
    approval, audit, revalidation_passed, executed = process_approval_decision(
        db,
        approval_id=approval_id,
        payload=payload,
        actor_user=current_user,
    )
    if executed:
        await ws_manager.broadcast_json(build_overview_event())
    return ApprovalDecisionResponse(
        approval=approval,
        audit_log=audit,
        revalidation_passed=revalidation_passed,
        executed=executed,
    )


@router.get("/audit-logs", response_model=list[AuditLogRead])
def read_audit_logs(
    limit: int = Query(default=50, ge=1, le=200, description="Maximum audit entries"),
    _current_user: AuthenticatedUser = Depends(require_roles("operations_manager", "admin")),
    db: Session = Depends(get_db),
) -> list[AuditLogRead]:
    """List immutable audit log records ordered newest-first (operations_manager/admin only)."""
    return list_audit_logs(db, limit=limit)

