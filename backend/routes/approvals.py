"""Provisional REST routes for human-in-the-loop approvals and audit logs."""

from typing import Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.routes.ws import build_overview_event
from backend.schemas.approvals import (
    ApprovalActionRead,
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    AuditLogRead,
)
from backend.services.approval_service import (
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
    db: Session = Depends(get_db),
) -> list[ApprovalActionRead]:
    """List proposed actions requiring or having completed human review."""
    return list_approval_actions(db, status=status)


@router.post(
    "/approvals/{approval_id}/decision",
    response_model=ApprovalDecisionResponse,
)
async def decide_approval(
    approval_id: int,
    payload: ApprovalDecisionRequest,
    db: Session = Depends(get_db),
) -> ApprovalDecisionResponse:
    """Approve or reject a pending proposal with revalidation and audit persistence."""
    approval, audit, revalidation_passed, executed = process_approval_decision(
        db,
        approval_id=approval_id,
        payload=payload,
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
    db: Session = Depends(get_db),
) -> list[AuditLogRead]:
    """List immutable audit log records ordered newest-first."""
    return list_audit_logs(db, limit=limit)

