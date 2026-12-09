"""Service layer for provisional human-in-the-loop approvals and audit logs."""

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import HTTPException, status as http_status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.auth.dependencies import AuthenticatedUser
from backend.database.models import ApprovalAction, AuditLog, Bed
from backend.schemas.approvals import ApprovalDecisionRequest, BedBookingRequestCreate
from backend.services.common import get_record_by_id

ALLOWED_BED_TARGET_STATUSES = {"available", "occupied", "reserved", "maintenance"}


def list_approval_actions(
    db: Session,
    *,
    status: str | None = None,
    current_user: AuthenticatedUser | None = None,
) -> list[ApprovalAction]:
    """Return approval actions ordered newest-first, scoped by caller RBAC role."""
    stmt = select(ApprovalAction).order_by(ApprovalAction.created_at.desc(), ApprovalAction.id.desc())
    if status:
        stmt = stmt.where(ApprovalAction.status == status.strip().lower())
    records = list(db.scalars(stmt).all())

    if current_user is not None and current_user.role not in {"operations_manager", "admin"}:
        records = [
            item
            for item in records
            if isinstance(item.proposed_payload, dict)
            and item.proposed_payload.get("requested_by_user_id") == current_user.user_id
        ]
    return records


def create_bed_booking_request(
    db: Session,
    *,
    payload: BedBookingRequestCreate,
    requester: AuthenticatedUser,
) -> ApprovalAction:
    """Create a pending bed booking request requiring admin/operations_manager approval."""
    normalized_bed = payload.bed_number.strip().upper()
    bed = db.scalars(select(Bed).where(Bed.bed_number == normalized_bed)).first()
    if bed is None:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND,
            detail=f"Bed '{normalized_bed}' was not found.",
        )

    if bed.status != "available":
        raise HTTPException(
            status_code=http_status.HTTP_409_CONFLICT,
            detail=f"Bed '{bed.bed_number}' is currently '{bed.status}' and unavailable for request.",
        )

    pending_existing = list(
        db.scalars(select(ApprovalAction).where(ApprovalAction.status == "pending")).all()
    )
    for existing in pending_existing:
        existing_payload = existing.proposed_payload or {}
        if (
            existing_payload.get("bed_number") == bed.bed_number
            and existing_payload.get("requested_by_user_id") == requester.user_id
        ):
            raise HTTPException(
                status_code=http_status.HTTP_409_CONFLICT,
                detail=f"You already have a pending request ({existing.plan_reference}) for bed '{bed.bed_number}'.",
            )

    plan_reference = f"REQ-{uuid4().hex[:8].upper()}"
    reason_clean = payload.reason.strip()
    dept_label = bed.department.code if bed.department else "Hospital"

    approval = ApprovalAction(
        plan_reference=plan_reference,
        requested_by_agent=f"user:{requester.actor_label}"[:64],
        action_type="bed_reallocation_proposal",
        summary=f"Request {payload.target_status} on {bed.bed_number} ({dept_label} · {payload.priority})",
        reasoning=reason_clean,
        proposed_payload={
            "bed_number": bed.bed_number,
            "target_status": payload.target_status,
            "priority": payload.priority,
            "department_code": dept_label,
            "requested_by_user_id": requester.user_id,
            "requested_by_email": requester.email,
            "requested_by_role": requester.role,
        },
        status="pending",
    )
    db.add(approval)
    db.flush()

    audit = AuditLog(
        actor=requester.actor_label,
        action_type="bed_request_submitted",
        entity_type="approval_actions",
        entity_id=plan_reference,
        details={
            "approval_id": approval.id,
            "actor_user_id": requester.user_id,
            "actor_role": requester.role,
            "bed_number": bed.bed_number,
            "target_status": payload.target_status,
            "priority": payload.priority,
            "executed": False,
        },
    )
    db.add(audit)
    db.commit()
    db.refresh(approval)
    return approval


def list_audit_logs(db: Session, *, limit: int = 50) -> list[AuditLog]:
    """Return recent immutable audit log records ordered newest-first."""
    stmt = select(AuditLog).order_by(AuditLog.created_at.desc(), AuditLog.id.desc()).limit(limit)
    return list(db.scalars(stmt).all())


def _revalidate_and_execute_bed_proposal(
    db: Session,
    payload: dict[str, Any],
) -> tuple[bool, str, dict[str, Any]]:
    """Revalidate live bed availability/status before mutating operational state."""
    bed_number = payload.get("bed_number")
    target_status = str(payload.get("target_status", "")).strip().lower()

    if not bed_number or target_status not in ALLOWED_BED_TARGET_STATUSES:
        return False, "Invalid bed reallocation payload parameters.", {"executed": False}

    bed = db.scalars(select(Bed).where(Bed.bed_number == str(bed_number))).first()
    if bed is None:
        return False, f"Target bed '{bed_number}' no longer exists.", {"executed": False}

    if target_status in {"reserved", "occupied"} and bed.status != "available":
        return (
            False,
            f"Revalidation failed: bed '{bed_number}' is currently '{bed.status}', not 'available'.",
            {"bed_number": bed_number, "current_status": bed.status, "executed": False},
        )

    previous_status = bed.status
    bed.status = target_status
    return (
        True,
        "Constraint revalidation passed and bed state updated.",
        {
            "bed_number": bed_number,
            "previous_status": previous_status,
            "new_status": target_status,
            "executed": True,
        },
    )


def process_approval_decision(
    db: Session,
    *,
    approval_id: int,
    payload: ApprovalDecisionRequest,
    actor_user: AuthenticatedUser,
) -> tuple[ApprovalAction, AuditLog, bool, bool]:
    """Review a pending approval action with constraint revalidation and verified actor audit logging."""
    approval = get_record_by_id(db, ApprovalAction, approval_id)
    if approval is None:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND,
            detail=f"Approval action with id {approval_id} was not found.",
        )

    if approval.status != "pending":
        raise HTTPException(
            status_code=http_status.HTTP_409_CONFLICT,
            detail=f"Approval '{approval.plan_reference}' is already '{approval.status}'.",
        )

    now = datetime.now(timezone.utc)
    # Never trust client-supplied reviewer names; always attribute verified caller identity.
    reviewer = actor_user.actor_label[:120]
    note = payload.review_note.strip()

    if payload.decision == "reject":
        approval.status = "rejected"
        approval.reviewed_by = reviewer
        approval.review_note = note
        approval.reviewed_at = now
        audit = AuditLog(
            actor=reviewer,
            action_type="approval_rejected",
            entity_type="approval_actions",
            entity_id=approval.plan_reference,
            details={
                "approval_id": approval.id,
                "actor_user_id": actor_user.user_id,
                "actor_role": actor_user.role,
                "requested_by_agent": approval.requested_by_agent,
                "review_note": note,
                "executed": False,
            },
        )
        db.add(audit)
        db.commit()
        db.refresh(approval)
        db.refresh(audit)
        return approval, audit, True, False

    # Decision == "approve": revalidate current operational constraints first
    revalidation_ok = True
    executed = False
    execution_details: dict[str, Any] = {"executed": False}
    failure_reason = ""

    if approval.action_type == "bed_reallocation_proposal":
        revalidation_ok, failure_reason, execution_details = (
            _revalidate_and_execute_bed_proposal(db, approval.proposed_payload)
        )
        executed = revalidation_ok

    if not revalidation_ok:
        db.rollback()
        audit_failure = AuditLog(
            actor=reviewer,
            action_type="approval_revalidation_failed",
            entity_type="approval_actions",
            entity_id=approval.plan_reference,
            details={
                "approval_id": approval.id,
                "actor_user_id": actor_user.user_id,
                "actor_role": actor_user.role,
                "reason": failure_reason,
                **execution_details,
            },
        )
        db.add(audit_failure)
        db.commit()
        raise HTTPException(
            status_code=http_status.HTTP_409_CONFLICT,
            detail=failure_reason,
        )

    approval.status = "approved"
    approval.reviewed_by = reviewer
    approval.review_note = note
    approval.reviewed_at = now

    audit = AuditLog(
        actor=reviewer,
        action_type="approval_approved",
        entity_type="approval_actions",
        entity_id=approval.plan_reference,
        details={
            "approval_id": approval.id,
            "actor_user_id": actor_user.user_id,
            "actor_role": actor_user.role,
            "requested_by_agent": approval.requested_by_agent,
            "review_note": note,
            **execution_details,
        },
    )
    db.add(audit)
    db.commit()
    db.refresh(approval)
    db.refresh(audit)
    return approval, audit, True, executed

