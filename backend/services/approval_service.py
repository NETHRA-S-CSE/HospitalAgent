"""Service layer for provisional human-in-the-loop approvals and audit logs."""

from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException, status as http_status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database.models import ApprovalAction, AuditLog, Bed
from backend.schemas.approvals import ApprovalDecisionRequest
from backend.services.common import get_record_by_id

ALLOWED_BED_TARGET_STATUSES = {"available", "occupied", "reserved", "maintenance"}


def list_approval_actions(db: Session, *, status: str | None = None) -> list[ApprovalAction]:
    """Return approval actions ordered newest-first, optionally filtered by status."""
    stmt = select(ApprovalAction).order_by(ApprovalAction.created_at.desc(), ApprovalAction.id.desc())
    if status:
        stmt = stmt.where(ApprovalAction.status == status.strip().lower())
    return list(db.scalars(stmt).all())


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
) -> tuple[ApprovalAction, AuditLog, bool, bool]:
    """Review a pending approval action with constraint revalidation and audit logging."""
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
    reviewer = payload.reviewed_by.strip()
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

