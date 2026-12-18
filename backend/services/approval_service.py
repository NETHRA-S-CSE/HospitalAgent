"""Service layer for human-in-the-loop multi-resource approvals and audit logs."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from fastapi import HTTPException, status as http_status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.auth.dependencies import AuthenticatedUser
from backend.database.integration_models import (
    BedExtension,
    EquipmentExtension,
    ResourceCommitment,
    StaffExtension,
)
from backend.database.models import (
    ApprovalAction,
    AuditLog,
    Bed,
    Department,
    EquipmentItem,
    StaffMember,
)
from backend.schemas.approvals import ApprovalDecisionRequest, BedBookingRequestCreate
from backend.services.policy_service import resolve_optimization_policy
from backend.services.snapshot_builder_service import (
    DEFAULT_MAX_SNAPSHOT_STALENESS_MINS,
    build_operational_snapshot,
    ensure_utc_datetime,
)
from intelligence.optimization.constraints import (
    check_bed_eligibility,
    check_equipment_eligibility,
    check_staff_eligibility,
    intervals_overlap,
)
from intelligence.optimization.schemas import (
    AllocationProposal,
    EmergencyResourceRequest,
    EquipmentRequest,
    OptimizationDomain,
    OptimizationResult,
    PatientAllocationRequest,
    StaffShiftRequirement,
)
from intelligence.optimization.validation import validate_optimization_result

ALLOWED_BED_TARGET_STATUSES = {"available", "occupied", "reserved", "maintenance"}
MULTI_RESOURCE_ACTION_TYPES = frozenset(
    {
        "bed_allocation_batch_proposal",
        "staff_allocation_proposal",
        "equipment_allocation_proposal",
        "emergency_bundle_proposal",
        "multi_resource_allocation_proposal",
    }
)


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
            and (
                item.proposed_payload.get("requested_by_user_id") == current_user.user_id
                or item.proposed_payload.get("requested_by_user") == current_user.actor_label
            )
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
    now: datetime,
) -> tuple[bool, str, dict[str, Any]]:
    """Revalidate single-bed availability and commitments before mutating state."""
    bed_number = payload.get("bed_number")
    target_status = str(payload.get("target_status", "")).strip().lower()

    if not bed_number or target_status not in ALLOWED_BED_TARGET_STATUSES:
        return False, "Invalid bed reallocation payload parameters.", {"executed": False}

    bed = db.scalars(
        select(Bed).where(Bed.bed_number == str(bed_number)).with_for_update()
    ).first()
    if bed is None:
        return False, f"Target bed '{bed_number}' no longer exists.", {"executed": False}

    if target_status in {"reserved", "occupied"} and bed.status != "available":
        return (
            False,
            f"Revalidation failed: bed '{bed_number}' is currently '{bed.status}', not 'available'.",
            {"bed_number": bed_number, "current_status": bed.status, "executed": False},
        )

    # Check active overlapping future booking commitments even if bed.status == "available"
    active_bookings = list(
        db.scalars(
            select(ResourceCommitment).where(
                ResourceCommitment.resource_type == "bed",
                ResourceCommitment.resource_code == str(bed_number),
                ResourceCommitment.end_time > now,
            )
        ).all()
    )
    if target_status in {"reserved", "occupied"} and active_bookings:
        return (
            False,
            f"Revalidation failed: bed '{bed_number}' has {len(active_bookings)} active booking commitment(s).",
            {"bed_number": bed_number, "active_commitments": len(active_bookings), "executed": False},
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


def _domain_from_action_type(action_type: str, payload: dict[str, Any]) -> OptimizationDomain:
    op = str(payload.get("operation_type", "")).strip().lower()
    if op in {"bed", "staff", "equipment", "emergency", "multi_resource"}:
        return op  # type: ignore[return-value]
    mapping: dict[str, OptimizationDomain] = {
        "bed_allocation_batch_proposal": "bed",
        "staff_allocation_proposal": "staff",
        "equipment_allocation_proposal": "equipment",
        "emergency_bundle_proposal": "emergency",
        "multi_resource_allocation_proposal": "multi_resource",
    }
    return mapping.get(action_type, "multi_resource")


def _revalidate_optimization_assignments(
    db: Session,
    approval: ApprovalAction,
    payload: dict[str, Any],
    now: datetime,
) -> tuple[bool, str, list[AllocationProposal], OptimizationDomain]:
    """Validate staleness, fresh snapshot state, commitments, and Member 2 constraints."""
    raw_assignments = payload.get("assignments")
    if not isinstance(raw_assignments, list) or len(raw_assignments) == 0:
        return False, "Optimization proposal has no proposed assignments to execute.", [], "multi_resource"

    try:
        proposals = [AllocationProposal.model_validate(item) for item in raw_assignments]
    except Exception as exc:
        return False, f"Malformed optimization assignment payload: {exc}", [], "multi_resource"

    orig_snap_raw = payload.get("snapshot_timestamp")
    if not isinstance(orig_snap_raw, str):
        return False, "Proposal is missing snapshot_timestamp provenance for staleness check.", [], "multi_resource"
    try:
        orig_snap_ts = ensure_utc_datetime(
            datetime.fromisoformat(orig_snap_raw), "proposed_payload.snapshot_timestamp"
        )
    except Exception as exc:
        return False, f"Invalid proposal snapshot_timestamp: {exc}", [], "multi_resource"

    age_mins = (now - orig_snap_ts).total_seconds() / 60.0
    if age_mins > DEFAULT_MAX_SNAPSHOT_STALENESS_MINS:
        return (
            False,
            f"Original proposal snapshot expired ({age_mins:.1f} mins old > {DEFAULT_MAX_SNAPSHOT_STALENESS_MINS:.0f} mins max).",
            [],
            "multi_resource",
        )

    domain = _domain_from_action_type(approval.action_type, payload)
    policy_source = str(payload.get("policy_source", "")).strip()
    policy_ctx = payload.get("policy_context") or {}
    fulfillment_mode = (
        "strict"
        if approval.action_type == "emergency_bundle_proposal"
        else policy_ctx.get("fulfillment_mode", "strict")
    )

    try:
        policy_res = resolve_optimization_policy(
            allow_synthetic_demo_policy=(policy_source == "synthetic_test_policy"),
            domain=domain,
            fulfillment_mode="partial" if fulfillment_mode == "partial" else "strict",
            allow_cross_department_bed_transfer=bool(
                policy_ctx.get("allow_cross_department_bed_transfer", False)
            ),
            allow_staff_cross_dept_reassignment=bool(
                policy_ctx.get("allow_staff_cross_dept_reassignment", False)
            ),
            allow_equipment_transfers=bool(policy_ctx.get("allow_equipment_transfers", True)),
        )
        fresh_snapshot = build_operational_snapshot(
            db,
            snapshot_timestamp=now,
            reference_time=now,
        )
    except Exception as exc:
        return False, f"Revalidation setup failed: {exc}", [], domain

    req_ctx = payload.get("requests_context") or {}
    bed_requests = [
        PatientAllocationRequest.model_validate(r) for r in req_ctx.get("bed_requests", [])
    ]
    staff_shifts = [
        StaffShiftRequirement.model_validate(s) for s in req_ctx.get("staff_shifts", [])
    ]
    equipment_requests = [
        EquipmentRequest.model_validate(e) for e in req_ctx.get("equipment_requests", [])
    ]
    emergency_requests = [
        EmergencyResourceRequest.model_validate(em) for em in req_ctx.get("emergency_requests", [])
    ]

    if bed_requests or staff_shifts or equipment_requests or emergency_requests:
        reval_result = OptimizationResult(
            optimization_id=str(payload.get("optimization_id", approval.plan_reference)),
            optimization_type=domain,
            solver_status="OPTIMAL",
            fulfillment_status="COMPLETE",
            snapshot_id=fresh_snapshot.snapshot_id,
            snapshot_timestamp=fresh_snapshot.snapshot_timestamp,
            snapshot_version=fresh_snapshot.snapshot_version,
            proposed_assignments=proposals,
            execution_time_ms=0.0,
            validation_passed=True,
            policy_version=policy_res.policy.policy_version,
            policy_source=policy_res.policy.policy_source,
        )
        violations = validate_optimization_result(
            reval_result,
            fresh_snapshot,
            policy=policy_res.policy,
            bed_requests=bed_requests or None,
            staff_shifts=staff_shifts or None,
            equipment_requests=equipment_requests or None,
            emergency_requests=emergency_requests or None,
            reference_time=now,
        )
        if violations:
            reasons = "; ".join(f"{v.violation_code}: {v.message}" for v in violations[:3])
            return False, f"Revalidation failed against fresh DB snapshot: {reasons}", [], domain
        return True, "Revalidation passed.", proposals, domain

    # Fallback assignment-by-assignment validation when requests_context was omitted
    beds_map = {b.bed_number: b for b in fresh_snapshot.beds}
    staff_map = {s.employee_code: s for s in fresh_snapshot.staff}
    equip_map = {e.asset_tag: e for e in fresh_snapshot.equipment}

    for prop in proposals:
        start_utc = ensure_utc_datetime(prop.start_time, "assignment.start_time")
        end_utc = ensure_utc_datetime(prop.end_time, "assignment.end_time")
        if prop.resource_category == "bed":
            bed_obj = beds_map.get(prop.resource_id)
            if bed_obj is None:
                return False, f"Bed '{prop.resource_id}' missing in fresh snapshot.", [], domain
            syn_req = PatientAllocationRequest(
                request_id=prop.request_id,
                patient_id=prop.patient_id or f"REF-{prop.request_id}",
                department_code=prop.target_department_code,
                start_time=start_utc,
                end_time=end_utc,
            )
            ok, reasons = check_bed_eligibility(
                bed_obj, syn_req, policy_res.policy, fresh_snapshot.existing_bed_commitments
            )
            if not ok:
                return False, f"Bed '{prop.resource_id}' failed revalidation: {reasons}", [], domain
        elif prop.resource_category == "staff":
            staff_obj = staff_map.get(prop.resource_id)
            if staff_obj is None:
                return False, f"Staff '{prop.resource_id}' missing in fresh snapshot.", [], domain
            syn_shift = StaffShiftRequirement(
                shift_id=prop.request_id,
                department_code=prop.target_department_code,
                role=prop.role or staff_obj.role,  # type: ignore[arg-type]
                start_time=start_utc,
                end_time=end_utc,
                required_count=1,
            )
            ok, reasons = check_staff_eligibility(
                staff_obj, syn_shift, policy_res.policy, fresh_snapshot.existing_staff_commitments
            )
            if not ok:
                return False, f"Staff '{prop.resource_id}' failed revalidation: {reasons}", [], domain
        elif prop.resource_category == "equipment":
            eq_obj = equip_map.get(prop.resource_id)
            if eq_obj is None:
                return False, f"Equipment '{prop.resource_id}' missing in fresh snapshot.", [], domain
            syn_eq = EquipmentRequest(
                request_id=prop.request_id,
                department_code=prop.target_department_code,
                equipment_type=prop.equipment_type or eq_obj.equipment_type,
                start_time=start_utc,
                end_time=end_utc,
                required_quantity=1,
            )
            ok, reasons = check_equipment_eligibility(
                eq_obj, syn_eq, policy_res.policy, fresh_snapshot.existing_equipment_commitments
            )
            if not ok:
                return False, f"Equipment '{prop.resource_id}' failed revalidation: {reasons}", [], domain

    return True, "Revalidation passed.", proposals, domain


def _execute_validated_assignments(
    db: Session,
    approval: ApprovalAction,
    proposals: list[AllocationProposal],
) -> tuple[bool, str, dict[str, Any]]:
    """Lock affected DB rows and persist resource changes + commitments transactionally."""
    depts_by_code = {
        d.code.strip().upper(): d for d in db.scalars(select(Department)).all()
    }
    applied: list[dict[str, Any]] = []

    for prop in proposals:
        start_utc = ensure_utc_datetime(prop.start_time, "assignment.start_time")
        end_utc = ensure_utc_datetime(prop.end_time, "assignment.end_time")

        # Verify no concurrent commitment was written between snapshot read and row lock
        existing_comm = list(
            db.scalars(
                select(ResourceCommitment).where(
                    ResourceCommitment.resource_type == prop.resource_category,
                    ResourceCommitment.resource_code == prop.resource_id,
                )
            ).all()
        )
        for iv in existing_comm:
            if intervals_overlap(start_utc, end_utc, iv.start_time, iv.end_time):
                return (
                    False,
                    f"Concurrent commitment conflict detected for {prop.resource_category} '{prop.resource_id}'.",
                    {"resource_id": prop.resource_id, "executed": False},
                )

        if prop.resource_category == "bed":
            bed = db.scalars(
                select(Bed).where(Bed.bed_number == prop.resource_id).with_for_update()
            ).first()
            if bed is None or bed.status != "available":
                curr = bed.status if bed is not None else "missing"
                return (
                    False,
                    f"Bed '{prop.resource_id}' is '{curr}' upon transactional lock.",
                    {"resource_id": prop.resource_id, "executed": False},
                )
            bed.status = "reserved"
            bed_ext = db.scalars(
                select(BedExtension).where(BedExtension.bed_id == bed.id).with_for_update()
            ).first()
            if bed_ext is not None:
                bed_ext.reserved_for_request_id = prop.request_id
            db.add(
                ResourceCommitment(
                    resource_type="bed",
                    resource_code=bed.bed_number,
                    request_id=prop.request_id,
                    commitment_kind="booking",
                    department_code=prop.target_department_code,
                    start_time=start_utc,
                    end_time=end_utc,
                    approval_action_id=approval.id,
                )
            )
            applied.append({"category": "bed", "id": bed.bed_number, "new_status": "reserved"})

        elif prop.resource_category == "staff":
            staff = db.scalars(
                select(StaffMember).where(StaffMember.employee_code == prop.resource_id).with_for_update()
            ).first()
            if staff is None:
                return (
                    False,
                    f"Staff '{prop.resource_id}' missing upon transactional lock.",
                    {"resource_id": prop.resource_id, "executed": False},
                )
            staff_ext = db.scalars(
                select(StaffExtension).where(StaffExtension.staff_id == staff.id).with_for_update()
            ).first()
            if staff_ext is None or not staff_ext.confirmed_available:
                return (
                    False,
                    f"Staff '{prop.resource_id}' availability is unconfirmed upon transactional lock.",
                    {"resource_id": prop.resource_id, "executed": False},
                )
            shift_hours = (end_utc - start_utc).total_seconds() / 3600.0
            staff_ext.hours_worked_week_to_date = float(staff_ext.hours_worked_week_to_date) + shift_hours
            if staff_ext.last_shift_end_utc is None or end_utc > staff_ext.last_shift_end_utc:
                staff_ext.last_shift_end_utc = end_utc
            staff.availability_status = "on_duty"
            target_dept = depts_by_code.get(prop.target_department_code)
            if target_dept is not None and staff.department_id != target_dept.id:
                staff.department_id = target_dept.id

            db.add(
                ResourceCommitment(
                    resource_type="staff",
                    resource_code=staff.employee_code,
                    request_id=prop.request_id,
                    commitment_kind="shift",
                    department_code=prop.target_department_code,
                    start_time=start_utc,
                    end_time=end_utc,
                    approval_action_id=approval.id,
                )
            )
            applied.append(
                {
                    "category": "staff",
                    "id": staff.employee_code,
                    "added_hours": round(shift_hours, 2),
                }
            )

        elif prop.resource_category == "equipment":
            equip = db.scalars(
                select(EquipmentItem).where(EquipmentItem.asset_tag == prop.resource_id).with_for_update()
            ).first()
            if equip is None or equip.status != "available":
                curr = equip.status if equip is not None else "missing"
                return (
                    False,
                    f"Equipment '{prop.resource_id}' is '{curr}' upon transactional lock.",
                    {"resource_id": prop.resource_id, "executed": False},
                )
            equip.status = "reserved"
            target_dept = depts_by_code.get(prop.target_department_code)
            if target_dept is not None:
                equip.department_id = target_dept.id
            equip_ext = db.scalars(
                select(EquipmentExtension).where(EquipmentExtension.equipment_id == equip.id).with_for_update()
            ).first()
            if equip_ext is not None:
                equip_ext.reserved_for_request_id = prop.request_id
            db.add(
                ResourceCommitment(
                    resource_type="equipment",
                    resource_code=equip.asset_tag,
                    request_id=prop.request_id,
                    commitment_kind="booking",
                    department_code=prop.target_department_code,
                    start_time=start_utc,
                    end_time=end_utc,
                    approval_action_id=approval.id,
                )
            )
            applied.append(
                {
                    "category": "equipment",
                    "id": equip.asset_tag,
                    "new_status": "reserved",
                    "department_code": prop.target_department_code,
                }
            )

    return True, "All proposal assignments revalidated and executed atomically.", {
        "executed": True,
        "applied_count": len(applied),
        "applied_assignments": applied,
    }


def _revalidate_and_execute_optimization_proposal(
    db: Session,
    approval: ApprovalAction,
    payload: dict[str, Any],
    now: datetime,
) -> tuple[bool, str, dict[str, Any]]:
    """Revalidate and atomically execute an optimization or multi-resource bundle proposal."""
    ok, reason, proposals, _domain = _revalidate_optimization_assignments(
        db, approval, payload, now
    )
    if not ok:
        return False, reason, {"executed": False}
    return _execute_validated_assignments(db, approval, proposals)


def process_approval_decision(
    db: Session,
    *,
    approval_id: int,
    payload: ApprovalDecisionRequest,
    actor_user: AuthenticatedUser,
) -> tuple[ApprovalAction, AuditLog, bool, bool]:
    """Review a pending approval action with constraint revalidation and verified actor audit logging."""
    approval = db.scalars(
        select(ApprovalAction).where(ApprovalAction.id == approval_id).with_for_update()
    ).first()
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

    prior_commitments = db.scalars(
        select(ResourceCommitment).where(ResourceCommitment.approval_action_id == approval.id)
    ).first()
    if prior_commitments is not None:
        raise HTTPException(
            status_code=http_status.HTTP_409_CONFLICT,
            detail=f"Approval '{approval.plan_reference}' already has executed commitments.",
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
    revalidation_ok = False
    executed = False
    execution_details: dict[str, Any] = {"executed": False}
    failure_reason = ""

    if approval.action_type == "bed_reallocation_proposal":
        revalidation_ok, failure_reason, execution_details = (
            _revalidate_and_execute_bed_proposal(db, approval.proposed_payload, now)
        )
        executed = revalidation_ok
    elif approval.action_type in MULTI_RESOURCE_ACTION_TYPES:
        revalidation_ok, failure_reason, execution_details = (
            _revalidate_and_execute_optimization_proposal(db, approval, approval.proposed_payload, now)
        )
        executed = revalidation_ok
    else:
        failure_reason = f"Unsupported approval action_type '{approval.action_type}'."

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
