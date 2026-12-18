"""Optimization integration service connecting PostgreSQL snapshots to Member 2 OR-Tools.

Builds a fresh UTC OperationalResourceSnapshot, resolves explicit policy rules
without inventing clinical approval, invokes Member 2's CP-SAT optimizers,
runs independent post-solve validation (``validate_optimization_result``), and
stages feasible proposals into ``approval_actions`` with ``executable=False`` so
human-gated Stage 6 revalidation remains mandatory.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy.orm import Session

from backend.auth.dependencies import AuthenticatedUser
from backend.database.models import ApprovalAction, AuditLog
from backend.schemas.approvals import ApprovalActionRead
from backend.schemas.optimization import OptimizationRunRequest, OptimizationRunResponse
from backend.services.policy_service import resolve_optimization_policy
from backend.services.snapshot_builder_service import build_operational_snapshot
from intelligence.optimization.resource_optimizer import optimize_hospital_resources
from intelligence.optimization.schemas import (
    ConstraintViolation,
    InvalidOptimizationInputError,
    OptimizationDomain,
    OptimizationResult,
)
from intelligence.optimization.validation import validate_optimization_result

ACTION_TYPE_BY_DOMAIN: dict[OptimizationDomain, str] = {
    "bed": "bed_allocation_batch_proposal",
    "staff": "staff_allocation_proposal",
    "equipment": "equipment_allocation_proposal",
    "emergency": "emergency_bundle_proposal",
    "multi_resource": "multi_resource_allocation_proposal",
}


def _validate_non_empty_domain_requests(payload: OptimizationRunRequest) -> None:
    domain = payload.operation_type
    if domain == "bed" and not payload.bed_requests:
        raise InvalidOptimizationInputError("operation_type='bed' requires non-empty bed_requests.")
    if domain == "staff" and not payload.staff_shifts:
        raise InvalidOptimizationInputError("operation_type='staff' requires non-empty staff_shifts.")
    if domain == "equipment" and not payload.equipment_requests:
        raise InvalidOptimizationInputError(
            "operation_type='equipment' requires non-empty equipment_requests."
        )
    if domain == "emergency" and not payload.emergency_requests:
        raise InvalidOptimizationInputError(
            "operation_type='emergency' requires non-empty emergency_requests."
        )
    if domain == "multi_resource" and not (
        payload.bed_requests
        or payload.staff_shifts
        or payload.equipment_requests
        or payload.emergency_requests
    ):
        raise InvalidOptimizationInputError(
            "operation_type='multi_resource' requires at least one domain request."
        )


def _stage_approval_proposal(
    db: Session,
    *,
    result: OptimizationResult,
    payload: OptimizationRunRequest,
    policy_source: str,
    requester: AuthenticatedUser,
) -> ApprovalActionRead:
    action_type = ACTION_TYPE_BY_DOMAIN[payload.operation_type]
    plan_ref = f"PLAN-{result.optimization_id.upper()}-{uuid4().hex[:6].upper()}"
    assignments_json = [prop.model_dump(mode="json") for prop in result.proposed_assignments]

    summary = (
        f"[{payload.operation_type.upper()}] {len(assignments_json)} proposed assignment(s) "
        f"({result.solver_status}/{result.fulfillment_status})"
    )[:255]

    reasoning_lines = [
        f"Optimization ID: {result.optimization_id}",
        f"Snapshot ID: {result.snapshot_id} ({result.snapshot_timestamp.isoformat()})",
        f"Policy Source: {policy_source} (version={result.policy_version})",
        f"Solver Status: {result.solver_status} · Fulfillment: {result.fulfillment_status}",
        f"Unallocated Requests: {len(result.unallocated_requests)}",
    ]
    if result.diagnostics:
        reasoning_lines.append("Diagnostics: " + "; ".join(result.diagnostics[:4]))

    proposed_payload: dict[str, Any] = {
        "optimization_id": result.optimization_id,
        "operation_type": payload.operation_type,
        "snapshot_id": result.snapshot_id,
        "snapshot_timestamp": result.snapshot_timestamp.isoformat(),
        "snapshot_version": result.snapshot_version,
        "policy_source": policy_source,
        "policy_version": result.policy_version,
        "solver_status": result.solver_status,
        "fulfillment_status": result.fulfillment_status,
        "assignments": assignments_json,
        "unallocated_requests": [u.model_dump(mode="json") for u in result.unallocated_requests],
        "requests_context": {
            "bed_requests": [r.model_dump(mode="json") for r in payload.bed_requests],
            "staff_shifts": [r.model_dump(mode="json") for r in payload.staff_shifts],
            "equipment_requests": [r.model_dump(mode="json") for r in payload.equipment_requests],
            "emergency_requests": [r.model_dump(mode="json") for r in payload.emergency_requests],
        },
        "policy_context": {
            "fulfillment_mode": payload.fulfillment_mode,
            "allow_cross_department_bed_transfer": payload.allow_cross_department_bed_transfer,
            "allow_staff_cross_dept_reassignment": payload.allow_staff_cross_dept_reassignment,
            "allow_equipment_transfers": payload.allow_equipment_transfers,
        },
        "requested_by_user_id": requester.user_id,
        "requested_by_user": requester.actor_label,
        "executable": False,
        "requires_human_approval": True,
        "backend_revalidation_required": True,
        "synthetic_only": True,
        "is_clinically_validated": False,
    }

    approval = ApprovalAction(
        plan_reference=plan_ref,
        requested_by_agent=payload.requested_by_agent,
        action_type=action_type,
        summary=summary,
        reasoning="\n".join(reasoning_lines),
        proposed_payload=proposed_payload,
        status="pending",
    )
    db.add(approval)
    db.flush()

    audit = AuditLog(
        actor=requester.actor_label,
        action_type="optimization_proposal_staged",
        entity_type="approval_actions",
        entity_id=plan_ref,
        details={
            "approval_id": approval.id,
            "optimization_id": result.optimization_id,
            "operation_type": payload.operation_type,
            "assignment_count": len(assignments_json),
            "policy_source": policy_source,
            "solver_status": result.solver_status,
            "fulfillment_status": result.fulfillment_status,
            "executable": False,
        },
    )
    db.add(audit)
    db.commit()
    db.refresh(approval)
    return ApprovalActionRead.model_validate(approval)


def run_optimization_and_stage_proposal(
    db: Session,
    *,
    payload: OptimizationRunRequest,
    requester: AuthenticatedUser,
) -> OptimizationRunResponse:
    """Run Member 2 CP-SAT optimizer on live PostgreSQL snapshot and optionally stage approval."""
    _validate_non_empty_domain_requests(payload)

    ref_time = (
        payload.reference_time.astimezone(timezone.utc)
        if payload.reference_time is not None and payload.reference_time.tzinfo is not None
        else payload.reference_time
    )
    snapshot = build_operational_snapshot(
        db,
        snapshot_timestamp=payload.snapshot_timestamp,
        reference_time=ref_time,
        strict_extensions=payload.strict_extensions,
    )

    policy_res = resolve_optimization_policy(
        approved_policy=payload.approved_policy,
        allow_synthetic_demo_policy=payload.allow_synthetic_demo_policy,
        domain=payload.operation_type,
        fulfillment_mode=payload.fulfillment_mode,
        allow_cross_department_bed_transfer=payload.allow_cross_department_bed_transfer,
        allow_staff_cross_dept_reassignment=payload.allow_staff_cross_dept_reassignment,
        allow_equipment_transfers=payload.allow_equipment_transfers,
    )

    result = optimize_hospital_resources(
        payload.operation_type,
        snapshot,
        policy=policy_res.policy,
        bed_requests=payload.bed_requests or None,
        staff_shifts=payload.staff_shifts or None,
        equipment_requests=payload.equipment_requests or None,
        emergency_requests=payload.emergency_requests or None,
        reference_time=ref_time or snapshot.snapshot_timestamp,
    )

    # Independent post-solve constraint check outside CP-SAT
    violations: list[ConstraintViolation] = validate_optimization_result(
        result,
        snapshot,
        policy=policy_res.policy,
        bed_requests=payload.bed_requests or None,
        staff_shifts=payload.staff_shifts or None,
        equipment_requests=payload.equipment_requests or None,
        emergency_requests=payload.emergency_requests or None,
        reference_time=ref_time or snapshot.snapshot_timestamp,
    )
    validation_ok = len(violations) == 0 and bool(result.validation_passed)

    # Never fabricate feasibility or stage infeasible/invalid/empty results into approval queue
    can_stage = (
        payload.persist_approval_proposal
        and validation_ok
        and result.solver_status in ("OPTIMAL", "FEASIBLE")
        and len(result.proposed_assignments) > 0
    )

    staged_approval: ApprovalActionRead | None = None
    if can_stage:
        staged_approval = _stage_approval_proposal(
            db,
            result=result,
            payload=payload,
            policy_source=policy_res.policy_source,
            requester=requester,
        )

    return OptimizationRunResponse(
        optimization_result=result,
        policy_source=policy_res.policy_source,
        is_demo_only=policy_res.is_demo_only,
        clinically_approved=policy_res.clinically_approved,
        validation_passed=validation_ok,
        validation_violations=violations,
        approval_action=staged_approval,
    )

