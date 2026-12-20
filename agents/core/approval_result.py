"""Validate historical review state at the recorded transition, never as a live authorization."""

from typing import Literal

from pydantic import StrictBool, model_validator

from agents.core.approval_models import (
    ApprovalRequest, Decision, Handoff, Safety, check_ids, flags, fresh, handoff, make_request, selected,
)
from agents.core.enums import AgentName, ApprovalStatus, WorkflowStatus
from agents.core.models import AgentTrace, utc_now
from agents.core.negotiation_models import Key, Time
from agents.core.negotiation_result import NegotiationResult


Error = Literal["invalid_decision", "provider_unavailable", "missing_response"]


def transition(origin, request, decision, error, at):
    if request is None:
        reason = "not_eligible" if selected(origin) is None else "refresh_and_review"
        return origin.analysis.status, ApprovalStatus.NOT_REQUESTED, reason, None
    status = decision.status if decision else ApprovalStatus.PENDING
    if status == ApprovalStatus.REJECTED:
        return WorkflowStatus.REJECTED, status, "synthetic_rejection", None
    if not fresh(origin, at):
        return WorkflowStatus.AWAITING_APPROVAL, ApprovalStatus.PENDING, "refresh_and_review", None
    if status == ApprovalStatus.APPROVED:
        return (WorkflowStatus.APPROVED_PENDING_BACKEND_VALIDATION, status,
                "backend_validation_required", handoff(request, decision))
    return WorkflowStatus.AWAITING_APPROVAL, status, error or "awaiting_decision", None


class ApprovalResult(Safety):
    result_id: Key
    origin: NegotiationResult
    request: ApprovalRequest | None
    decision: Decision | None
    error: Error | None
    status: WorkflowStatus
    approval_status: ApprovalStatus
    reason: Key
    human_review: StrictBool
    handoff: Handoff | None
    trace: AgentTrace
    assessed_at: Time
    record_digest: Key

    @model_validator(mode="after")
    def replay(self):
        origin, request, decision = self.origin, self.request, self.decision
        if not origin.completed_at <= self.assessed_at <= utc_now():
            raise ValueError("Invalid review timeline.")
        identities = [self.result_id, self.trace.trace_id]
        if request:
            ids = request.request_id, request.portfolio.action.plan_reference
            identities.extend(ids)
            if (request.created_at > self.assessed_at
                    or make_request(origin, *ids, request.created_at) != request):
                raise ValueError("Review differs from the negotiated portfolio.")
        elif (decision or self.error or (selected(origin) and fresh(origin, self.assessed_at))):
            raise ValueError("Missing or unexpected review.")
        if decision:
            identities.append(decision.decision_id)
            decision.bind(request, self.assessed_at)
            if self.error or (decision.status == ApprovalStatus.APPROVED and not fresh(origin, self.assessed_at)):
                raise ValueError("Invalid review transition.")
        check_ids(origin, *identities)
        expected = transition(origin, request, decision, self.error, self.assessed_at)
        if ((self.status, self.approval_status, self.reason, self.handoff) != expected
                or self.human_review != origin.recommendation.human_review
                or self.trace.agent_name != AgentName.ORCHESTRATOR or self.trace.activity != "portfolio_review"
                or self.trace.message != self.reason or self.trace.created_at != self.assessed_at
                or self.record_digest != review_digest(self)):
            raise ValueError("Inconsistent approval record.")
        return self


def review_digest(result):
    from hashlib import sha256

    return sha256(result.model_dump_json(exclude={"record_digest"}).encode()).hexdigest()


def finalize(origin, request, decision, error, at, result_id, trace_id):
    status, approval, reason, payload = transition(origin, request, decision, error, at)
    if reason == "refresh_and_review" and decision and decision.status == ApprovalStatus.APPROVED:
        decision = None
    fields = dict(
        result_id=result_id, origin=origin, request=request, decision=decision, error=error,
        status=status, approval_status=approval, reason=reason, human_review=origin.recommendation.human_review,
        handoff=payload, assessed_at=at, trace=AgentTrace(
            trace_id=trace_id, agent_name=AgentName.ORCHESTRATOR, activity="portfolio_review",
            message=reason, created_at=at,
        ), **flags(),
    )
    # Construct only for canonical serialization. The returned record is fully validated.
    preview = ApprovalResult.model_construct(**fields)
    return ApprovalResult(**fields, record_digest=review_digest(preview))
