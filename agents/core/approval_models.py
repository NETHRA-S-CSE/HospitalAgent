"""Provisional, local-only review of one complete hypothetical portfolio."""

from collections.abc import Iterable
from datetime import datetime
from typing import Literal

from pydantic import StrictBool, model_validator

from agents.core.enums import AgentName, ApprovalStatus
from agents.core.exceptions import StaleResourceDataError
from agents.core.models import ActionProposal, utc_now
from agents.core.negotiation_conflicts import assess
from agents.core.negotiation_models import (
    Candidate, Checked, Key, Requirement, Resource, Time, fingerprint, record_ids, unique,
)
from agents.core.negotiation_result import NegotiationResult


def exact_input(value):
    """Reject altered wire strings before nested shared models can normalize them."""
    if isinstance(value, dict):
        for item in value.values():
            exact_input(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            exact_input(item)
    elif isinstance(value, str):
        if value.strip() != value:
            raise ValueError("Review values require exact text.")
    elif isinstance(value, Iterable):
        # Other containers can hide values from the recursive checks above.
        raise ValueError("Review values require exact text.")


def checked_input(raw):
    from agents.core.validation import detached

    data = detached(raw)
    exact_input(data)
    return data


class ExactRecord(Checked):
    @model_validator(mode="before")
    @classmethod
    def exact(cls, raw):
        return checked_input(raw)


class Safety(ExactRecord):
    synthetic_only: Literal[True]
    hypothetical: Literal[True]
    executable: Literal[False]
    execution_performed: Literal[False]
    optimization_performed: Literal[False]
    resource_change_requires_approval: Literal[True]
    backend_revalidation_required: Literal[True]


def flags():
    return dict(synthetic_only=True, hypothetical=True, executable=False, execution_performed=False,
                optimization_performed=False, resource_change_requires_approval=True,
                backend_revalidation_required=True)


def selected(origin: NegotiationResult):
    recommendation = origin.recommendation
    if (origin.analysis.disposition != "further_planning_required"
            or recommendation.outcome != "compatible_hypothetical"
            or not recommendation.human_review):
        return None
    option = next(c for c in origin.context.candidates if c.candidate_id == recommendation.candidate_id)
    checked = assess(origin.context, option)
    if (option.fulfillment != "full" or checked.disposition != "compatible"
            or any(row.remaining for row in checked.proposed_coverage)
            or checked not in origin.rounds[-1].assessments):
        raise ValueError("Portfolio is not fully supported.")
    return option


def fresh(origin: NegotiationResult, at: datetime):
    if at < origin.completed_at:
        raise ValueError("Review predates negotiation.")
    try:
        origin.context.bind(origin.analysis, at)
    except StaleResourceDataError:
        return False
    return all(at < req.start for req in origin.context.requirements or ())


def check_ids(origin, *definitions):
    unique(definitions)
    if set(record_ids(origin.model_dump())).intersection(definitions):
        raise ValueError("Review identity collides with prior evidence.")


class Portfolio(Safety):
    action: ActionProposal
    candidate: Candidate
    requirements: tuple[Requirement, ...]
    resources: tuple[Resource, ...]

    @model_validator(mode="before")
    @classmethod
    def require_action_fields(cls, value):
        if isinstance(value, dict) and isinstance(value.get("action"), (dict, ActionProposal)):
            action = dict(value["action"])
            if (not ActionProposal.model_fields.keys() <= action.keys()
                    or action["requires_approval"] is not True):
                raise ValueError("Incomplete review action.")
        return value


class ApprovalRequest(Safety):
    request_id: Key
    workflow_id: Key
    negotiation_run_id: Key
    transcript_digest: Key
    candidate_id: Key
    plan_refs: tuple[Key, ...]
    evidence_refs: tuple[Key, ...]
    resource_refs: tuple[Key, ...]
    portfolio: Portfolio
    proposal_digest: Key
    created_at: Time
    source: Literal["synthetic_mock"]

    @model_validator(mode="after")
    def consistent(self):
        payload = self.portfolio
        action = payload.action
        if (self.created_at > utc_now() or action.created_at != self.created_at
                or self.candidate_id != payload.candidate.candidate_id
                or self.plan_refs != tuple(p.plan_id for p in payload.candidate.plans)
                or self.resource_refs != tuple(r.resource_id for r in payload.resources)
                or tuple(action.resource_references) != self.resource_refs
                or tuple(action.evidence_refs) != self.evidence_refs
                or fingerprint(payload) != self.proposal_digest):
            raise ValueError("Inconsistent portfolio envelope.")
        unique([self.request_id, action.plan_reference, self.workflow_id, self.negotiation_run_id,
                self.candidate_id, *self.plan_refs, *self.evidence_refs, *self.resource_refs])
        return self


def make_request(origin, request_id, proposal_id, at):
    candidate = selected(origin)
    if candidate is None or not fresh(origin, at):
        raise ValueError("Cannot propose this portfolio.")
    check_ids(origin, request_id, proposal_id)
    claimed = {c.resource_id for p in candidate.plans for c in p.claims}
    resources = tuple(sorted((r for r in origin.context.resources if r.resource_id in claimed),
                             key=lambda r: r.resource_id))
    alternatives = sorted({a.candidate_id for row in origin.rounds for a in row.assessments}
                          - {candidate.candidate_id})
    action = ActionProposal(
        plan_reference=proposal_id, requested_by_agent=AgentName.ORCHESTRATOR,
        department_code=origin.analysis.event.department_code, created_at=at,
        action_type="review_hypothetical_portfolio",
        summary="Review all proposed assignments together for the stated windows.",
        reasoning="Full explicit coverage passed the synthetic conflict checks. Other reviewed options are unselected.",
        resource_references=[r.resource_id for r in resources], evidence_refs=list(origin.context.evidence_refs),
        constraints=["Complete portfolio only. Check quantities, units, availability and time windows.",
                     "Compatibility, transfer and staff attestations are provisional synthetic assertions.",
                     "Human authorization, fresh backend revalidation and atomic execution required."],
        alternatives=alternatives,
    )
    portfolio = Portfolio(action=action, candidate=candidate, requirements=origin.context.requirements,
                          resources=resources, **flags())
    return ApprovalRequest(
        request_id=request_id, workflow_id=origin.analysis.workflow_id, negotiation_run_id=origin.run_id,
        transcript_digest=origin.transcript_digest, candidate_id=candidate.candidate_id,
        plan_refs=tuple(p.plan_id for p in candidate.plans), evidence_refs=origin.context.evidence_refs,
        resource_refs=action.resource_references, portfolio=portfolio, proposal_digest=fingerprint(portfolio),
        created_at=at, source="synthetic_mock", **flags(),
    )


class Decision(ExactRecord):
    request_id: Key
    workflow_id: Key
    candidate_id: Key
    proposal_digest: Key
    request_digest: Key
    decision_id: Key
    status: ApprovalStatus
    recorded_at: Time
    reviewer_ref: Literal["demo-reviewer-01", "demo-reviewer-02"] | None
    rejection_reason: Literal["resource_conflict", "needs_revision", "insufficient_evidence"] | None
    source: Literal["synthetic_mock"]

    @model_validator(mode="after")
    def consistent(self):
        if (self.status == ApprovalStatus.NOT_REQUESTED or self.recorded_at > utc_now()
                or (self.status == ApprovalStatus.PENDING) != (self.reviewer_ref is None)
                or (self.status == ApprovalStatus.REJECTED) != (self.rejection_reason is not None)):
            raise ValueError("Invalid synthetic decision.")
        return self

    def bind(self, request, at):
        if (self.request_id != request.request_id or self.workflow_id != request.workflow_id
                or self.candidate_id != request.candidate_id or self.proposal_digest != request.proposal_digest
                or self.request_digest != fingerprint(request)
                or not request.created_at <= self.recorded_at <= at):
            raise ValueError("Decision does not match review.")


class Handoff(Safety):
    request_id: Key
    workflow_id: Key
    candidate_id: Key
    proposal_digest: Key
    decision_id: Key
    plan_refs: tuple[Key, ...]
    evidence_refs: tuple[Key, ...]
    resource_refs: tuple[Key, ...]
    constraints: tuple[Key, ...]
    authenticated_authorization_required: StrictBool
    atomic_execution_required: StrictBool

    @model_validator(mode="after")
    def requirements(self):
        if not self.authenticated_authorization_required or not self.atomic_execution_required:
            raise ValueError("Backend checks are mandatory.")
        return self


def handoff(request, decision):
    return Handoff(
        request_id=request.request_id, workflow_id=request.workflow_id, candidate_id=request.candidate_id,
        proposal_digest=request.proposal_digest, decision_id=decision.decision_id, plan_refs=request.plan_refs,
        evidence_refs=request.evidence_refs, resource_refs=request.resource_refs,
        constraints=request.portfolio.action.constraints, authenticated_authorization_required=True,
        atomic_execution_required=True, **flags(),
    )
