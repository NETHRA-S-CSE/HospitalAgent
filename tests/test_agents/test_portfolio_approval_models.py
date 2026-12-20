"""Whole-portfolio binding and defensive nested validation."""

from datetime import timedelta
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from agents.core.approval_models import Decision
from agents.core.approval_result import ApprovalResult
from agents.core.models import utc_now
from agents.demo_portfolio_review import decision_for, negotiation


@pytest.fixture(scope="module")
def review():
    app, origin = negotiation()
    return app.prepare_approval(origin)


@pytest.mark.parametrize("path,bad", [
    ("synthetic_only", 1), ("hypothetical", False), ("executable", True),
    ("execution_performed", 0), ("resource_change_requires_approval", False),
    ("backend_revalidation_required", False), ("optimization_performed", True),
    ("human_review", 1), ("status", "completed"), ("approval_status", "approved"),
    ("origin.transcript_digest", "other"), ("origin.recommendation.candidate_id", "unknown"),
    ("origin.rounds.0.assessments.0.proposed_coverage.0.remaining", 1),
    ("origin.context.resources.0.status", "maintenance"),
    ("origin.analysis.event.description", "changed"), ("origin.context.synthetic_only", False),
    ("request.negotiation_run_id", "other"), ("request.proposal_digest", "other"),
    ("request.transcript_digest", "other"), ("request.candidate_id", "other"),
    ("request.workflow_id", "other"), ("request.request_id", "other"),
    ("request.source", "backend"), ("request.plan_refs", ["AB-plan-0"]),
    ("request.resource_refs", []), ("request.evidence_refs", []),
    ("request.portfolio.action.requires_approval", 1), ("request.portfolio.action.summary", "changed"),
    ("request.portfolio.action.backend_revalidation_required", False),
    ("request.portfolio.action.execution_performed", True),
    ("request.portfolio.candidate.plans.0.claims.0.quantity", 2),
    ("request.portfolio.requirements.0.unit", "person"),
    ("request.portfolio.resources.0.department", "MED"),
    ("request.portfolio.resources.0.start", utc_now() + timedelta(days=1)),
    ("request.created_at", "2024-04-20T12:00:00"), ("request.created_at", utc_now() + timedelta(days=1)),
    ("trace.message", "executed"), ("result_id", "other"), ("record_digest", "wrong"),
])
def test_mutation_rejected(review, path, bad):
    changed = review.model_copy(deep=True)
    obj = changed
    *steps, field = path.split(".")
    for step in steps:
        obj = obj[int(step)] if step.isdigit() else getattr(obj, step)
    object.__setattr__(obj, field, bad)
    with pytest.raises(ValueError):
        ApprovalResult.model_validate(changed)


def test_round_trip_and_subset(review):
    assert ApprovalResult.model_validate_json(review.model_dump_json()) == review
    data = review.model_dump(mode="json")
    data["request"]["portfolio"]["candidate"]["plans"].pop()
    with pytest.raises(ValidationError):
        ApprovalResult.model_validate(data)
    with pytest.raises(ValidationError):
        ApprovalResult.model_validate(review.model_copy(update={"extra": "x"}))


@pytest.mark.parametrize("key", ["action_type", "requires_approval", "plan_reference", "created_at",
                                 "execution_performed", "alternatives", "backend_revalidation_required"])
def test_action_required_fields(review, key):
    raw = review.model_dump()
    del raw["request"]["portfolio"]["action"][key]
    with pytest.raises(ValueError):
        ApprovalResult.model_validate(raw)


@pytest.mark.parametrize("field", ["recorded_at", "request_id", "workflow_id", "candidate_id",
                                   "proposal_digest", "decision_id", "request_digest", "reviewer_ref",
                                   "source", "status", "rejection_reason"])
def test_required_decision_fields(review, field):
    data = decision_for(review, "approved")
    del data[field]
    with pytest.raises(ValidationError):
        Decision.model_validate(data)


@pytest.mark.parametrize("change", [
    {"source": "backend"}, {"reviewer_ref": "admin"}, {"reviewer_ref": None},
    {"reviewer_ref": "user@example.invalid"}, {"authenticated": True},
    {"status": "not_requested"}, {"status": "completed"}, {"status": "pending"},
    {"status": "rejected"}, {"rejection_reason": "needs_revision"},
    {"decision_id": ""}, {"decision_id": True}, {"recorded_at": 12},
    {"recorded_at": "2026-01-01T12:00:00"}, {"recorded_at": utc_now() + timedelta(days=1)},
])
def test_invalid_decision_contract(review, change):
    with pytest.raises(ValidationError):
        Decision.model_validate({**decision_for(review, "approved"), **change})


@pytest.mark.parametrize("field", ["workflow", "finding", "negotiation", "plan", "claim", "resource",
                                   "prior_trace", "candidate", "request", "proposal", "result", "trace"])
def test_decision_identity_collisions(field):
    app, origin = negotiation()
    review = app.prepare_approval(origin)
    request = review.request
    ids = dict(workflow=request.workflow_id, finding=request.evidence_refs[0], negotiation=origin.run_id,
               plan=request.plan_refs[0], claim=request.portfolio.candidate.plans[0].claims[0].claim_id,
               resource=request.resource_refs[0], prior_trace=origin.traces[0].trace_id,
               candidate=request.candidate_id, request=request.request_id,
               proposal=request.portfolio.action.plan_reference, result=review.result_id,
               trace=review.trace.trace_id)
    decision = dict(decision_for(review, "approved"), decision_id=ids[field])
    if field in ("result", "trace"):
        with pytest.raises(ValueError):
            app.apply_approval_decision(review, decision)
    else:
        result = app.apply_approval_decision(review, decision)
        assert result.error == "invalid_decision" and result.approval_status == "pending"


@pytest.mark.parametrize("position", range(4))
def test_request_proposal_result_and_trace_collision(position):
    app, origin = negotiation()
    ids = ["review", "portfolio", "result", "trace"]
    ids[position] = origin.analysis.event.event_id
    with patch("agents.approval.new_id", side_effect=ids):
        with pytest.raises(ValueError):
            app.prepare_approval(origin)


def test_altered_handoff():
    app, origin = negotiation()
    review = app.prepare_approval(origin)
    approved = app.apply_approval_decision(review, decision_for(review, "approved"))
    for key, value in (("atomic_execution_required", False), ("authenticated_authorization_required", 1),
                       ("decision_id", "changed"), ("plan_refs", []), ("executable", True)):
        handoff = approved.handoff.model_copy(update={key: value})
        with pytest.raises(ValueError):
            ApprovalResult.model_validate(approved.model_copy(update={"handoff": handoff}))
