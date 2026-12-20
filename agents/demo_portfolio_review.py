"""Explicit synthetic review fixtures for agents.demo_approval --scenario all."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from unittest.mock import patch

from pydantic import ValidationError

from agents.core.approval_models import flags
from agents.core.exceptions import ApprovalRequiredError, ProviderUnavailableError
from agents.core.models import new_id, utc_now
from agents.core.negotiation_models import fingerprint
from agents.demo_negotiation import build_case
from agents.demo_orchestrator import build_scenario
from agents.tools.approval_provider import MockDecisionProvider
from agents.tools.negotiation_provider import MockPlanningProvider


BLOCKED = {
    "unresolved": "duplicate_bed", "partial": "partial", "unranked": "unranked",
    "infeasible": "infeasible", "missing_requirements": "aggregate_only", "zero": "zero",
    "missing_eligibility": "missing_transfer", "missing_policy": "missing_policy",
    "repeated": "repeated", "missing_candidates": "missing_candidates",
}
WRONG = {"wrong_request": "request_id", "wrong_workflow": "workflow_id",
         "wrong_candidate": "candidate_id", "wrong_digest": "proposal_digest"}
SCENARIOS = (
    "prepared", "approved", "rejected", "no_decision", "pending", "unavailable", "timeout",
    "connection", "missing_response", "malformed", *WRONG, "modified", "replayed", "duplicate",
    "conflicting", *BLOCKED, "sufficient", "stale_preparation", "expired", "late_rejection",
    "emergency", "central", "concurrent",
)


def negotiation(name="central"):
    if name in ("sufficient", "mixed", "provider_failure"):
        app, request = build_scenario(name)
        result = app.run(request)
        context = dict(request_id="local", workflow_id=result.workflow_id,
                       scenario_id="synthetic-" + result.workflow_id,
                       snapshot_id="snapshot-" + result.workflow_id, observed_at=utc_now(),
                       analysis_digest=fingerprint(result), synthetic_only=True,
                       evidence_refs=sorted(f.finding_id for f in result.findings),
                       requirements=None, resources=[], candidates=[], policy=None)
        if name == "sufficient":
            # Explicit zero scope, independent of the aggregate resource counts.
            context["requirements"] = [dict(
                requirement_id="zero-bed", kind="bed", category="general", unit="bed",
                department=result.event.department_code, quantity=0,
                finding_id=next(f.finding_id for f in result.findings if f.agent_name == "bed_agent"),
                start=context["observed_at"] + timedelta(hours=1),
                end=context["observed_at"] + timedelta(hours=2),
            )]
        provider = MockPlanningProvider([])
    else:
        app, result, context, provider = build_case(name)
    return app, app.negotiate(result, context, provider)


def decision_for(review, status):
    request = review.request
    return dict(request_id=request.request_id, workflow_id=request.workflow_id,
                candidate_id=request.candidate_id, proposal_digest=request.proposal_digest,
                request_digest=fingerprint(request), source="synthetic_mock", decision_id=new_id(),
                recorded_at=utc_now(), status=status,
                reviewer_ref=None if status == "pending" else "demo-reviewer-01",
                rejection_reason="needs_revision" if status == "rejected" else None)


@contextmanager
def delayed():
    """Move only the offline approval clocks. Never sleep or alter source evidence."""
    future = utc_now() + timedelta(minutes=6)
    with ExitStack() as stack:
        for module in ("approval", "core.approval_result", "core.approval_models"):
            stack.enter_context(patch(f"agents.{module}.utc_now", return_value=future))
        yield future


def summary(name, result, blocked=False):
    request = result.request
    return dict(scenario=name, status=result.status, approval_status=result.approval_status,
                reason=result.reason, error=result.error, attempted_transition_blocked=blocked,
                origin=result.origin.analysis.disposition, negotiation=result.origin.recommendation.reason,
                findings=len(result.origin.analysis.findings), human_review=result.human_review,
                requests=int(request is not None), plans=list(request.plan_refs) if request else [],
                resource_count=len(request.resource_refs) if request else 0,
                handoff=result.handoff is not None, **{key: getattr(result, key) for key in flags()})


def run_scenario(name):
    if name not in SCENARIOS:
        raise ValueError("Unknown approval scenario.")
    app, origin = negotiation(BLOCKED.get(name, name if name in ("emergency", "sufficient") else "central"))
    if name == "stale_preparation":
        with delayed():
            return summary(name, app.prepare_approval(origin))
    review = app.prepare_approval(origin)
    if name in BLOCKED or name in ("sufficient", "prepared"):
        return summary(name, review)
    apply = app.apply_approval_decision
    if name == "concurrent":
        other = app.prepare_approval(origin)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = list(pool.map(apply, (review, other),
                                          (decision_for(review, "approved"), decision_for(other, "rejected"))))
        return dict(**summary(name, first), other_status=second.status,
                    isolated=first.request.request_id != second.request.request_id,
                    other_executed=second.execution_performed)
    if name == "modified":
        changed = review.model_copy(deep=True)
        changed.request.portfolio.action.resource_references.clear()
        try:
            apply(changed, decision_for(review, "approved"))
        except ValidationError:
            return summary(name, review, True)
        raise AssertionError("Modified proposal accepted.")
    if name == "no_decision":
        return summary(name, apply(review))
    if name in ("expired", "late_rejection"):
        with delayed() as future:
            record = decision_for(review, "approved" if name == "expired" else "rejected")
            record["recorded_at"] = future
            return summary(name, apply(review, record))
    responses = {"unavailable": ProviderUnavailableError(), "timeout": TimeoutError(),
                 "connection": ConnectionError(), "missing_response": None, "malformed": {"invalid": True}}
    if name in responses:
        return summary(name, apply(review, provider=MockDecisionProvider(responses[name])))
    record = decision_for(review, name if name in ("pending", "rejected") else "approved")
    if name in WRONG:
        record[WRONG[name]] = "different"
    if name == "replayed":
        review = app.prepare_approval(origin)
    result = apply(review, provider=MockDecisionProvider(record))
    if name in ("duplicate", "conflicting"):
        try:
            apply(result, record if name == "duplicate" else decision_for(review, "rejected"))
        except ApprovalRequiredError:
            return summary(name, result, True)
        raise AssertionError("Terminal decision overwritten.")
    return summary(name, result)
