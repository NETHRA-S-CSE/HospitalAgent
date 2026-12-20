"""Explicit synthetic workflow operations. Historical revisions never execute resources."""

from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import Field, StrictInt, ValidationError

from agents.approval import ApprovalWorkflow
from agents.core.approval_models import ExactRecord, Safety, checked_input, flags, fresh
from agents.core.approval_result import ApprovalResult
from agents.core.exceptions import ProviderUnavailableError, StaleResourceDataError
from agents.core.models import new_id, utc_now
from agents.core.negotiation_models import Key, NegotiationContext, Time, evidence_times
from agents.core.negotiation_result import NegotiationResult
from agents.core.orchestrator_models import OrchestratorRequest, OrchestratorResult
from agents.tools.negotiation_provider import MockPlanningProvider
from agents.workflow_store import Conflict, WorkflowStore


class Trigger(ExactRecord):
    root: Key
    parent: Key
    trigger_id: Key
    reason: Literal["rejected", "expired", "resource_change", "backend_failure"]
    source: Literal["synthetic_mock"]


class Revision(Safety):
    root: Key
    revision: StrictInt = Field(ge=1)
    record_id: Key
    parent: Key | None
    at: Time
    attempts: StrictInt = Field(ge=0, le=3)
    outcome: Literal["pending", "approved", "rejected", "not_requested", "recovery_required",
                     "interrupted", "no_action", "insufficient_evidence", "unresolved_conflict",
                     "infeasible", "no_change", "exhausted", "provider_failure"]
    trigger: Trigger | None = None
    review: ApprovalResult | None = None
    negotiation: NegotiationResult | None = None
    analysis: OrchestratorResult | None = None

    def identities(self):
        yield self.record_id
        if self.trigger:
            yield self.trigger.trigger_id
        if self.review:
            yield self.review.result_id
            yield self.review.trace.trace_id
            if self.review.decision:
                yield self.review.decision.decision_id

    def check_fresh(self):
        if self.review and self.outcome in ("pending", "approved") and self.review.reason != "refresh_and_review":
            if not fresh(self.review.origin, utc_now()):
                raise StaleResourceDataError("Evidence expired during commit.")
        if self.outcome == "no_action":
            check_analysis(self.analysis, utc_now())


def new_keys(record, previous):
    yield from record.identities()
    if previous is None or previous.trigger:
        if record.review and record.review.request:
            yield record.review.request.request_id
            yield record.review.request.portfolio.action.plan_reference
        origin = record.review.origin if record.review else record.negotiation
        if origin:
            yield origin.run_id
        analysis = origin.analysis if origin else record.analysis
        if analysis:
            yield analysis.workflow_id
            yield analysis.event.event_id


def check_analysis(analysis, at, since=None):
    from agents.core.negotiation_models import MAX_AGE

    try:
        times = tuple(evidence_times(analysis.model_dump()))
    except ValueError as exc:
        raise Conflict("Synthetic evidence required.") from exc
    if not times or max(times) > at or at - min(times) > MAX_AGE or (since and min(times) < since):
        raise StaleResourceDataError("Fresh observations required.")


def scope(analysis):
    event = analysis.event
    return event.event_type, event.department_code, event.forecast_hours, analysis.shift


def meaning(request):
    """Compare the selected commitments without labels, ordering or clock shifts."""
    return portfolio_meaning(request.portfolio.candidate, request.portfolio)


def portfolio_meaning(candidate, portfolio):
    needs = {}
    demand = {}
    for row in portfolio.requirements:
        group = row.kind, row.category, row.unit, row.department
        needs[row.requirement_id] = group
        if row.quantity:
            demand[group] = demand.get(group, 0) + row.quantity
    used = {claim.resource_id for plan in candidate.plans for claim in plan.claims}
    resources = {r.resource_id: (r.department, r.capacity, r.transfer_allowed, r.donor_protected)
                 for r in portfolio.resources if r.resource_id in used}
    assignments = []
    for key, resource in resources.items():
        totals = {}
        for plan in candidate.plans:
            for claim in plan.claims:
                if claim.resource_id == key:
                    req = needs[claim.requirement_id]
                    totals[req] = totals.get(req, 0) + claim.quantity
        assignments.append((resource, sorted(totals.items())))
    return sorted(demand.items()), sorted(assignments, key=repr)


def negotiation_outcome(origin):
    recommendation = origin.recommendation
    if recommendation.reason in ("repeated_candidate", "no_new_information"):
        return "no_change"
    if recommendation.reason == "catalog_exhausted":
        return "exhausted"
    return {"failed": "provider_failure", "limit_reached": "exhausted",
            "infeasible": "infeasible", "unresolved_conflict": "unresolved_conflict"
            }.get(recommendation.outcome, "insufficient_evidence")


def repeated(rows, request):
    return any(meaning(row.review.request) == meaning(request)
               for row in rows if row.review and row.review.request)


def validate_stop(rows, item):
    """Replay the evidence available at the recorded stop, without calling a provider."""
    origin = item.negotiation
    if origin:
        expected = negotiation_outcome(origin)
        if origin.recommendation.outcome == "compatible_hypothetical" and fresh(origin, item.at):
            from agents.core.approval_models import selected

            candidate = selected(origin)
            if candidate:
                if not any(row.review and row.review.request and
                           meaning(row.review.request) == portfolio_meaning(candidate, origin.context)
                           for row in rows):
                    raise Conflict("Missing replacement review.")
                expected = "no_change"
        allowed = (expected,)
    elif item.analysis:
        allowed = {
            "no_action_needed": ("no_action",),
            "optimization_infeasible": ("infeasible",),
            "analysis_failed": ("provider_failure",),
            "further_planning_required": ("provider_failure", "insufficient_evidence"),
        }.get(item.analysis.disposition, ("insufficient_evidence",))
    else:
        allowed = ("interrupted", "provider_failure", "insufficient_evidence")
    if item.outcome not in allowed:
        raise Conflict("Outcome differs from attempt evidence.")


def permitted(previous, trigger, at):
    if trigger.parent != previous.record_id or trigger.root != previous.root:
        return False
    if trigger.reason == "rejected":
        return previous.outcome == "rejected"
    if trigger.reason == "backend_failure":
        return previous.outcome == "approved"
    if trigger.reason == "expired":
        return bool(previous.review and not fresh(previous.review.origin, at))
    return previous.outcome not in ("recovery_required", "no_action")


def validate_step(rows, item):
    prev = rows[-1] if rows else None
    if (item.revision != len(rows) + 1 or item.parent != (prev.record_id if prev else None)
            or (prev and (item.root != prev.root or item.at < prev.at)) or item.at > utc_now()
            or item.attempts != (prev.attempts if prev else 0) + int(item.trigger is not None)):
        raise Conflict("Stale or inconsistent revision.")
    review = item.review
    if sum(x is not None for x in (review, item.trigger, item.analysis, item.negotiation)) > 1:
        raise Conflict("Mixed revision payloads.")
    if review and (item.outcome != review.approval_status or review.assessed_at > item.at):
        raise Conflict("Invalid review state.")
    if (review and item.outcome in ("pending", "approved") and review.reason != "refresh_and_review"
            and not fresh(review.origin, item.at)):
        if prev and prev.trigger:
            raise StaleResourceDataError("Replacement expired before persistence.")
        raise Conflict("Evidence expired before the recorded transition.")
    if not prev:
        if (not review or review.decision or review.error or item.root != review.origin.analysis.workflow_id
                or (review.request and review.reason == "refresh_and_review")):
            raise Conflict("Invalid workflow origin.")
    elif item.trigger:
        if item.outcome != "recovery_required" or not permitted(prev, item.trigger, item.at):
            raise Conflict("Invalid trigger.")
    elif prev.trigger:
        origin = review.origin if review else item.negotiation
        analysis = origin.analysis if origin else item.analysis
        if analysis:
            if scope(analysis) != scope(rows[0].review.origin.analysis):
                raise Conflict("Unrelated analysis.")
            check_analysis(analysis, item.at, prev.at)
        if review:
            if (item.outcome != "pending" or review.decision or review.error or not review.request
                    or repeated(rows, review.request)):
                raise Conflict("Replacement requires a different pending proposal.")
        else:
            validate_stop(rows, item)
    elif (prev.outcome != "pending" or not review or review.request != prev.review.request
          or review.origin != prev.review.origin or review.assessed_at < prev.review.assessed_at
          or (review.decision and review.decision.recorded_at < prev.review.assessed_at)):
        raise Conflict("A current pending request is required.")


class Run(TypedDict, total=False):
    reservation: Revision
    analysis: OrchestratorResult
    result: Revision


class AttemptLimit(Conflict):
    pass


class DurableWorkflow:
    def __init__(self, app, store: WorkflowStore):
        self.app = app
        self.store = store

    def history(self, root):
        return self.store.history(root)

    def recover(self, root):
        return self.history(root)[-1]

    def _save(self, prev, outcome, **payload):
        item = Revision(root=prev.root if prev else payload["review"].origin.analysis.workflow_id,
                        parent=prev.record_id if prev else None, record_id=new_id(), at=utc_now(),
                        attempts=(prev.attempts if prev else 0) + int("trigger" in payload),
                        revision=prev.revision + 1 if prev else 1, outcome=outcome, **payload, **flags())
        try:
            return self.store._append(item)
        except StaleResourceDataError:
            if prev and prev.trigger and payload:
                return self._save(prev, "insufficient_evidence")
            raise

    def prepare(self, negotiation):
        review = ApprovalWorkflow().prepare(negotiation)
        return self._save(None, review.approval_status, review=review)

    def _current(self, submitted):
        item = Revision.model_validate(submitted)
        current = self.recover(item.root)
        if current != item:
            raise Conflict("Obsolete workflow revision.")
        return current

    def decide(self, pending, decision=None, *, provider=None):
        item = self._current(pending)
        if item.outcome != "pending":
            raise Conflict("A pending review is required.")
        review = item.review
        session = ApprovalWorkflow()
        session._pending[review.request.request_id] = review.record_digest
        result = session.apply(review, decision, provider=provider)
        return self._save(item, result.approval_status, review=result)

    def abandon(self, reservation):
        item = self._current(reservation)
        if not item.trigger:
            raise Conflict("No interrupted attempt.")
        return self._save(item, "interrupted")

    def replan(self, trigger, inputs):
        """inputs.request() supplies a new observation, inputs.plan(analysis) a context and mock."""
        feedback = Trigger.model_validate(trigger)

        def reserve(state):
            try:
                prior = self.recover(feedback.root)
            except KeyError as exc:
                raise Conflict("Unknown feedback workflow.") from exc
            if not permitted(prior, feedback, utc_now()):
                raise Conflict("Invalid or obsolete feedback.")
            if prior.attempts >= self.store.limit:
                raise AttemptLimit("Attempt limit reached.")
            return {"reservation": self._save(prior, "recovery_required", trigger=feedback)}

        def analyze(state):
            item = state["reservation"]
            try:
                request = OrchestratorRequest.model_validate(checked_input(inputs.request()))
                initial = self.history(item.root)[0].review.origin.analysis
                if scope(request) != scope(initial) or request.event.created_at < item.at:
                    return {"result": self._save(item, "insufficient_evidence")}
                analysis = self.app.run(request)
                try:
                    check_analysis(analysis, utc_now(), item.at)
                except Conflict:
                    return {"result": self._save(item, "insufficient_evidence")}
            except (TimeoutError, ConnectionError, ProviderUnavailableError):
                return {"result": self._save(item, "provider_failure")}
            except (ValidationError, StaleResourceDataError):
                return {"result": self._save(item, "insufficient_evidence")}
            outcome = {"no_action_needed": "no_action", "analysis_failed": "provider_failure",
                       "optimization_infeasible": "infeasible"}.get(analysis.disposition)
            if analysis.disposition != "further_planning_required":
                return {"result": self._save(item, outcome or "insufficient_evidence", analysis=analysis)}
            return {"analysis": analysis}

        def evaluate(state):
            item, analysis = state["reservation"], state["analysis"]
            try:
                response = inputs.plan(analysis.model_copy(deep=True))
                if not isinstance(response, (tuple, list)) or len(response) != 2:
                    return {"result": self._save(item, "insufficient_evidence", analysis=analysis)}
                context, provider = response
                if not isinstance(provider, MockPlanningProvider):
                    return {"result": self._save(item, "insufficient_evidence", analysis=analysis)}
                try:
                    context = NegotiationContext.model_validate(checked_input(context))
                    context.bind(analysis, utc_now())
                except ValueError:
                    return {"result": self._save(item, "insufficient_evidence", analysis=analysis)}
                origin = self.app.negotiate(analysis, context, provider)
            except (TimeoutError, ConnectionError, ProviderUnavailableError):
                return {"result": self._save(item, "provider_failure", analysis=analysis)}
            except (ValidationError, StaleResourceDataError):
                return {"result": self._save(item, "insufficient_evidence", analysis=analysis)}
            recommendation = origin.recommendation
            outcome = negotiation_outcome(origin)
            if recommendation.outcome == "compatible_hypothetical":
                review = ApprovalWorkflow().prepare(origin)
                if review.request:
                    if repeated(self.history(item.root), review.request):
                        outcome = "no_change"
                    else:
                        return {"result": self._save(item, "pending", review=review)}
            return {"result": self._save(item, outcome, negotiation=origin)}

        graph = StateGraph(Run)
        graph.add_node("reserve", reserve)
        graph.add_node("analyze", analyze)
        graph.add_node("evaluate", evaluate)
        graph.add_edge(START, "reserve")
        graph.add_edge("reserve", "analyze")
        graph.add_conditional_edges("analyze", lambda s: END if s.get("result") else "evaluate")
        graph.add_edge("evaluate", END)
        return graph.compile().invoke({}, config={"recursion_limit": 6})["result"]
