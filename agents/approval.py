"""Two explicit bounded graphs. The in-memory guard is scoped to one orchestrator."""

from threading import Lock
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from agents.core.approval_models import ApprovalRequest, Decision, check_ids, checked_input, fresh, make_request, selected
from agents.core.approval_result import ApprovalResult, Error, finalize
from agents.core.enums import ApprovalStatus
from agents.core.exceptions import ApprovalRequiredError, ProviderUnavailableError
from agents.core.models import new_id, utc_now
from agents.core.negotiation_result import NegotiationResult
from agents.tools.approval_provider import DecisionProvider


class ReviewState(TypedDict, total=False):
    origin: NegotiationResult
    prior: ApprovalResult
    request: ApprovalRequest | None
    supplied: Decision | dict | None
    decision: Decision | None
    error: Error | None
    result: ApprovalResult


def prepare(state):
    origin = state["origin"]
    at = utc_now()
    if not selected(origin) or not fresh(origin, at):
        return {"request": None}
    return {"request": make_request(origin, new_id(), new_id(), at)}


def finish(state):
    at = utc_now()
    origin, request = state["origin"], state["request"]
    if "prior" not in state and request and not fresh(origin, at):
        request = None
    return {"result": finalize(origin, request, state.get("decision"), state.get("error"),
                               at, new_id(), new_id())}


def graph(first, operation):
    builder = StateGraph(ReviewState)
    builder.add_node(first, operation)
    builder.add_node("finalize_review", finish)
    builder.add_edge(START, first)
    builder.add_edge(first, "finalize_review")
    builder.add_edge("finalize_review", END)
    return builder.compile()


class ApprovalWorkflow:
    """Retain only local identities and current pending digests. No durable state."""

    def __init__(self):
        self._lock = Lock()
        self._pending = {}
        self._used = set()

    def _current(self, prior):
        if (prior.approval_status != ApprovalStatus.PENDING or not prior.request
                or self._pending.get(prior.request.request_id) != prior.record_digest):
            raise ApprovalRequiredError("A current pending review from this workflow is required.")

    def _commit_local(self, result, prior=None):
        with self._lock:
            if prior:
                self._current(prior)
            request = result.request
            if request and result.approval_status in (ApprovalStatus.PENDING, ApprovalStatus.APPROVED):
                now = utc_now()
                if not fresh(result.origin, now) and result.reason != "refresh_and_review":
                    result = finalize(result.origin, request if prior else None, None, result.error,
                                      now, result.result_id, result.trace.trace_id)
                    request = result.request
            ids = [result.result_id, result.trace.trace_id]
            if request and not prior:
                ids.extend([request.request_id, request.portfolio.action.plan_reference])
            if result.decision:
                ids.append(result.decision.decision_id)
            if self._used.intersection(ids):
                raise ValueError("Reused review identity.")
            self._used.update(ids)
            if request:
                if result.approval_status == ApprovalStatus.PENDING:
                    self._pending[request.request_id] = result.record_digest
                else:
                    del self._pending[request.request_id]
            return result

    def prepare(self, negotiation: NegotiationResult | dict):
        origin = NegotiationResult.model_validate(checked_input(negotiation))
        state = graph("check_portfolio", prepare).invoke({"origin": origin}, config={"recursion_limit": 5})
        return self._commit_local(state["result"])

    def apply(self, review: ApprovalResult | dict, decision: Decision | dict | None = None,
              *, provider: DecisionProvider | None = None):
        prior = ApprovalResult.model_validate(review)
        if provider is not None and decision is not None:
            raise ValueError("Supply a decision or a provider.")
        with self._lock:
            self._current(prior)

        def consume(state):
            request = state["request"]
            raw = state["supplied"]
            if provider is not None:
                try:
                    raw = provider.retrieve(request.model_copy(deep=True))
                except (TimeoutError, ConnectionError, ProviderUnavailableError):
                    return {"error": "provider_unavailable"}
                except ValidationError:
                    return {"error": "invalid_decision"}
            if raw is None:
                return {"error": "missing_response" if provider is not None else None}
            try:
                record = Decision.model_validate(raw)
                at = utc_now()
                record.bind(request, at)
                if record.recorded_at < prior.assessed_at:
                    raise ValueError("Decision predates the latest pending state.")
                check_ids(prior.origin, record.decision_id, request.request_id,
                          request.portfolio.action.plan_reference)
                if record.status == ApprovalStatus.APPROVED and not fresh(prior.origin, at):
                    return {"decision": None}
            except ValueError:
                return {"error": "invalid_decision"}
            return {"decision": record}

        initial = ReviewState(origin=prior.origin, request=prior.request, prior=prior, supplied=decision)
        state = graph("validate_decision", consume).invoke(initial, config={"recursion_limit": 5})
        return self._commit_local(state["result"], prior)
