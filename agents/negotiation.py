"""Opt-in coordination after analysis. No specialist calls or allocator."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from agents.core.exceptions import ProviderUnavailableError
from agents.core.models import new_id, utc_now
from agents.core.negotiation_models import MAX_ALTERNATIVES, NegotiationContext, safety
from agents.core.negotiation_result import (
    NegotiationResult, Recommendation, Round, evaluate_round, prerequisite, query_for,
    trace_for, transcript_digest,
)
from agents.core.orchestrator_models import OrchestratorResult
from agents.core.validation import detached
from agents.tools.negotiation_provider import CandidateBatch, PlanningProvider


class State(TypedDict, total=False):
    analysis: OrchestratorResult
    context: NegotiationContext
    run_id: str
    rounds: tuple[Round, ...]
    decision: Recommendation | None
    result: NegotiationResult


def initialize(state):
    analysis, context = state["analysis"], state["context"]
    context.bind(analysis, utc_now())
    run_id = new_id()
    context.check_generated(analysis, run_id)
    return dict(run_id=run_id, rounds=(), decision=prerequisite(analysis, context))


def finalize(state):
    analysis, context, rounds = state["analysis"], state["context"], state["rounds"]
    run_id, decision, now = state["run_id"], state["decision"], utc_now()
    context.bind(analysis, now)
    traces = [trace_for(run_id, i, row.received_at, "evaluate_candidates") for i, row in enumerate(rounds)]
    traces.append(trace_for(run_id, len(rounds), now, decision.reason))
    return dict(result=NegotiationResult(
        run_id=run_id, analysis=analysis, context=context, rounds=rounds, completed_at=now,
        recommendation=decision, traces=traces, transcript_digest=transcript_digest(run_id, context, rounds, now),
        **safety(),
    ))


class Negotiator:
    def __init__(self, provider: PlanningProvider):
        self.provider = provider
        graph = StateGraph(State)
        graph.add_node("validate_request", initialize)
        graph.add_node("retrieve_and_check", self.retrieve_and_check)
        graph.add_node("finalize", finalize)
        graph.add_edge(START, "validate_request")
        for name in ("validate_request", "retrieve_and_check"):
            graph.add_conditional_edges(name, lambda s: s["decision"] is None,
                                        {True: "retrieve_and_check", False: "finalize"})
        graph.add_edge("finalize", END)
        self.graph = graph.compile()

    def retrieve_and_check(self, state):
        context, rounds = state["context"], state["rounds"]
        at = utc_now()
        context.bind(state["analysis"], at)
        query = query_for(state["run_id"], context, rounds, at)
        batch = error = None
        try:
            raw = self.provider.retrieve(query.model_copy(deep=True))
        except (ProviderUnavailableError, TimeoutError, ConnectionError):
            error = "provider_unavailable"
        except ValidationError:
            error = "invalid_response"
        else:
            if raw is None:
                error = "missing_response"
            else:
                try:
                    batch = CandidateBatch.model_validate(raw)
                    batch.check(query, {c.candidate_id: c for c in context.candidates}, utc_now())
                except ValueError:
                    batch, error = None, "invalid_response"
        received = utc_now()
        context.bind(state["analysis"], received)
        row, decision = evaluate_round(context, query, batch, error, received)
        return dict(rounds=(*rounds, row), decision=decision)

    def run(self, analysis: OrchestratorResult | dict, context: NegotiationContext | dict):
        initial = State(analysis=OrchestratorResult.model_validate(detached(analysis)),
                        context=NegotiationContext.model_validate(context))
        output = self.graph.invoke(initial, config={"recursion_limit": MAX_ALTERNATIVES + 5})
        result = NegotiationResult.model_validate(output["result"])
        result.context.bind(result.analysis, utc_now())
        return result
