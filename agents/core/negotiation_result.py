"""Deterministically replay a bounded coordination transcript at the assessment time."""

from typing import Literal

from pydantic import Field, StrictBool, model_validator

from agents.core.enums import AgentName
from agents.core.models import AgentTrace, utc_now
from agents.core.negotiation_conflicts import Assessment, assess
from agents.core.negotiation_models import (
    MAX_ALTERNATIVES, Advisory, Checked, Key, NegotiationContext, Time, fingerprint,
)
from agents.core.orchestrator_models import OrchestratorResult
from agents.tools.negotiation_provider import CandidateBatch, PlanQuery


class Round(Checked):
    query: PlanQuery
    received_at: Time
    batch: CandidateBatch | None
    error: Literal["provider_unavailable", "invalid_response", "missing_response"] | None
    assessments: tuple[Assessment, ...]


class Recommendation(Checked):
    outcome: Literal["no_negotiation_required", "compatible_hypothetical", "unresolved_conflict",
                     "infeasible", "insufficient_evidence", "failed", "limit_reached"]
    reason: Key
    candidate_id: Key | None = None
    human_review: StrictBool
    simulation_available: StrictBool


def stop(outcome, reason, candidate=None, *, review=True):
    return Recommendation(outcome=outcome, reason=reason, candidate_id=candidate,
                          human_review=review, simulation_available=False)


def prerequisite(analysis, context):
    if analysis.disposition in ("insufficient_evidence", "analysis_failed", "unsupported_event"):
        return stop("insufficient_evidence", "analysis_incomplete")
    if not context.requirements:
        return stop("insufficient_evidence", "missing_requirements")
    if not any(r.quantity for r in context.requirements):
        # Only the submitted scope is empty. The source workflow can still require review.
        review = analysis.disposition != "no_action_needed"
        reason = "zero_scope_analysis_unresolved" if review else "zero_requirements"
        return stop("no_negotiation_required", reason, review=review)
    if analysis.disposition != "further_planning_required":
        return stop("unresolved_conflict", "analysis_requires_review")
    if not context.policy or not context.policy.enabled:
        return stop("insufficient_evidence", "policy_unavailable")
    if not context.candidates:
        return stop("insufficient_evidence", "missing_candidates")
    return None


def query_for(run_id, context, rounds, at):
    return PlanQuery(run_id=run_id, request_id=context.request_id, context_digest=fingerprint(context),
                     snapshot_id=context.snapshot_id, scenario_id=context.scenario_id,
                     round_index=len(rounds), requested_at=at,
                     excluded=sorted({a.candidate_id for r in rounds for a in r.assessments}))


def signature(candidate):
    # Ignore labels and plan boundaries when the simultaneous resource use is identical.
    totals = {}
    for plan in candidate.plans:
        for claim in plan.claims:
            key = claim.requirement_id, claim.resource_id
            totals[key] = totals.get(key, 0) + claim.quantity
    return tuple(sorted(totals.items()))


def evaluate_round(context, query, batch, error, at):
    catalog = {c.candidate_id: c for c in context.candidates}
    if (batch is None) != (error is not None):
        raise ValueError("Inconsistent provider record.")
    rows = []
    if error:
        decision = stop("insufficient_evidence" if error == "missing_response" else "failed", error)
    else:
        batch.check(query, catalog, at)
        seen = {signature(catalog[k]) for k in query.excluded}
        ids = sorted(batch.candidate_ids)
        repeated = False
        for key in ids:
            candidate = catalog[key]
            identity = signature(candidate)
            repeated |= identity in seen
            seen.add(identity)
            rows.append(assess(context, candidate))
        valid = [r for r in rows if r.disposition == "compatible"]
        if batch.status == "infeasible":
            decision = stop("infeasible", "provider_infeasible")
        elif not ids:
            decision = (stop("unresolved_conflict", "no_new_information") if query.round_index
                        else stop("insufficient_evidence", "missing_candidates"))
        elif repeated:
            decision = stop("unresolved_conflict", "repeated_candidate")
        elif len(valid) > 1:
            decision = stop("unresolved_conflict", "unranked_alternatives")
        elif valid:
            decision = stop("compatible_hypothetical", "explicit_checks_passed", valid[0].candidate_id)
        elif any(r.disposition == "partial_review" for r in rows):
            decision = stop("unresolved_conflict", "partial_review")
        elif any(r.disposition == "partial_disallowed" for r in rows):
            decision = stop("unresolved_conflict", "partial_disallowed")
        elif any(c.code in ("missing_eligibility", "schedule_unverified") for r in rows for c in r.conflicts):
            decision = stop("insufficient_evidence", "missing_constraints")
        elif query.round_index == MAX_ALTERNATIVES:
            decision = stop("limit_reached", "alternative_limit")
        elif set(ids).union(query.excluded) == catalog.keys():
            decision = stop("unresolved_conflict", "catalog_exhausted")
        else:
            decision = None
    return Round(query=query, received_at=at, batch=batch, error=error, assessments=rows), decision


def trace_for(run_id, index, at, activity):
    return AgentTrace(trace_id=f"{run_id}-{index}", agent_name=AgentName.ORCHESTRATOR,
                      activity=activity, message=activity, created_at=at)


class NegotiationResult(Advisory):
    run_id: Key
    analysis: OrchestratorResult
    context: NegotiationContext
    rounds: tuple[Round, ...] = Field(max_length=MAX_ALTERNATIVES + 1)
    recommendation: Recommendation
    traces: tuple[AgentTrace, ...]
    completed_at: Time
    transcript_digest: Key

    @model_validator(mode="after")
    def replay(self):
        self.context.bind(self.analysis, self.completed_at)
        if self.completed_at > utc_now():
            raise ValueError("Future decision.")
        decision = prerequisite(self.analysis, self.context)
        previous = self.context.observed_at
        traces = []
        for i, row in enumerate(self.rounds):
            if decision or not previous <= row.query.requested_at <= row.received_at <= self.completed_at:
                raise ValueError("Unexpected round.")
            query = query_for(self.run_id, self.context, self.rounds[:i], row.query.requested_at)
            expected, decision = evaluate_round(self.context, query, row.batch, row.error, row.received_at)
            if row != expected:
                raise ValueError("Inconsistent negotiation history.")
            previous = row.received_at
            traces.append(trace_for(self.run_id, i, previous, "evaluate_candidates"))
        if self.recommendation != decision:
            raise ValueError("Unsubstantiated recommendation.")
        traces.append(trace_for(self.run_id, len(traces), self.completed_at, decision.reason))
        self.context.check_generated(self.analysis, self.run_id, traces)
        if tuple(traces) != self.traces or self.transcript_digest != transcript_digest(
            self.run_id, self.context, self.rounds, self.completed_at
        ):
            raise ValueError("Changed negotiation transcript.")
        return self


def transcript_digest(run_id, context, rounds, completed_at):
    from hashlib import sha256

    values = [run_id, fingerprint(context), completed_at.isoformat(), *(fingerprint(r) for r in rounds)]
    return sha256("\n".join(values).encode()).hexdigest()
