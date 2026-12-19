"""Revalidate standalone outcomes from local evidence and optional mock plans."""

from typing import Literal, TypedDict

from pydantic import AwareDatetime, StrictBool, model_validator

from agents.core.enums import AgentName, DataSource, FindingSeverity, FindingStatus
from agents.core.equipment_agent_models import (
    Advisory, Checked, Count, EquipmentAgentInput, EquipmentAssessment, KnownCategory,
    Observation, Ref, validate_assessment,
)
from agents.core.models import AgentFinding, AgentTrace, WorkflowError, utc_now
from agents.tools.equipment_optimization_adapter import (
    EquipmentPlan, PlanningRequest, eligible_candidates,
)
from agents.tools.reasoning_policy import SYNTHETIC_DEPARTMENTS


Outcome = Literal["no_shortage", "shortage_detected", "plan_available",
                  "optimization_infeasible", "insufficient_data", "failed"]
RECOMMENDATIONS = {
    "no_shortage": "continue_monitoring",
    "shortage_detected": "review_shortage",
    "plan_available": "review_hypothetical_plan",
    "optimization_infeasible": "review_constraints",
    "insufficient_data": "retrieve_missing_evidence",
    "failed": "retry_analysis",
}
MESSAGES = {
    "missing_requirements": "Explicit equipment requirements unavailable.",
    "stale_resource_data": "Refresh equipment evidence.",
    "invalid_resource_data": "Invalid equipment evidence.",
    "provider_unavailable": "Equipment resource provider unavailable.",
    "optimization_unavailable": "Equipment planning unavailable.",
    "invalid_optimization": "Invalid hypothetical equipment plan.",
    "llm_failure": "Optional reasoning unavailable.",
    "inconsistent_response": "Optional reasoning contradicted evidence.",
}
STEPS = ("initialize", "retrieve", "assess", "optimize", "reason", "find", "finalize")


def issue(code):
    return WorkflowError(
        agent_name=AgentName.EQUIPMENT, error_code=code, message=MESSAGES[code],
        retryable=code in {"provider_unavailable", "optimization_unavailable", "llm_failure"},
    )


class EquipmentReasoning(Checked):
    outcome: Outcome
    recommendation: Ref
    shortages: dict[KnownCategory, Count] | None
    projected_equipment_shortage: Count | None
    evidence_refs: tuple[Ref, ...]


def deterministic(request, observation, assessment, plan, errors):
    refs = []
    if request.context:
        refs.append(request.context.requirements_id)
    if observation:
        refs.append(observation.snapshot.snapshot_id)
    if plan:
        refs.append(plan.plan_id)
    if errors and errors[0].error_code in {
        "invalid_resource_data", "provider_unavailable", "optimization_unavailable", "invalid_optimization",
    }:
        outcome = "failed"
    elif assessment is None:
        outcome = "insufficient_data"
    elif plan:
        outcome = "plan_available" if plan.status == "feasible" else "optimization_infeasible"
    else:
        outcome = "shortage_detected" if assessment.projected_shortage else "no_shortage"
    return EquipmentReasoning(
        outcome=outcome, recommendation=RECOMMENDATIONS[outcome], evidence_refs=refs,
        shortages=({r.category: r.projected_shortage for r in assessment.categories}
                   if assessment else None),
        projected_equipment_shortage=assessment.projected_shortage if assessment else None,
    )


def eligible(request, observation, reasoning):
    return (
        reasoning.outcome in {"no_shortage", "shortage_detected"}
        and request.event.department_code in SYNTHETIC_DEPARTMENTS
        and observation is not None and observation.snapshot.data_source == DataSource.SYNTHETIC_MOCK
        and all(asset.category != "unknown" for asset in observation.assets)
        and request.context is not None and not request.context.candidates
        and bool(reasoning.shortages) and reasoning.projected_equipment_shortage <= 999999
    )


def finding_fields(request, reasoning):
    count = reasoning.projected_equipment_shortage
    return dict(
        agent_name=AgentName.EQUIPMENT, department_code=request.event.department_code,
        status={"failed": FindingStatus.FAILED, "insufficient_data": FindingStatus.INSUFFICIENT_DATA,
                "optimization_infeasible": FindingStatus.INFEASIBLE}.get(reasoning.outcome, FindingStatus.SUCCESS),
        severity=FindingSeverity.INFO if reasoning.outcome == "no_shortage" else FindingSeverity.WARNING,
        summary=f"Explicit equipment shortage {count if count is not None else 'unknown'}. "
                f"Recommendation {reasoning.recommendation}.",
        constraints=["Observed availability only. No forecast, clinical suitability or maintenance prediction.",
                     "Transfer eligibility requires separate evidence. Any plan is hypothetical."],
        evidence_refs=list(reasoning.evidence_refs),
    )


class EquipmentAgentResult(EquipmentAgentInput, Advisory):
    run_id: Ref
    agent_name: Literal[AgentName.EQUIPMENT]
    observation: Observation | None
    assessment: EquipmentAssessment | None
    planning_request: PlanningRequest | None
    optimization: EquipmentPlan | None
    optimization_performed: StrictBool
    outcome: Outcome
    reasoning: EquipmentReasoning
    reasoning_source: Literal["groq", "deterministic_fallback"]
    finding: AgentFinding
    errors: list[WorkflowError]
    traces: list[AgentTrace]
    completed_at: AwareDatetime

    @model_validator(mode="before")
    @classmethod
    def metadata(cls, raw):
        if isinstance(raw, dict):
            for key, model in (("event", cls.model_fields["event"].annotation), ("finding", AgentFinding),
                               ("traces", AgentTrace), ("errors", WorkflowError)):
                values = raw.get(key)
                if key in ("event", "finding"):
                    values = [values]
                if not isinstance(values, (list, tuple)) or any(
                    not isinstance(v, (dict, model)) or not model.model_fields.keys() <= dict(v).keys()
                    for v in values
                ):
                    raise ValueError("Missing equipment record metadata.")
        return raw

    @model_validator(mode="after")
    def consistency(self):
        obs, assessment, plan = self.observation, self.assessment, self.optimization
        validate_assessment(self, obs, assessment)
        if obs and not obs.fresh(self.completed_at):
            raise ValueError("Stale observation.")
        req = self.planning_request
        if self.optimization_performed != (plan is not None) or (plan and not req):
            raise ValueError("Planning flag mismatch.")
        if req:
            if (not assessment or req.assessment != assessment or req.run_id != self.run_id
                    or req.captured_at != obs.snapshot.captured_at
                    or req.candidates != eligible_candidates(self.context, obs, assessment, req.requested_at)):
                raise ValueError("Planning request mismatch.")
            if plan:
                plan.verify(req, self.completed_at)
        canonical = deterministic(self, obs, assessment, plan, self.errors)
        if (canonical != self.reasoning or self.outcome != canonical.outcome
                or len(set(canonical.evidence_refs)) != len(canonical.evidence_refs)
                or any(getattr(self.finding, k) != v for k, v in finding_fields(self, canonical).items())):
            raise ValueError("Equipment reasoning or finding mismatch.")
        codes = [e.error_code for e in self.errors]
        external = eligible(self, obs, canonical)
        if not obs:
            allowed = ["stale_resource_data", "invalid_resource_data", "provider_unavailable"]
        elif not self.context:
            allowed = ["missing_requirements"]
        elif req and not plan:
            allowed = ["optimization_unavailable", "invalid_optimization"]
        else:
            allowed = [None, "llm_failure", "inconsistent_response"] if external else [None]
        if (len(codes) > 1 or (codes or [None])[0] not in allowed
                or self.reasoning_source == "groq" and (not external or codes)):
            raise ValueError("Invalid reasoning provenance or failure.")
        expected = [s for s in STEPS if (s != "assess" or assessment) and (s != "optimize" or req)]
        if ([t.activity for t in self.traces] != expected
                or len({t.trace_id for t in self.traces}) != len(expected)
                or any(t.agent_name != self.agent_name or t.message != t.activity for t in self.traces)
                or any(a.created_at > b.created_at for a, b in zip(self.traces, self.traces[1:]))
                or not self.event.created_at <= self.traces[0].created_at <= self.finding.created_at
                <= self.traces[-1].created_at <= self.completed_at <= utc_now()
                or obs and obs.snapshot.captured_at > self.traces[1].created_at
                or assessment and not self.traces[0].created_at <= assessment.assessed_at <= self.traces[2].created_at
                or req and req.requested_at > self.traces[3].created_at
                or plan and plan.generated_at > self.traces[3].created_at):
            raise ValueError("Invalid equipment timeline.")
        for error in self.errors:
            template = issue(error.error_code)
            if (error != template.model_copy(update={"created_at": error.created_at})
                    or not self.traces[0].created_at <= error.created_at <= self.finding.created_at):
                raise ValueError("Inconsistent equipment error.")
        return self


class EquipmentAgentState(TypedDict, total=False):
    request: EquipmentAgentInput
    run_id: str
    observation: Observation | None
    assessment: EquipmentAssessment | None
    planning_request: PlanningRequest | None
    optimization: EquipmentPlan | None
    reasoning: EquipmentReasoning
    reasoning_source: str
    finding: AgentFinding
    errors: list[WorkflowError]
    traces: list[AgentTrace]
    result: EquipmentAgentResult
