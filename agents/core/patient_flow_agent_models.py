"""Deterministic, evidence-bound flow assessment and workflow records."""

from enum import StrEnum
from hashlib import sha256
from typing import Literal, TypedDict

from pydantic import StrictBool, model_validator

from agents.core.enums import AgentName, DataSource, FindingSeverity, FindingStatus
from agents.core.exceptions import StaleResourceDataError
from agents.core.models import AgentFinding, AgentTrace, HospitalEvent, WorkflowError, utc_now
from agents.core.patient_flow_models import (
    FlowModel, FlowObservation, Identity, PatientFlowAgentInput, PatientFlowContext, Timestamp, WaitEstimate, WaitRequest,
)
from agents.tools.reasoning_policy import SYNTHETIC_DEPARTMENTS


class Bottleneck(StrEnum):
    QUEUE = "queue_congestion"
    ADMISSION = "admission_congestion"
    OBSERVED = "observed_wait"
    ESTIMATED = "estimated_wait"
    TRANSFER = "transfer_logistics"
    CLEARED = "cleared_discharge_logistics"
    CAPACITY = "admission_capacity"


Outcome = Literal["no_bottleneck", "review_required", "insufficient_data", "failed"]
STEPS = ("initialize", "retrieve_observation", "assess_current_flow", "retrieve_waiting_estimate",
         "evaluate_bottlenecks", "generate_reasoning", "generate_finding", "finalize_result")
OBS_ERRORS = {
    "missing_observation": "Flow observation missing.",
    "invalid_resource_data": "Invalid flow observation.",
    "stale_resource_data": "Refresh flow observation.",
    "provider_unavailable": "Flow provider unavailable.",
}
WAIT_ERRORS = {
    "missing_estimate": "Requested waiting estimate missing.",
    "invalid_forecast": "Invalid waiting estimate.",
    "estimate_unavailable": "Waiting estimate provider unavailable.",
}
LLM_ERRORS = {
    "llm_failure": "Optional flow reasoning unavailable.",
    "inconsistent_response": "Optional flow reasoning contradicted evidence.",
}


def error_record(code):
    return WorkflowError(
        agent_name=AgentName.PATIENT_FLOW, error_code=code,
        message=(OBS_ERRORS | WAIT_ERRORS | LLM_ERRORS)[code],
        retryable=code in {"provider_unavailable", "estimate_unavailable", "llm_failure"},
    )


class FlowAssessment(FlowModel):
    bottlenecks: tuple[Bottleneck, ...]
    missing: tuple[Identity, ...]
    complete: StrictBool


def assess_current_flow(context, obs):
    issues, missing = [], []
    if obs is None:
        return (), ("observation",)
    policy = context.policy if context else None
    for field in ("queue_count", "waiting_for_admission", "observed_average_wait_minutes", "transfer_delays"):
        if getattr(obs, field) is None:
            missing.append(field)
    if not policy:
        missing.append("policy")
    else:
        if obs.queue_count is not None and obs.queue_count > policy.queue_limit:
            issues.append(Bottleneck.QUEUE)
        if obs.waiting_for_admission is not None and obs.waiting_for_admission > policy.admission_limit:
            issues.append(Bottleneck.ADMISSION)
        wait = obs.observed_average_wait_minutes
        if wait is not None and wait > policy.wait_limit_minutes:
            issues.append(Bottleneck.OBSERVED)
        if policy.capacity_review_at_or_below is not None and obs.waiting_for_admission:
            if not obs.capacity:
                missing.append("capacity")
            elif obs.capacity.available_beds <= policy.capacity_review_at_or_below:
                issues.append(Bottleneck.CAPACITY)
    if obs.transfer_delays:
        issues.append(Bottleneck.TRANSFER)
    if not obs.clearance or not obs.clearance.authorized_clearance_confirmed:
        missing.append("clearance")
    elif obs.clearance.delayed_count is None:
        missing.append("cleared_discharge_delays")
    elif obs.clearance.delayed_count:
        issues.append(Bottleneck.CLEARED)
    return tuple(issues), tuple(missing)


def evaluate(current, context, estimate):
    issues, missing = current
    if context and context.window_hours and "observation" not in missing:
        if estimate is None:
            missing += ("estimate",)
        elif context.policy and estimate.estimated_average_wait_minutes > context.policy.wait_limit_minutes:
            issues += (Bottleneck.ESTIMATED,)
    return FlowAssessment(bottlenecks=issues, missing=missing, complete=not missing)


class FlowReasoning(FlowModel):
    outcome: Outcome
    recommendations: tuple[Identity, ...]
    evidence_refs: tuple[Identity, ...]


def deterministic(assessment, observation, estimate, errors):
    recommendations = tuple("review_" + b.value for b in assessment.bottlenecks)
    if errors and errors[0].error_code in ("invalid_resource_data", "provider_unavailable"):
        outcome = "failed"
        recommendations = ("retry_analysis",)
    elif not assessment.complete:
        outcome = "insufficient_data"
        recommendations += ("retrieve_missing_evidence",)
    elif recommendations:
        outcome = "review_required"
    else:
        outcome = "no_bottleneck"
        recommendations = ("continue_monitoring",)
    refs = observation.references if observation else ()
    if estimate:
        refs += (estimate.estimate_id,)
    return FlowReasoning(outcome=outcome, recommendations=recommendations, evidence_refs=refs)


def eligible(event, obs, estimate, assessment):
    return (
        assessment.complete and obs is not None and event.department_code in SYNTHETIC_DEPARTMENTS
        and all(item.data_source == DataSource.SYNTHETIC_MOCK
                for item in (obs, obs.capacity, obs.clearance, estimate) if item is not None)
    )


def finding_fields(event, reasoning):
    status = {"failed": FindingStatus.FAILED, "insufficient_data": FindingStatus.INSUFFICIENT_DATA}
    return dict(
        agent_name=AgentName.PATIENT_FLOW, department_code=event.department_code,
        status=status.get(reasoning.outcome, FindingStatus.SUCCESS),
        severity=FindingSeverity.INFO if reasoning.outcome == "no_bottleneck" else FindingSeverity.WARNING,
        summary="Operational flow review. " + ", ".join(reasoning.recommendations),
        constraints=["Queues may overlap. No clinical urgency or bed shortage inferred.",
                     "Clearance does not imply departure or released capacity."],
        evidence_refs=list(reasoning.evidence_refs),
    )


def evidence_digest(run_id, event, context, observation, wait_request, estimate):
    """Bind the exact validated inputs even when changes leave all thresholds unchanged.

    This detects inconsistent copies. It does not authenticate the provider.
    """
    inputs = (event, context, observation, wait_request, estimate)
    parts = [run_id, *(item.model_dump_json() if item is not None else "null" for item in inputs)]
    return sha256("\n".join(parts).encode()).hexdigest()


class PatientFlowAgentResult(PatientFlowAgentInput):
    context: PatientFlowContext | None
    run_id: Identity
    evidence_digest: Identity
    agent_name: Literal[AgentName.PATIENT_FLOW]
    observation: FlowObservation | None
    wait_request: WaitRequest | None
    estimate: WaitEstimate | None
    assessment: FlowAssessment
    assessed_at: Timestamp
    completed_at: Timestamp
    outcome: Outcome
    reasoning: FlowReasoning
    reasoning_source: Literal["groq", "deterministic_fallback"]
    finding: AgentFinding
    errors: list[WorkflowError]
    traces: list[AgentTrace]
    synthetic_only: Literal[True]
    executable: Literal[False]
    execution_performed: Literal[False]
    optimization_performed: Literal[False]
    resource_change_requires_approval: Literal[True]
    backend_revalidation_required: Literal[True]

    @model_validator(mode="before")
    @classmethod
    def require_metadata(cls, raw):
        if isinstance(raw, dict):
            for key, model in (("event", HospitalEvent), ("finding", AgentFinding),
                               ("errors", WorkflowError), ("traces", AgentTrace)):
                values = raw.get(key)
                if key in ("event", "finding"):
                    values = [values]
                if not isinstance(values, (list, tuple)) or any(
                    not isinstance(item, (dict, model)) or not model.model_fields.keys() <= dict(item).keys()
                    for item in values
                ):
                    raise ValueError("Missing flow result metadata.")
        return raw

    def check_errors(self):
        allowed = None
        if not self.observation:
            allowed = OBS_ERRORS
        elif self.wait_request and not self.estimate:
            allowed = WAIT_ERRORS
        external = eligible(self.event, self.observation, self.estimate, self.assessment)
        if self.reasoning_source == "groq" and (not external or self.errors):
            raise ValueError("External reasoning provenance mismatch.")
        if allowed is None and self.errors and external:
            allowed = LLM_ERRORS
        if len(self.errors) != int(allowed is not None):
            raise ValueError("Inconsistent error count.")
        for error in self.errors:
            if (error.error_code not in allowed or error != error_record(error.error_code).model_copy(
                update={"created_at": error.created_at}
            ) or not self.traces[0].created_at <= error.created_at <= self.finding.created_at):
                raise ValueError("Inconsistent flow error.")

    @model_validator(mode="after")
    def verify(self):
        obs, req, estimate = self.observation, self.wait_request, self.estimate
        steps = tuple(step for step in STEPS if (
            (step != "assess_current_flow" or obs) and (step != "retrieve_waiting_estimate" or req)
        ))
        if (tuple(t.activity for t in self.traces) != steps
                or any(t.agent_name != self.agent_name or t.message != t.activity for t in self.traces)
                or any(a.created_at > b.created_at for a, b in zip(self.traces, self.traces[1:]))):
            raise ValueError("Flow trace mismatch.")
        times = {t.activity: t.created_at for t in self.traces}
        if not (self.event.created_at <= times["initialize"] <= self.assessed_at
                <= times["evaluate_bottlenecks"] <= self.finding.created_at
                <= times["generate_finding"] <= self.completed_at <= utc_now()
                and times["finalize_result"] <= self.completed_at):
            raise ValueError("Invalid flow timeline.")
        ids = [self.run_id, self.event.event_id, self.finding.finding_id, *(t.trace_id for t in self.traces)]
        if obs:
            ids.extend(obs.references)
            if obs.department_code != self.event.department_code or obs.observed_at > times["retrieve_observation"]:
                raise ValueError("Observation mismatch.")
            try:
                obs.require_fresh(self.assessed_at)
                obs.require_fresh(self.completed_at)
            except StaleResourceDataError:
                raise ValueError("Expired flow evidence.") from None
        if bool(req) != bool(obs and self.window) or (estimate and not req):
            raise ValueError("Missing or unexpected estimate request.")
        if req:
            ids.append(req.request_id)
            if (req.run_id != self.run_id or req.event_id != self.event.event_id
                    or req.observation_id != obs.observation_id or req.department_code != obs.department_code
                    or req.observed_at != obs.observed_at or req.observation_source != obs.data_source
                    or req.window_hours != self.window
                    or not times["assess_current_flow"] <= req.requested_at
                    <= times["retrieve_waiting_estimate"] <= self.assessed_at):
                raise ValueError("Estimate request mismatch.")
            if estimate:
                estimate.verify(req, obs.references, times["retrieve_waiting_estimate"])
                ids.append(estimate.estimate_id)
        if len(set(ids)) != len(ids):
            raise ValueError("Flow evidence identity collision.")
        if self.evidence_digest != evidence_digest(self.run_id, self.event, self.context, obs, req, estimate):
            raise ValueError("Flow evidence changed since assessment.")
        expected = evaluate(assess_current_flow(self.context, obs), self.context, estimate)
        if expected != self.assessment:
            raise ValueError("Flow assessment mismatch.")
        self.check_errors()
        canonical = deterministic(expected, obs, estimate, self.errors)
        if (canonical != self.reasoning or self.outcome != canonical.outcome
                or any(getattr(self.finding, k) != v for k, v in finding_fields(self.event, canonical).items())):
            raise ValueError("Flow findings contradict evidence.")
        return self


class PatientFlowState(TypedDict, total=False):
    request: PatientFlowAgentInput
    run_id: str
    observation: FlowObservation | None
    current: tuple
    wait_request: WaitRequest | None
    estimate: WaitEstimate | None
    assessment: FlowAssessment
    assessed_at: Timestamp
    evidence_digest: str
    reasoning: FlowReasoning
    reasoning_source: str
    finding: AgentFinding
    errors: list[WorkflowError]
    traces: list[AgentTrace]
    result: PatientFlowAgentResult
