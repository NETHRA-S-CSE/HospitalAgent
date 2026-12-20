"""Bounded aggregate operations review. No clinical or resource decisions."""

from langchain_core.exceptions import OutputParserException
from langgraph.graph import END, START, StateGraph

from agents.core.enums import AgentName
from agents.core.exceptions import (
    InvalidForecastError, InvalidResourceDataError, ProviderUnavailableError, StaleResourceDataError,
)
from agents.core.models import AgentFinding, AgentTrace, new_id, utc_now
from agents.core.patient_flow_agent_models import (
    STEPS, PatientFlowAgentResult, PatientFlowState, assess_current_flow, deterministic,
    eligible, error_record, evaluate, evidence_digest, finding_fields,
)
from agents.core.patient_flow_models import PatientFlowAgentInput, WaitRequest
from agents.tools.patient_flow_reasoning_provider import (
    PROVIDER_ERRORS, FlowPayload, FlowReasoningProvider, validate_response,
)
from agents.tools.patient_flow_resource_adapter import PatientFlowResourceAdapter, WaitingTimeAdapter
from agents.tools.reasoning_policy import collecting_emergency_evidence


RECURSION_LIMIT = 12


def trace(state, name):
    return [*state.get("traces", []), AgentTrace(
        agent_name=AgentName.PATIENT_FLOW, activity=name, message=name,
    )]


class PatientFlowAgent:
    def __init__(self, resources: PatientFlowResourceAdapter,
                 waiting: WaitingTimeAdapter | None = None,
                 reasoning_provider: FlowReasoningProvider | None = None):
        self.resources = resources
        self.waiting = waiting
        self.reasoning_provider = reasoning_provider
        self.graph = self.build_graph()

    def build_graph(self):
        graph = StateGraph(PatientFlowState)
        for name in STEPS:
            graph.add_node(name, getattr(self, name))
        graph.add_edge(START, "initialize")
        graph.add_edge("initialize", "retrieve_observation")
        graph.add_conditional_edges("retrieve_observation", lambda s: bool(s["observation"]),
                                    {True: "assess_current_flow", False: "evaluate_bottlenecks"})
        graph.add_conditional_edges("assess_current_flow", lambda s: bool(s["request"].window),
                                    {True: "retrieve_waiting_estimate", False: "evaluate_bottlenecks"})
        for a, b in zip(STEPS[3:], STEPS[4:]):
            graph.add_edge(a, b)
        graph.add_edge("finalize_result", END)
        return graph.compile()

    @staticmethod
    def initialize(state):
        return dict(run_id=new_id(), traces=trace({}, "initialize"), errors=[],
                    wait_request=None, estimate=None, current=((), ("observation",)))

    def retrieve_observation(self, state):
        event = state["request"].event
        obs = None
        try:
            obs = self.resources.read(event.department_code, (event.event_id, state["run_id"]))
            errors = [] if obs else [error_record("missing_observation")]
        except (ProviderUnavailableError, InvalidResourceDataError, StaleResourceDataError) as exc:
            errors = [error_record(exc.error_code)]
        return dict(observation=obs, errors=errors, traces=trace(state, "retrieve_observation"))

    @staticmethod
    def assess_current_flow(state):
        obs = state["observation"]
        obs.require_fresh(utc_now())
        return dict(current=assess_current_flow(state["request"].context, obs),
                    traces=trace(state, "assess_current_flow"))

    def retrieve_waiting_estimate(self, state):
        obs, request = state["observation"], state["request"]
        now = utc_now()
        obs.require_fresh(now)
        req = WaitRequest(
            request_id=new_id(), run_id=state["run_id"], event_id=request.event.event_id,
            department_code=obs.department_code, observation_id=obs.observation_id,
            observation_source=obs.data_source, observed_at=obs.observed_at,
            requested_at=now, window_hours=request.window, unit="minutes",
        )
        estimate = None
        try:
            if self.waiting is None:
                raise ProviderUnavailableError()
            estimate = self.waiting.estimate(req, obs.references)
            errors = [] if estimate else [error_record("missing_estimate")]
        except ProviderUnavailableError:
            errors = [error_record("estimate_unavailable")]
        except InvalidForecastError:
            errors = [error_record("invalid_forecast")]
        return dict(wait_request=req, estimate=estimate, errors=errors,
                    traces=trace(state, "retrieve_waiting_estimate"))

    @staticmethod
    def evaluate_bottlenecks(state):
        now = utc_now()
        if state["observation"]:
            state["observation"].require_fresh(now)
        digest = evidence_digest(
            state["run_id"], state["request"].event, state["request"].context,
            state["observation"], state["wait_request"], state["estimate"],
        )
        return dict(evidence_digest=digest,
                    assessment=evaluate(state["current"], state["request"].context, state["estimate"]),
                    assessed_at=now, traces=trace(state, "evaluate_bottlenecks"))

    def generate_reasoning(self, state):
        event = state["request"].event
        obs, estimate, assessment = state["observation"], state["estimate"], state["assessment"]
        errors = list(state["errors"])
        canonical = deterministic(assessment, obs, estimate, errors)
        source = "deterministic_fallback"
        if (self.reasoning_provider is not None and not collecting_emergency_evidence.get()
                and eligible(event, obs, estimate, assessment)):
            obs.require_fresh(utc_now())
            payload = FlowPayload(
                department_code=event.department_code, synthetic_only=True, outcome=canonical.outcome,
                bottlenecks=assessment.bottlenecks, recommendations=canonical.recommendations,
                evidence_refs=tuple(f"EVIDENCE-{i:03d}" for i in range(1, len(canonical.evidence_refs) + 1)),
            )
            try:
                response = self.reasoning_provider.reason(payload.model_dump(mode="json"))
                validate_response(response, payload)
            except PROVIDER_ERRORS:
                errors.append(error_record("llm_failure"))
            except (ValueError, OutputParserException):
                errors.append(error_record("inconsistent_response"))
            else:
                source = "groq"
            obs.require_fresh(utc_now())
        return dict(reasoning=canonical, reasoning_source=source, errors=errors,
                    traces=trace(state, "generate_reasoning"))

    @staticmethod
    def generate_finding(state):
        finding = AgentFinding(**finding_fields(state["request"].event, state["reasoning"]))
        return dict(finding=finding, traces=trace(state, "generate_finding"))

    @staticmethod
    def finalize_result(state):
        traces = trace(state, "finalize_result")
        now = utc_now()
        if state["observation"]:
            state["observation"].require_fresh(now)
        result = PatientFlowAgentResult(
            **dict(state["request"]), run_id=state["run_id"], agent_name=AgentName.PATIENT_FLOW,
            observation=state["observation"], wait_request=state["wait_request"], estimate=state["estimate"],
            evidence_digest=state["evidence_digest"],
            assessment=state["assessment"], assessed_at=state["assessed_at"], completed_at=now,
            outcome=state["reasoning"].outcome, reasoning=state["reasoning"],
            reasoning_source=state["reasoning_source"], finding=state["finding"],
            errors=state["errors"], traces=traces, synthetic_only=True, executable=False,
            execution_performed=False, optimization_performed=False,
            resource_change_requires_approval=True, backend_revalidation_required=True,
        )
        return dict(result=result, traces=traces)

    def run(self, agent_input: PatientFlowAgentInput | dict) -> PatientFlowAgentResult:
        request = PatientFlowAgentInput.model_validate(agent_input)
        final = self.graph.invoke({"request": request}, config={"recursion_limit": RECURSION_LIMIT})
        return PatientFlowAgentResult.model_validate(final["result"])
