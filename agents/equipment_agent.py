"""Standalone, read-only equipment workflow for explicit requirements."""

from langchain_core.exceptions import OutputParserException
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from agents.core.enums import AgentName
from agents.core.equipment_agent_models import (
    WINDOW, EquipmentAgentInput, Observation, assess_equipment, safety, validate_assessment,
)
from agents.core.equipment_result import (
    STEPS, EquipmentAgentResult, EquipmentAgentState, deterministic, eligible, finding_fields, issue,
)
from agents.core.exceptions import (
    InvalidResourceDataError, ProviderUnavailableError, StaleResourceDataError,
)
from agents.core.models import AgentFinding, AgentTrace, new_id, utc_now
from agents.tools.equipment_optimization_adapter import (
    EquipmentOptimizationAdapter, PlanningRequest, eligible_candidates,
)
from agents.tools.equipment_reasoning_provider import (
    PROVIDER_ERRORS, EquipmentPayload, EquipmentReasoningProvider, validate_response,
)
from agents.tools.equipment_resource_adapter import EquipmentResourceAdapter
from agents.tools.optimization_adapter import InvalidOptimizationResponse
from agents.tools.reasoning_policy import collecting_emergency_evidence


RECURSION_LIMIT = 10


def trace(state, name):
    return [*state.get("traces", []), AgentTrace(
        agent_name=AgentName.EQUIPMENT, activity=name, message=name,
    )]


class EquipmentAgent:
    def __init__(self, resources: EquipmentResourceAdapter,
                 optimization: EquipmentOptimizationAdapter | None = None,
                 reasoning_provider: EquipmentReasoningProvider | None = None):
        self.resources = resources
        self.optimization = optimization
        self.reasoning_provider = reasoning_provider
        self.graph = self.build_graph()

    def build_graph(self):
        graph = StateGraph(EquipmentAgentState)
        for name in STEPS:
            graph.add_node(name, getattr(self, name))
        graph.add_edge(START, "initialize")
        graph.add_edge("initialize", "retrieve")
        graph.add_conditional_edges("retrieve", lambda s: bool(s["observation"] and s["request"].context),
                                    {True: "assess", False: "reason"})
        graph.add_conditional_edges("assess", lambda s: bool(s["planning_request"]),
                                    {True: "optimize", False: "reason"})
        graph.add_edge("optimize", "reason")
        graph.add_edge("reason", "find")
        graph.add_edge("find", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile()

    @staticmethod
    def initialize(state):
        return dict(run_id=new_id(), errors=[], traces=trace({}, "initialize"),
                    assessment=None, planning_request=None, optimization=None)

    def retrieve(self, state):
        request = state["request"]
        obs = None
        try:
            snapshot, assets = self.resources.observe_equipment(request.event.department_code)
            observation = Observation(snapshot=snapshot, assets=assets)
            if snapshot.department_code != request.event.department_code:
                raise InvalidResourceDataError()
            if not observation.fresh(utc_now()):
                raise StaleResourceDataError()
            obs = observation
            errors = [] if request.context else [issue("missing_requirements")]
        except (InvalidResourceDataError, ValidationError):
            errors = [issue("invalid_resource_data")]
        except (StaleResourceDataError, ProviderUnavailableError) as exc:
            errors = [issue(exc.error_code)]
        return dict(observation=obs, errors=errors, traces=trace(state, "retrieve"))

    def assess(self, state):
        request, obs = state["request"], state["observation"]
        assessment = assess_equipment(request, obs)
        at = utc_now()
        if not obs.fresh(at):
            raise StaleResourceDataError("Equipment observation expired during assessment.")
        validate_assessment(request, obs, assessment)
        candidates = eligible_candidates(request.context, obs, assessment, at)
        planning = None
        if self.optimization is not None and candidates:
            planning = PlanningRequest(
                run_id=state["run_id"], assessment=assessment, candidates=candidates,
                requested_at=at, captured_at=obs.snapshot.captured_at,
                data_source=obs.snapshot.data_source,
            )
        return dict(assessment=assessment, planning_request=planning, traces=trace(state, "assess"))

    def optimize(self, state):
        plan, errors = None, []
        try:
            plan = self.optimization.optimize(state["planning_request"])
        except ProviderUnavailableError:
            errors = [issue("optimization_unavailable")]
        except InvalidOptimizationResponse:
            errors = [issue("invalid_optimization")]
        return dict(optimization=plan, errors=errors, traces=trace(state, "optimize"))

    def reason(self, state):
        request, obs = state["request"], state["observation"]
        errors = list(state["errors"])
        canonical = deterministic(request, obs, state["assessment"], state["optimization"], errors)
        source = "deterministic_fallback"
        if (self.reasoning_provider is not None and not collecting_emergency_evidence.get()
                and eligible(request, obs, canonical)):
            payload = EquipmentPayload(
                department_code=request.event.department_code, synthetic_only=True,
                outcome=canonical.outcome, recommendation=canonical.recommendation,
                shortages=canonical.shortages,
                projected_equipment_shortage=canonical.projected_equipment_shortage,
                evidence_refs=("EVIDENCE-001", "EVIDENCE-002"),
            )
            try:
                response = self.reasoning_provider.reason(payload.model_dump(mode="json"))
                validate_response(response, payload)
            except PROVIDER_ERRORS:
                errors.append(issue("llm_failure"))
            except (ValueError, OutputParserException):
                errors.append(issue("inconsistent_response"))
            else:
                source = "groq"
        return dict(reasoning=canonical, reasoning_source=source, errors=errors, traces=trace(state, "reason"))

    @staticmethod
    def find(state):
        finding = AgentFinding(**finding_fields(state["request"], state["reasoning"]))
        return dict(finding=finding, traces=trace(state, "find"))

    @staticmethod
    def finalize(state):
        traces = trace(state, "finalize")
        completed_at = utc_now()
        if state["observation"] and not state["observation"].fresh(completed_at):
            raise StaleResourceDataError("Equipment observation expired during analysis.")
        if state["optimization"] and any(
            completed_at - candidate.observed_at > WINDOW
            for candidate in state["planning_request"].candidates
        ):
            raise StaleResourceDataError("Equipment candidate expired during analysis.")
        result = EquipmentAgentResult(
            **dict(state["request"]), agent_name=AgentName.EQUIPMENT, run_id=state["run_id"],
            observation=state["observation"], assessment=state["assessment"],
            planning_request=state["planning_request"], optimization=state["optimization"],
            optimization_performed=state["optimization"] is not None,
            reasoning=state["reasoning"], outcome=state["reasoning"].outcome,
            reasoning_source=state["reasoning_source"], finding=state["finding"],
            errors=state["errors"], traces=traces, completed_at=completed_at, **safety(),
        )
        return dict(result=result, traces=traces)

    def run(self, agent_input: EquipmentAgentInput | dict) -> EquipmentAgentResult:
        request = EquipmentAgentInput.model_validate(agent_input)
        final = self.graph.invoke({"request": request}, config={"recursion_limit": RECURSION_LIMIT})
        return EquipmentAgentResult.model_validate(final["result"])
