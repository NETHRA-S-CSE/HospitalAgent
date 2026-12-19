"""Bounded, read-only inventory analysis with optional structured reasoning."""

from langchain_core.exceptions import OutputParserException
from langgraph.graph import END, START, StateGraph

from agents.core.enums import AgentName
from agents.core.exceptions import (
    InvalidForecastError, InvalidResourceDataError, ProviderUnavailableError, StaleResourceDataError,
)
from agents.core.inventory_agent_models import (
    MESSAGES, STEPS, InventoryAgentInput, InventoryAgentResult, InventoryAgentState,
    finding_fields, reason, reasoning_eligible,
)
from agents.core.inventory_assessment import assess_current_stock, assess_projected_demand
from agents.core.models import AgentFinding, AgentTrace, WorkflowError, new_id, utc_now
from agents.tools.inventory_forecasting_adapter import InventoryForecastingAdapter
from agents.tools.inventory_reasoning_provider import (
    PROVIDER_ERRORS, InventoryReasoningProvider, build_payload, validate_response,
)
from agents.tools.inventory_resource_adapter import InventoryResourceAdapter
from agents.tools.reasoning_policy import collecting_emergency_evidence


RECURSION_LIMIT = 12


def _error(code: str) -> WorkflowError:
    return WorkflowError(agent_name=AgentName.INVENTORY, error_code=code, message=MESSAGES[code])


def _trace(step: str) -> AgentTrace:
    return AgentTrace(agent_name=AgentName.INVENTORY, activity=step, message=step.replace("_", " "))


class InventoryAgent:
    def __init__(
        self, resources: InventoryResourceAdapter, forecasting: InventoryForecastingAdapter,
        reasoning_provider: InventoryReasoningProvider | None = None,
    ):
        self.resources = resources
        self.forecasting = forecasting
        self.reasoning_provider = reasoning_provider
        self.graph = self.build_graph()

    def build_graph(self):
        graph = StateGraph(InventoryAgentState)
        for step in STEPS:
            graph.add_node(step, getattr(self, step))
        graph.add_edge(START, "initialize_workflow")
        graph.add_edge("initialize_workflow", "retrieve_inventory")
        graph.add_conditional_edges(
            "retrieve_inventory", lambda state: bool(state["snapshot"] and state["snapshot"].items),
            {True: "assess_current_stock", False: "generate_reasoning"},
        )
        for source, target in zip(STEPS[2:], STEPS[3:]):
            graph.add_edge(source, target)
        graph.add_edge("finalize_result", END)
        return graph.compile()

    @staticmethod
    def initialize_workflow(state: InventoryAgentState) -> dict:
        return {
            "run_id": new_id(), "errors": [], "traces": [_trace("initialize_workflow")],
            "assessments": (), "forecasts": (), "snapshot": None,
        }

    def retrieve_inventory(self, state: InventoryAgentState) -> dict:
        snapshot = None
        try:
            snapshot = self.resources.get_snapshot()
            errors = [] if snapshot.items else [_error("empty_inventory")]
        except (InvalidResourceDataError, ProviderUnavailableError, StaleResourceDataError) as exc:
            errors = [_error(exc.error_code)]
        observed_at = utc_now()
        if snapshot is not None and not snapshot.fresh_at(observed_at):
            snapshot, errors = None, [_error("stale_resource_data")]
        return {
            "snapshot": snapshot, "errors": errors, "assessed_at": observed_at,
            "traces": [*state["traces"], _trace("retrieve_inventory")],
        }

    @staticmethod
    def assess_current_stock(state: InventoryAgentState) -> dict:
        return {
            "assessments": assess_current_stock(state["snapshot"]),
            "traces": [*state["traces"], _trace("assess_current_stock")],
        }

    def retrieve_forecasts(self, state: InventoryAgentState) -> dict:
        forecasts = ()
        try:
            forecasts = self.forecasting.forecast(state["snapshot"], state["agent_input"].context)
            errors = [] if len(forecasts) == len(state["assessments"]) else [_error("missing_forecast")]
        except ProviderUnavailableError:
            errors = [_error("forecast_unavailable")]
        except (InvalidForecastError, StaleResourceDataError):
            errors = [_error("invalid_forecast")]
        return {
            "forecasts": forecasts, "errors": errors,
            "traces": [*state["traces"], _trace("retrieve_forecasts")],
        }

    @staticmethod
    def assess_projected_demand(state: InventoryAgentState) -> dict:
        # Without usable forecasts retain the time of the original stock observation.
        forecasts, errors = state["forecasts"], state["errors"]
        assessed_at = utc_now()
        if forecasts and not state["snapshot"].fresh_at(assessed_at):
            forecasts, errors = (), [_error("invalid_forecast")]
        return {
            "assessments": assess_projected_demand(state["assessments"], forecasts),
            "assessed_at": assessed_at if forecasts else state["assessed_at"],
            "forecasts": forecasts, "errors": errors,
            "traces": [*state["traces"], _trace("assess_projected_demand")],
        }

    def generate_reasoning(self, state: InventoryAgentState) -> dict:
        request = state["agent_input"]
        snapshot, forecasts = state["snapshot"], state["forecasts"]
        errors = list(state["errors"])
        canonical = reason(snapshot, forecasts, state["assessments"], errors)
        source = "deterministic_fallback"
        if (
            self.reasoning_provider is not None and not collecting_emergency_evidence.get()
            and reasoning_eligible(request.event, snapshot, forecasts)
        ):
            payload = build_payload(canonical, request.context.forecast_days)
            try:
                response = self.reasoning_provider.reason(payload.model_dump(mode="json"))
                validate_response(response, payload)
            except PROVIDER_ERRORS:
                errors.append(_error("llm_failure"))
            except (ValueError, OutputParserException):
                errors.append(_error("inconsistent_response"))
            else:
                source = "groq"
        return {
            "reasoning": canonical, "reasoning_source": source, "errors": errors,
            "traces": [*state["traces"], _trace("generate_reasoning")],
        }

    @staticmethod
    def generate_finding(state: InventoryAgentState) -> dict:
        fields = finding_fields(state["reasoning"], state["agent_input"].event)
        return {
            "finding": AgentFinding(**fields),
            "traces": [*state["traces"], _trace("generate_finding")],
        }

    @staticmethod
    def finalize_result(state: InventoryAgentState) -> dict:
        traces = [*state["traces"], _trace("finalize_result")]
        result = InventoryAgentResult(
            **dict(state["agent_input"]), run_id=state["run_id"], agent_name=AgentName.INVENTORY,
            snapshot=state["snapshot"], forecasts=state["forecasts"],
            assessments=state["assessments"], assessed_at=state["assessed_at"],
            summary=state["reasoning"].summary, outcome=state["reasoning"].outcome,
            reasoning=state["reasoning"], reasoning_source=state["reasoning_source"],
            finding=state["finding"], errors=state["errors"], traces=traces,
            synthetic_only=True, executable=False, execution_performed=False,
            optimization_performed=False, resource_change_requires_approval=True,
            backend_revalidation_required=True,
        )
        return {"result": result, "traces": traces}

    def run(self, agent_input: InventoryAgentInput | dict) -> InventoryAgentResult:
        request = InventoryAgentInput.model_validate(agent_input)
        final = self.graph.invoke({"agent_input": request}, config={"recursion_limit": RECURSION_LIMIT})
        return InventoryAgentResult.model_validate(final["result"])
