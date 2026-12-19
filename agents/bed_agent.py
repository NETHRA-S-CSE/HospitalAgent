"""HospitalAgent - Bed Management Agent.

Read-only LangGraph workflow for synthetic hospital
resource assessment and planning.
"""

from langgraph.graph import StateGraph, START, END

from agents.tools.bed_reasoning_provider import (
    BedReasoningProvider,
)



from agents.tools.reasoning_policy import (
    SYNTHETIC_DEPARTMENTS,
    collecting_emergency_evidence,
)
from agents.core.enums import (
    AgentName,
    DataSource,
    EventType,
    FindingSeverity,
)

from agents.core.exceptions import (
    AgentError,
    ProviderUnavailableError,
    InvalidResourceDataError,
    InvalidForecastError,
)

from agents.core.models import (
    HospitalEvent,
    BedCapacitySnapshot,
    AgentFinding,
    AgentTrace,
    WorkflowError,
    new_id,
)

from agents.core.forecast_models import (
    BedDemandAssessment,
)

from agents.core.planning_models import (
    OptimizationResult,
)

from agents.core.bed_agent_models import (
    BedAgentState,
    BedAgentResult,
    BedReasoning,
    OUTCOME_RECOMMENDATIONS,
    OUTCOME_FINDING_STATUS,
)

from agents.tools.resource_adapter import ResourceAdapter

from agents.tools.forecasting_adapter import ForecastingAdapter

from agents.tools.optimization_adapter import (
    OptimizationAdapter,
    InvalidOptimizationResponse,
)

from agents.tools.simulation_adapter import (
    SimulationAdapter,
    InvalidSimulationResponse,
)


SUPPORTED_EVENTS = {
    EventType.RESOURCE_CHECK,
    EventType.BED_SHORTAGE,
    EventType.EMERGENCY_SURGE,
    EventType.PATIENT_FLOW_ALERT,
}


class BedAgent:
    """Read-only bed resource decision-support agent."""

    def __init__(
        self,
        resources: ResourceAdapter,
        forecasts: ForecastingAdapter,
        optimizer: OptimizationAdapter | None = None,
        simulator: SimulationAdapter | None = None,
        reasoning_provider: BedReasoningProvider | None = None,
    ):

        self.resources = resources
        self.forecasts = forecasts
        self.optimizer = optimizer
        self.simulator = simulator
        self.reasoning_provider = reasoning_provider


        self.graph = self.build_graph()

    @staticmethod
    def trace(state, activity, message):

        trace = AgentTrace(
            agent_name=AgentName.BED,
            activity=activity,
            message=message,
        )

        return [
            *state.get("traces", []),
            trace.model_dump(mode="json"),
        ]

    @staticmethod
    def record_error(
        state,
        code,
        message,
        retryable=False,
    ):

        error = WorkflowError(
            error_code=code,
            message=message,
            agent_name=AgentName.BED,
            retryable=retryable,
        )

        return [
            *state.get("errors", []),
            error.model_dump(mode="json"),
        ]

    def failure(
        self,
        state,
        exc,
        activity,
        message,
        outcome="failed",
    ):

        return {
            "outcome": outcome,

            "errors": self.record_error(
                state,
                getattr(exc, "error_code", activity),
                message,
                isinstance(exc, ProviderUnavailableError),
            ),

            "traces": self.trace(
                state,
                activity,
                message,
            ),
        }

    def retrieve_resources(
        self,
        state: BedAgentState,
    ):

        event = HospitalEvent.model_validate(
            state["event"]
        )

        try:

            snapshot = self.resources.get_bed_snapshot(
                event.department_code
            )

        except InvalidResourceDataError as exc:

            return self.failure(
                state,
                exc,
                "resource_data_invalid",
                "Valid bed resource data is unavailable.",
                outcome="insufficient_data",
            )

        except AgentError as exc:

            return self.failure(
                state,
                exc,
                "resource_retrieval_failed",
                "Bed resource retrieval failed.",
            )

        return {
            "snapshot": snapshot.model_dump(mode="json"),

            "traces": self.trace(
                state,
                "resources_retrieved",
                "Validated bed snapshot retrieved.",
            ),
        }

    def route_after_resources(self, state):

        if state.get("snapshot") is None:
            return "generate_reasoning"

        return "assess_demand"

    def assess_demand(
        self,
        state: BedAgentState,
    ):

        event = HospitalEvent.model_validate(
            state["event"]
        )

        snapshot = BedCapacitySnapshot.model_validate(
            state["snapshot"]
        )

        try:

            assessment = self.forecasts.assess_bed_demand(
                snapshot,
                event.forecast_hours,
            )

        except InvalidForecastError as exc:

            return self.failure(
                state,
                exc,
                "forecast_invalid",
                "Valid forecast evidence is unavailable.",
                outcome="insufficient_data",
            )

        except AgentError as exc:

            return self.failure(
                state,
                exc,
                "forecast_failed",
                "Bed demand forecasting failed.",
            )

        outcome = (
            "shortage_detected"
            if assessment.optimization_required
            else "no_shortage"
        )

        return {
            "assessment": assessment.model_dump(mode="json"),

            "outcome": outcome,

            "traces": self.trace(
                state,
                "demand_assessed",
                "Bed demand assessment completed.",
            ),
        }

    def route_after_assessment(self, state):

        if (
            state["outcome"] == "shortage_detected"
            and self.optimizer is not None
        ):

            return "request_optimization"

        return "generate_reasoning"

    def request_optimization(
        self,
        state: BedAgentState,
    ):

        assessment = BedDemandAssessment.model_validate(
            state["assessment"]
        )

        try:

            optimization = self.optimizer.optimize(
                assessment
            )

        except (
            AgentError,
            InvalidOptimizationResponse,
        ) as exc:

            return self.failure(
                state,
                exc,
                "optimization_failed",
                "Validated optimization evidence is unavailable.",
            )

        outcome = {
            "feasible": "synthetic_plan_review",
            "infeasible": "optimization_infeasible",
            "insufficient_data": "insufficient_data",
        }[optimization.status]

        return {
            "optimization": optimization.model_dump(
                mode="json"
            ),

            "outcome": outcome,

            "traces": self.trace(
                state,
                "optimization_completed",
                f"Provider reported {optimization.status}.",
            ),
        }

    def route_after_optimization(self, state):

        if (
            state["outcome"] == "synthetic_plan_review"
            and self.simulator is not None
        ):

            return "simulate_plan"

        return "generate_reasoning"

    def simulate_plan(
        self,
        state: BedAgentState,
    ):

        assessment = BedDemandAssessment.model_validate(
            state["assessment"]
        )

        optimization = OptimizationResult.model_validate(
            state["optimization"]
        )

        try:

            simulation = self.simulator.simulate(
                assessment,
                optimization,
            )

        except (
            AgentError,
            InvalidSimulationResponse,
        ) as exc:

            # Simulation is optional.
            # Preserve the existing optimization outcome.

            return {
                "errors": self.record_error(
                    state,
                    getattr(
                        exc,
                        "error_code",
                        "simulation_failed",
                    ),
                    "Optional simulation is unavailable.",
                    isinstance(
                        exc,
                        ProviderUnavailableError,
                    ),
                ),

                "traces": self.trace(
                    state,
                    "simulation_skipped",
                    "Optional simulation failed validation or retrieval.",
                ),
            }

        return {
            "simulation": simulation.model_dump(mode="json"),

            "traces": self.trace(
                state,
                "simulation_completed",
                "Hypothetical simulation evidence retrieved.",
            ),
        }

    @staticmethod
    def collect_evidence(state):

        references = []

        if state.get("snapshot"):

            references.append(
                state["snapshot"]["snapshot_id"]
            )

        if state.get("assessment"):

            references.extend([
                state["assessment"]["assessment_id"],
                state["assessment"]["forecast_id"],
            ])

        if state.get("optimization"):

            references.append(
                state["optimization"]["optimization_id"]
            )

        if state.get("simulation"):

            references.append(
                state["simulation"]["simulation_id"]
            )

        return references

    @staticmethod
    def is_reasoning_eligible(state: BedAgentState) -> bool:
        """Restrict optional reasoning to standalone mock assessments."""
        event = state.get("event") or {}
        snapshot = state.get("snapshot") or {}
        assessment = state.get("assessment") or {}
        if (
            collecting_emergency_evidence.get()
            or event.get("synthetic_only") is not True
            or event.get("department_code") not in SYNTHETIC_DEPARTMENTS
            or state.get("outcome") not in (
                "no_shortage", "shortage_detected",
                "optimization_infeasible", "synthetic_plan_review",
            )
            or snapshot.get("data_source") != DataSource.SYNTHETIC_MOCK
            or assessment.get("resource_data_source") != DataSource.SYNTHETIC_MOCK
            or assessment.get("forecast_data_source") != DataSource.SYNTHETIC_MOCK
        ):
            return False
        for key in ("optimization", "simulation"):
            item = state.get(key)
            if item is not None and item.get("data_source") != DataSource.SYNTHETIC_MOCK:
                return False
        return True

    @staticmethod
    def build_reasoning_evidence(state):
        if not BedAgent.is_reasoning_eligible(state):
            raise ValueError("Bed evidence is ineligible for external reasoning.")

        snapshot = state.get("snapshot")
        assessment = state.get("assessment")
        optimization = state.get("optimization")
        simulation = state.get("simulation")

        return {
            "department_code": (
                state["event"]["department_code"]
            ),

            "forecast_hours": (
                state["event"]["forecast_hours"]
            ),

            "synthetic_only": True,

            "outcome": state["outcome"],

            "projected_shortage": (
                assessment["projected_shortage"]
                if assessment is not None
                else None
            ),

            "evidence_refs": [
                f"EVIDENCE-{index:03d}"
                for index, _ in enumerate(BedAgent.collect_evidence(state), start=1)
            ],

            "snapshot": (
                {
                    "total_beds": snapshot["total_beds"],
                    "available_beds": snapshot["available_beds"],
                    "occupied_beds": snapshot["occupied_beds"],
                    "data_source": snapshot["data_source"],
                }
                if snapshot is not None
                else None
            ),

            "assessment": (
                {
                    "predicted_additional_demand": (
                        assessment["predicted_additional_demand"]
                    ),
                    "projected_shortage": (
                        assessment["projected_shortage"]
                    ),
                    "forecast_data_source": (
                        assessment["forecast_data_source"]
                    ),
                }
                if assessment is not None
                else None
            ),

            "optimization": (
                {
                    "status": optimization["status"],
                    "requested_shortage": (
                        optimization["requested_shortage"]
                    ),
                    "covered_shortage": (
                        optimization["covered_shortage"]
                    ),
                    "data_source": optimization["data_source"],
                    "executable": False,
                }
                if optimization is not None
                else None
            ),

            "simulation": (
                {
                    "baseline_shortage": (
                        simulation["baseline_shortage"]
                    ),
                    "simulated_shortage": (
                        simulation["simulated_shortage"]
                    ),
                    "data_source": simulation["data_source"],
                    "hypothetical": True,
                }
                if simulation is not None
                else None
            ),
        }

    @staticmethod
    def validate_reasoning_response(
        response,
        expected: BedReasoning,
    ) -> BedReasoning:

        if isinstance(response, BedReasoning):

            response = response.model_dump()

        validated = BedReasoning.model_validate(
            response
        )

        if validated.department_code != (
            expected.department_code
        ):
            raise ValueError("Reasoning department mismatch.")

        if validated.outcome != expected.outcome:

            raise ValueError("Reasoning outcome mismatch.")

        if validated.projected_shortage != (
            expected.projected_shortage
        ):
            raise ValueError("Reasoning shortage mismatch.")

        if validated.recommendation != (
            expected.recommendation
        ):
            raise ValueError("Reasoning recommendation mismatch.")

        if set(validated.evidence_refs) != set(
            expected.evidence_refs
        ):
            raise ValueError("Reasoning evidence mismatch.")

        return validated

    def generate_reasoning(
        self,
        state: BedAgentState,
    ):

        assessment = state.get("assessment")

        shortage = (
            assessment["projected_shortage"]
            if assessment is not None
            else None
        )

        outcome = state["outcome"]

        fallback = BedReasoning(
            department_code=state["event"]["department_code"],

            outcome=outcome,

            projected_shortage=shortage,

            recommendation=OUTCOME_RECOMMENDATIONS[
                outcome
            ],

            evidence_refs=self.collect_evidence(state),
        )

        if self.reasoning_provider is None:

            return {
                "reasoning": fallback.model_dump(mode="json"),

                "reasoning_source": "deterministic_fallback",

                "traces": self.trace(
                    state,
                    "reasoning_generated",
                    "Deterministic evidence-based reasoning generated.",
                ),
            }

        if not self.is_reasoning_eligible(state):
            return {
                "reasoning": fallback.model_dump(mode="json"),

                "reasoning_source": "deterministic_fallback",

                "traces": self.trace(
                    state,
                    "reasoning_generated",
                    "Bed evidence is ineligible for external reasoning.",
                ),
            }

        evidence = self.build_reasoning_evidence(state)
        expected = fallback.model_copy(
            update={"evidence_refs": list(evidence["evidence_refs"])}
        )

        try:

            response = self.reasoning_provider.reason(
                evidence
            )

        except Exception:

            return {
                "reasoning": fallback.model_dump(mode="json"),

                "reasoning_source": "deterministic_fallback",

                "errors": self.record_error(
                    state,
                    "llm_failure",
                    "Optional reasoning provider failed.",
                ),

                "traces": self.trace(
                    state,
                    "reasoning_fallback",
                    "Reasoning provider unavailable; deterministic result preserved.",
                ),
            }

        try:

            self.validate_reasoning_response(response, expected)

        except (ValueError, TypeError):

            return {
                "reasoning": fallback.model_dump(mode="json"),

                "reasoning_source": "deterministic_fallback",

                "errors": self.record_error(
                    state,
                    "inconsistent_response",
                    "Reasoning response did not match validated evidence.",
                ),

                "traces": self.trace(
                    state,
                    "reasoning_fallback",
                    "Inconsistent reasoning rejected; deterministic result preserved.",
                ),
            }

        return {
            "reasoning": fallback.model_dump(mode="json"),

            "reasoning_source": "groq",

            "traces": self.trace(
                state,
                "reasoning_generated",
                "Structured reasoning matched validated evidence.",
            ),
        }


    def finalize_result(
        self,
        state: BedAgentState,
    ):

        event = HospitalEvent.model_validate(
            state["event"]
        )

        reasoning = BedReasoning.model_validate(
            state["reasoning"]
        )

        outcome = state["outcome"]

        shortage = reasoning.projected_shortage

        summary_parts = [
            f"Synthetic assessment for {event.department_code}."
        ]

        if shortage is not None:

            summary_parts.append(
                f"Projected shortage: {shortage} bed(s) "
                f"over {event.forecast_hours} hour(s)."
            )

        messages = {
            "no_shortage": (
                "Continue monitoring under the supplied assumptions."
            ),

            "shortage_detected": (
                "Request constraint-aware optimization."
            ),

            "optimization_infeasible": (
                "No feasible solution was reported. "
                "Escalate the unresolved operational shortage."
            ),

            "insufficient_data": (
                "Retrieve missing or valid evidence "
                "before proposing resource changes."
            ),

            "synthetic_plan_review": (
                "Provider reported feasibility. "
                "Review the hypothetical result only; "
                "no verified allocation is available."
            ),

            "failed": (
                "Analysis could not be completed. "
                "Review the error evidence before retrying."
            ),
        }

        summary_parts.append(messages[outcome])

        simulation = state.get("simulation")

        if simulation is not None:

            summary_parts.append(
                "Hypothetical simulated shortage: "
                f"{simulation['simulated_shortage']} bed(s)."
            )

        constraints = [
            "Synthetic prototype only.",
            "No verified resource allocation is available.",
            "Authorized approver unknown.",
            "Resource changes require human approval.",
            "Backend revalidation is required.",
            "No clinical decisions or resource execution.",
        ]

        if state.get("assessment"):

            constraints.extend(
                state["assessment"]["assumptions"]
            )

        if state.get("optimization"):

            constraints.extend(
                state["optimization"]["constraints"]
            )

        if simulation is not None:

            constraints.extend(
                simulation["assumptions"]
            )

        finding = AgentFinding(
            agent_name=AgentName.BED,

            department_code=event.department_code,

            status=OUTCOME_FINDING_STATUS[outcome],

            severity=(
                FindingSeverity.INFO
                if outcome == "no_shortage"
                else FindingSeverity.WARNING
            ),

            summary=" ".join(summary_parts),

            evidence_refs=self.collect_evidence(state),

            constraints=list(dict.fromkeys(constraints)),
        )

        traces = self.trace(
            state,
            "result_finalized",
            "Validated non-executable agent finding produced.",
        )

        result = BedAgentResult(
            run_id=state["run_id"],

            event=event,

            outcome=outcome,

            snapshot=state.get("snapshot"),

            assessment=state.get("assessment"),

            optimization=state.get("optimization"),

            simulation=state.get("simulation"),

            reasoning=reasoning,

            reasoning_source=state["reasoning_source"],

            finding=finding,

            errors=state.get("errors", []),

            traces=traces,
        )

        return {
            "finding": finding.model_dump(mode="json"),

            "traces": traces,

            "result": result.model_dump(mode="json"),
        }

    def build_graph(self):

        graph = StateGraph(BedAgentState)

        graph.add_node(
            "retrieve_resources",
            self.retrieve_resources,
        )

        graph.add_node(
            "assess_demand",
            self.assess_demand,
        )

        graph.add_node(
            "request_optimization",
            self.request_optimization,
        )

        graph.add_node(
            "simulate_plan",
            self.simulate_plan,
        )

        graph.add_node(
            "generate_reasoning",
            self.generate_reasoning,
        )

        graph.add_node(
            "finalize_result",
            self.finalize_result,
        )

        graph.add_edge(
            START,
            "retrieve_resources",
        )

        graph.add_conditional_edges(
            "retrieve_resources",
            self.route_after_resources,
            {
                "assess_demand": "assess_demand",
                "generate_reasoning": "generate_reasoning",
            },
        )

        graph.add_conditional_edges(
            "assess_demand",
            self.route_after_assessment,
            {
                "request_optimization": "request_optimization",
                "generate_reasoning": "generate_reasoning",
            },
        )

        graph.add_conditional_edges(
            "request_optimization",
            self.route_after_optimization,
            {
                "simulate_plan": "simulate_plan",
                "generate_reasoning": "generate_reasoning",
            },
        )

        graph.add_edge(
            "simulate_plan",
            "generate_reasoning",
        )

        graph.add_edge(
            "generate_reasoning",
            "finalize_result",
        )

        graph.add_edge(
            "finalize_result",
            END,
        )

        return graph.compile()

    def run(
        self,
        event: HospitalEvent | dict,
    ) -> BedAgentResult:

        if isinstance(event, HospitalEvent):

            event = event.model_dump()

        validated_event = HospitalEvent.model_validate(
            event
        )

        if validated_event.event_type not in SUPPORTED_EVENTS:

            raise ValueError(
                "Unsupported event type for Bed Agent."
            )

        # Normalize the event before graph invocation.
        # Keep the original event reference.

        event_data = validated_event.model_dump()

        event_data["department_code"] = (
            self.resources.normalize_department(
                validated_event.department_code
            )
        )

        validated_event = HospitalEvent.model_validate(
            event_data
        )

        initial_state = BedAgentState(
            run_id=new_id(),

            event=validated_event.model_dump(mode="json"),

            snapshot=None,

            assessment=None,

            optimization=None,

            simulation=None,

            reasoning=None,

            finding=None,

            errors=[],

            traces=[],
        )

        state = self.graph.invoke(initial_state)

        return BedAgentResult.model_validate(
            state["result"]
        )





