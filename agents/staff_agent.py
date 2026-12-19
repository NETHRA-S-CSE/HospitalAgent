"""Staff management agent implemented using LangGraph."""

from langgraph.graph import (
    START,
    END,
    StateGraph,
)

from agents.tools.reasoning_policy import (
    SYNTHETIC_DEPARTMENTS,
    collecting_emergency_evidence,
)
from agents.core.enums import (
    AgentName,
    FindingSeverity,
)

from agents.core.exceptions import (
    AgentError,
    InvalidResourceDataError,
    InvalidForecastError,
    ProviderUnavailableError,
)

from agents.core.models import (
    HospitalEvent,
    AgentFinding,
    AgentTrace,
    WorkflowError,
    new_id,
)

from agents.core.staff_models import (
    StaffCapacitySnapshot,
)

from agents.core.staff_forecast_models import (
    StaffDemandAssessment,
)

from agents.core.staff_optimization_models import (
    StaffOptimizationResult,
)

from agents.core.staff_agent_models import (
    StaffAgentInput,
    StaffAgentResult,
    StaffAgentState,
    StaffReasoning,
    OUTCOME_RECOMMENDATIONS,
    OUTCOME_FINDING_STATUS,
    OPTIMIZATION_OUTCOMES,
)

from agents.tools.staff_resource_adapter import (
    StaffResourceAdapter,
)

from agents.tools.staff_forecasting_adapter import (
    StaffForecastingAdapter,
)

from agents.tools.staff_optimization_adapter import (
    StaffOptimizationAdapter,
    InvalidStaffOptimizationRequest,
    InvalidStaffOptimizationResponse,
)


from agents.tools.staff_reasoning_provider import (
    StaffReasoningProvider,
)

from uuid import UUID


class StaffAgent:
    """Coordinate staff resource analysis and optimization."""

    def __init__(
        self,
        resources: StaffResourceAdapter,
        forecasts: StaffForecastingAdapter,
        optimizer: StaffOptimizationAdapter | None = None,
        reasoning_provider: StaffReasoningProvider | None = None,
    ):

        self.resources = resources

        self.forecasts = forecasts

        self.optimizer = optimizer

        self.reasoning_provider = reasoning_provider

        self.graph = self.build_graph()


    # --------------------------------------------------
    # Trace and error helpers
    # --------------------------------------------------

    @staticmethod
    def add_trace(
        state: StaffAgentState,
        activity: str,
        message: str,
    ) -> list[dict]:

        trace = AgentTrace(
            agent_name=AgentName.STAFF,
            activity=activity,
            message=message,
        )

        return [
            *state.get("traces", []),
            trace.model_dump(mode="json"),
        ]


    @staticmethod
    def add_error(
        state: StaffAgentState,
        error_code: str,
        message: str,
        retryable: bool = False,
    ) -> list[dict]:

        error = WorkflowError(
            agent_name=AgentName.STAFF,
            error_code=error_code,
            message=message,
            retryable=retryable,
        )

        return [
            *state.get("errors", []),
            error.model_dump(mode="json"),
        ]


    def failure_update(
        self,
        state: StaffAgentState,
        outcome: str,
        error_code: str,
        message: str,
        activity: str,
        retryable: bool = False,
    ) -> dict:

        return {
            "outcome": outcome,
            "errors": self.add_error(
                state,
                error_code,
                message,
                retryable,
            ),
            "traces": self.add_trace(
                state,
                activity,
                message,
            ),
        }


    # --------------------------------------------------
    # Node 1: Retrieve staff resources
    # --------------------------------------------------

    def retrieve_resources(
        self,
        state: StaffAgentState,
    ) -> dict:

        event = HospitalEvent.model_validate(
            state["event"]
        )

        try:

            snapshot = self.resources.get_staff_snapshot(
                event.department_code,
                state["shift"],
            )

            snapshot = StaffCapacitySnapshot.model_validate(
                snapshot.model_dump()
            )

            if (
                snapshot.department_code != event.department_code
                or snapshot.shift != state["shift"]
            ):

                raise InvalidResourceDataError(
                    "Staff snapshot context mismatch."
                )

        except InvalidResourceDataError:

            return self.failure_update(
                state,
                outcome="insufficient_data",
                error_code="invalid_resource_data",
                message="Valid staff resource evidence is unavailable.",
                activity="resource_validation_failed",
            )

        except ProviderUnavailableError:

            return self.failure_update(
                state,
                outcome="failed",
                error_code="provider_unavailable",
                message="Staff resource provider is unavailable.",
                activity="resource_provider_failed",
                retryable=True,
            )

        except AgentError:

            return self.failure_update(
                state,
                outcome="failed",
                error_code="staff_resource_failure",
                message="Staff resource retrieval failed.",
                activity="resource_retrieval_failed",
            )

        return {
            "snapshot": snapshot.model_dump(mode="json"),
            "traces": self.add_trace(
                state,
                "resources_retrieved",
                (
                    f"Retrieved {snapshot.total_staff} staff records "
                    f"for {snapshot.department_code}, "
                    f"{snapshot.shift.value} shift."
                ),
            ),
        }


    @staticmethod
    def route_after_resources(
        state: StaffAgentState,
    ) -> str:

        if state.get("snapshot") is None:

            return "generate_reasoning"

        return "assess_demand"


    # --------------------------------------------------
    # Node 2: Assess staff demand and workload
    # --------------------------------------------------

    def assess_demand(
        self,
        state: StaffAgentState,
    ) -> dict:

        event = HospitalEvent.model_validate(
            state["event"]
        )

        snapshot = StaffCapacitySnapshot.model_validate(
            state["snapshot"]
        )

        try:

            assessment = self.forecasts.assess_staff_demand(
                snapshot,
                event.forecast_hours,
            )

            assessment = StaffDemandAssessment.model_validate(
                assessment.model_dump()
            )

            if (
                assessment.snapshot_id != snapshot.snapshot_id
                or assessment.department_code != event.department_code
                or assessment.shift != state["shift"]
                or assessment.forecast_hours != event.forecast_hours
            ):

                raise InvalidForecastError(
                    "Staff assessment context mismatch."
                )

        except (
            InvalidResourceDataError,
            InvalidForecastError,
        ):

            return self.failure_update(
                state,
                outcome="insufficient_data",
                error_code="invalid_forecast",
                message="Valid staff demand evidence is unavailable.",
                activity="forecast_validation_failed",
            )

        except ProviderUnavailableError:

            return self.failure_update(
                state,
                outcome="failed",
                error_code="provider_unavailable",
                message="Staff forecasting provider is unavailable.",
                activity="forecast_provider_failed",
                retryable=True,
            )

        except AgentError:

            return self.failure_update(
                state,
                outcome="failed",
                error_code="staff_forecast_failure",
                message="Staff demand assessment failed.",
                activity="forecast_failed",
            )

        shortage = assessment.total_projected_shortage

        outcome = (
            "no_shortage"
            if shortage == 0
            else "shortage_detected"
        )

        return {
            "assessment": assessment.model_dump(mode="json"),
            "outcome": outcome,
            "traces": self.add_trace(
                state,
                "demand_assessed",
                (
                    f"Required staff: {assessment.total_required_staff}; "
                    f"assumed coverage: {assessment.total_assumed_coverage}; "
                    f"projected role shortage: {shortage}."
                ),
            ),
        }


    def route_after_assessment(
        self,
        state: StaffAgentState,
    ) -> str:

        if (
            state.get("outcome") == "shortage_detected"
            and self.optimizer is not None
        ):

            return "request_optimization"

        return "generate_reasoning"


    # --------------------------------------------------
    # Node 3: Request optimization
    # --------------------------------------------------

    def request_optimization(
        self,
        state: StaffAgentState,
    ) -> dict:

        assessment = StaffDemandAssessment.model_validate(
            state["assessment"]
        )

        if self.optimizer is None:

            return {
                "outcome": "shortage_detected",
                "traces": self.add_trace(
                    state,
                    "optimization_skipped",
                    "No optimization adapter is configured.",
                ),
            }

        try:

            optimization = self.optimizer.optimize(
                assessment
            )

            optimization = StaffOptimizationResult.model_validate(
                optimization.model_dump()
            )

        except (
            InvalidStaffOptimizationRequest,
            InvalidStaffOptimizationResponse,
        ):

            return self.failure_update(
                state,
                outcome="insufficient_data",
                error_code="invalid_staff_optimization",
                message="Valid staff optimization evidence is unavailable.",
                activity="optimization_validation_failed",
            )

        except ProviderUnavailableError:

            return self.failure_update(
                state,
                outcome="shortage_detected",
                error_code="provider_unavailable",
                message="Optimization provider is unavailable; shortage remains.",
                activity="optimization_provider_failed",
                retryable=True,
            )

        except AgentError:

            return self.failure_update(
                state,
                outcome="shortage_detected",
                error_code="staff_optimization_failure",
                message="Optimization failed; shortage remains.",
                activity="optimization_failed",
            )

        outcome = OPTIMIZATION_OUTCOMES[
            optimization.status
        ]

        return {
            "optimization": optimization.model_dump(
                mode="json"
            ),
            "outcome": outcome,
            "traces": self.add_trace(
                state,
                "optimization_completed",
                (
                    f"Optimization status: {optimization.status}; "
                    f"hypothetical coverage: "
                    f"{optimization.total_covered_shortage}; "
                    "no staff allocation performed."
                ),
            ),
        }


    # --------------------------------------------------
    # Evidence collection
    # --------------------------------------------------

    @staticmethod
    def collect_evidence(
        state: StaffAgentState,
    ) -> list[str]:

        references = []

        snapshot = state.get("snapshot")

        assessment = state.get("assessment")

        optimization = state.get("optimization")

        if snapshot is not None:

            references.append(
                snapshot["snapshot_id"]
            )

        if assessment is not None:

            references.extend([
                assessment["assessment_id"],
                assessment["forecast_id"],
            ])

        if optimization is not None:

            references.append(
                optimization["optimization_id"]
            )

        return references


    # --------------------------------------------------
    # Node 4: Generate validated optional reasoning
    # --------------------------------------------------

    @staticmethod
    def is_reasoning_eligible(
        state: StaffAgentState,
    ) -> bool:
        """Allow external reasoning only for controlled mock evidence."""

        if state.get("outcome") not in (
            "no_shortage",
            "shortage_detected",
            "optimization_infeasible",
            "synthetic_plan_review",
        ):
            return False

        event = state.get("event") or {}
        snapshot = state.get("snapshot")
        assessment = state.get("assessment")
        optimization = state.get("optimization")

        if collecting_emergency_evidence.get():
            return False

        if event.get("synthetic_only") is not True:
            return False

        if snapshot is None or assessment is None:
            return False

        if snapshot.get("data_source") != "synthetic_mock":
            return False

        if assessment.get("resource_data_source") != "synthetic_mock":
            return False

        if assessment.get("forecast_data_source") != "synthetic_mock":
            return False

        if assessment.get("synthetic_only") is not True:
            return False

        if optimization is not None:

            if optimization.get("data_source") != "synthetic_mock":
                return False

            if optimization.get("synthetic_only") is not True:
                return False

        # Restrict external requests to known synthetic
        # departments and role labels.

        if event.get("department_code") not in SYNTHETIC_DEPARTMENTS:
            return False

        allowed_roles = {"doctor", "nurse", "support"}

        role_groups = [
            snapshot.get("role_summaries", []),
            assessment.get("role_assessments", []),
        ]

        if optimization is not None:
            role_groups.append(
                optimization.get("role_coverage", [])
            )

        for group in role_groups:

            for role in group:

                if role.get("role") not in allowed_roles:
                    return False

        # Evidence references must use the generated
        # UUID format rather than arbitrary text.

        try:

            references = StaffAgent.collect_evidence(state)

            for reference in references:

                parsed = UUID(reference)

                if (
                    parsed.version != 4
                    or str(parsed) != reference
                ):
                    return False

        except (ValueError, TypeError, AttributeError, KeyError):
            return False

        return True


    @staticmethod
    def build_reasoning_evidence(
        state: StaffAgentState,
    ) -> dict:
        """Build a restricted aggregate evidence payload."""

        if not StaffAgent.is_reasoning_eligible(state):

            raise ValueError(
                "Staff evidence is not eligible for external reasoning."
            )

        event = HospitalEvent.model_validate(
            state["event"]
        )

        snapshot = StaffCapacitySnapshot.model_validate(
            state["snapshot"]
        )

        assessment = StaffDemandAssessment.model_validate(
            state["assessment"]
        )

        optimization = (
            StaffOptimizationResult.model_validate(
                state["optimization"]
            )
            if state.get("optimization") is not None
            else None
        )

        # Recheck context before exporting evidence.

        for item in (snapshot, assessment, optimization):

            if item is None:
                continue

            if (
                item.department_code != event.department_code
                or item.shift.value != state["shift"]
            ):
                raise ValueError(
                    "Staff evidence context mismatch."
                )

        if (
            assessment.snapshot_id != snapshot.snapshot_id
            or assessment.forecast_hours != event.forecast_hours
        ):
            raise ValueError(
                "Staff assessment reference mismatch."
            )

        if optimization is not None:

            if (
                optimization.assessment_id != assessment.assessment_id
                or optimization.snapshot_id != snapshot.snapshot_id
                or optimization.forecast_id != assessment.forecast_id
                or optimization.forecast_hours != event.forecast_hours
                or optimization.total_requested_shortage
                != assessment.total_projected_shortage
            ):
                raise ValueError(
                    "Staff optimization reference mismatch."
                )

        references = StaffAgent.collect_evidence(state)

        if len(references) != len(set(references)):

            raise ValueError(
                "Duplicate staff evidence identifiers."
            )

        return {
            "synthetic_only": True,

            "department_code": event.department_code,

            "shift": state["shift"],

            "forecast_hours": event.forecast_hours,

            "outcome": state["outcome"],

            "projected_shortage": (
                assessment.total_projected_shortage
            ),

            "evidence_refs": references,

            "snapshot": {
                "total_staff": snapshot.total_staff,
                "available_staff": snapshot.available_staff,
                "on_duty_staff": snapshot.on_duty_staff,
                "busy_staff": snapshot.busy_staff,
                "off_duty_staff": snapshot.off_duty_staff,
                "on_leave_staff": snapshot.on_leave_staff,
                "data_source": snapshot.data_source.value,
            },

            "assessment": {
                "total_required_staff": (
                    assessment.total_required_staff
                ),
                "total_assumed_coverage": (
                    assessment.total_assumed_coverage
                ),
                "total_projected_shortage": (
                    assessment.total_projected_shortage
                ),
                "coverage_policy": assessment.coverage_policy,
                "resource_data_source": (
                    assessment.resource_data_source.value
                ),
                "forecast_data_source": (
                    assessment.forecast_data_source.value
                ),
                "roles": [
                    {
                        "role": role.role,
                        "required_staff": role.required_staff,
                        "total_staff": role.total_staff,
                        "available_staff": role.available_staff,
                        "on_duty_staff": role.on_duty_staff,
                        "busy_staff": role.busy_staff,
                        "off_duty_staff": role.off_duty_staff,
                        "on_leave_staff": role.on_leave_staff,
                        "assumed_coverage": role.assumed_coverage,
                        "projected_shortage": role.projected_shortage,
                        "average_workload_score": (
                            role.average_workload_score
                        ),
                    }
                    for role in assessment.role_assessments
                ],
            },

            "optimization": (
                {
                    "status": optimization.status,
                    "total_requested_shortage": (
                        optimization.total_requested_shortage
                    ),
                    "total_covered_shortage": (
                        optimization.total_covered_shortage
                    ),
                    "total_remaining_shortage": (
                        optimization.total_remaining_shortage
                    ),
                    "data_source": optimization.data_source.value,
                    "hypothetical": True,
                    "executable": False,
                    "execution_performed": False,
                    "roles": [
                        {
                            "role": role.role,
                            "requested_shortage": (
                                role.requested_shortage
                            ),
                            "covered_shortage": (
                                role.covered_shortage
                            ),
                            "remaining_shortage": (
                                role.remaining_shortage
                            ),
                        }
                        for role in optimization.role_coverage
                    ],
                }
                if optimization is not None
                else None
            ),
        }


    @staticmethod
    def validate_reasoning_response(
        response,
        expected: StaffReasoning,
    ) -> StaffReasoning:
        """Reject responses inconsistent with authoritative evidence."""

        if isinstance(response, StaffReasoning):

            response = response.model_dump()

        if not isinstance(response, dict):

            raise TypeError(
                "Unsupported staff reasoning response."
            )

        required_fields = {
            "department_code",
            "shift",
            "outcome",
            "projected_shortage",
            "recommendation",
            "evidence_refs",
        }

        if set(response) != required_fields:

            raise ValueError(
                "Staff reasoning fields mismatch."
            )

        validated = StaffReasoning.model_validate(
            response
        )

        for field in (
            "department_code",
            "shift",
            "outcome",
            "projected_shortage",
            "recommendation",
        ):

            if getattr(validated, field) != getattr(expected, field):

                raise ValueError(
                    f"Staff reasoning {field} mismatch."
                )

        if (
            set(validated.evidence_refs)
            != set(expected.evidence_refs)
            or len(validated.evidence_refs)
            != len(expected.evidence_refs)
        ):

            raise ValueError(
                "Staff reasoning evidence references mismatch."
            )

        return validated


    def generate_reasoning(
        self,
        state: StaffAgentState,
    ) -> dict:
        """Generate optional Groq reasoning with deterministic fallback."""

        event = HospitalEvent.model_validate(
            state["event"]
        )

        assessment = state.get("assessment")
        outcome = state["outcome"]

        shortage = (
            assessment["total_projected_shortage"]
            if assessment is not None
            else None
        )

        fallback = StaffReasoning(
            department_code=event.department_code,
            shift=state["shift"],
            outcome=outcome,
            projected_shortage=shortage,
            recommendation=OUTCOME_RECOMMENDATIONS[outcome],
            evidence_refs=self.collect_evidence(state),
        )

        def fallback_update(
            message,
            error_code=None,
        ):

            update = {
                "reasoning": fallback.model_dump(mode="json"),
                "reasoning_source": "deterministic_fallback",
                "traces": self.add_trace(
                    state,
                    (
                        "reasoning_fallback"
                        if error_code
                        else "reasoning_generated"
                    ),
                    message,
                ),
            }

            if error_code is not None:

                update["errors"] = self.add_error(
                    state,
                    error_code,
                    message,
                )

            return update

        if self.reasoning_provider is None:

            return fallback_update(
                "Deterministic reasoning generated from "
                "validated staff evidence."
            )

        if not self.is_reasoning_eligible(state):

            return fallback_update(
                "Deterministic reasoning used because external "
                "reasoning eligibility requirements were not met."
            )

        try:

            evidence = self.build_reasoning_evidence(
                state
            )

        except (ValueError, TypeError, KeyError, AttributeError):

            return fallback_update(
                "Staff reasoning evidence failed validation.",
                "invalid_reasoning_evidence",
            )

        try:

            response = self.reasoning_provider.reason(
                evidence
            )

        except Exception:

            return fallback_update(
                "Optional reasoning provider failed; "
                "deterministic result preserved.",
                "llm_failure",
            )

        try:

            validated = self.validate_reasoning_response(
                response,
                fallback,
            )

        except (ValueError, TypeError):

            return fallback_update(
                "Inconsistent staff reasoning rejected; "
                "deterministic result preserved.",
                "inconsistent_response",
            )

        return {
            "reasoning": validated.model_dump(mode="json"),

            "reasoning_source": "groq",

            "traces": self.add_trace(
                state,
                "reasoning_generated",
                "Structured Groq reasoning matched "
                "validated staff evidence.",
            ),
        }


    # --------------------------------------------------
    # Finding summary generation
    # --------------------------------------------------

    @staticmethod
    def build_summary(
        state: StaffAgentState,
    ) -> str:

        event = HospitalEvent.model_validate(
            state["event"]
        )

        assessment = state.get("assessment")

        outcome = state["outcome"]

        context = (
            f"{event.department_code}, "
            f"{state['shift']} shift"
        )

        if assessment is None:

            if outcome == "failed":

                return (
                    f"{context}: staff analysis failed. "
                    "Projected shortage could not be established."
                )

            return (
                f"{context}: insufficient staff evidence. "
                "Projected shortage remains unknown."
            )

        shortage = assessment[
            "total_projected_shortage"
        ]

        if outcome == "no_shortage":

            return (
                f"{context}: no projected role shortage under "
                "the synthetic staffing assumptions. "
                "This does not establish clinical staffing adequacy."
            )

        if outcome == "shortage_detected":

            return (
                f"{context}: projected role shortage of {shortage}. "
                "A validated optimization result is unavailable."
            )

        if outcome == "optimization_infeasible":

            return (
                f"{context}: projected role shortage of {shortage}. "
                "The optimization provider reports infeasibility "
                "under its supplied assumptions."
            )

        if outcome == "synthetic_plan_review":

            return (
                f"{context}: projected role shortage of {shortage}. "
                "Hypothetical full coverage was returned. "
                "Actual staffing remains unchanged."
            )

        if outcome == "insufficient_data":

            return (
                f"{context}: projected role shortage of {shortage}. "
                "Additional evidence is required before reviewing "
                "staff allocation options."
            )

        return (
            f"{context}: analysis failed. "
            "No staff allocation was performed."
        )


    # --------------------------------------------------
    # Node 5: Finalize the validated result
    # --------------------------------------------------

    def finalize_result(
        self,
        state: StaffAgentState,
    ) -> dict:

        event = HospitalEvent.model_validate(
            state["event"]
        )

        outcome = state["outcome"]

        severity = (
            FindingSeverity.INFO
            if outcome == "no_shortage"
            else FindingSeverity.WARNING
        )

        finding = AgentFinding(
            agent_name=AgentName.STAFF,
            department_code=event.department_code,
            status=OUTCOME_FINDING_STATUS[
                outcome
            ],
            severity=severity,
            summary=self.build_summary(state),
            evidence_refs=self.collect_evidence(
                state
            ),
            constraints=[
                "Synthetic operational analysis only.",
                "Assumed coverage is not spare staffing capacity.",
                "Workload scores do not establish clinical adequacy.",
                "No cross-role substitution is assumed.",
                "Staff eligibility and working-hour limits require verification.",
                "Optimization coverage is hypothetical.",
                "Resource changes require authorized human approval.",
                "Backend revalidation is required before execution.",
                "No staff allocation or execution is performed.",
            ],
        )

        traces = self.add_trace(
            state,
            "analysis_completed",
            f"Staff Agent finalized outcome: {outcome}.",
        )

        result = StaffAgentResult(
            run_id=state["run_id"],
            event=event,
            shift=state["shift"],
            outcome=outcome,
            snapshot=state.get("snapshot"),
            assessment=state.get("assessment"),
            optimization=state.get("optimization"),
            reasoning=state["reasoning"],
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


    # --------------------------------------------------
    # LangGraph construction
    # --------------------------------------------------

    def build_graph(self):

        graph = StateGraph(
            StaffAgentState
        )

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

        graph.add_edge(
            "request_optimization",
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


    # --------------------------------------------------
    # Public agent entry point
    # --------------------------------------------------

    def run(
        self,
        agent_input: StaffAgentInput | dict,
    ) -> StaffAgentResult:

        raw_input = (
            agent_input.model_dump()
            if isinstance(agent_input, StaffAgentInput)
            else agent_input
        )

        validated = StaffAgentInput.model_validate(
            raw_input
        )

        normalized_department = (
            self.resources.normalize_department(
                validated.event.department_code
            )
        )

        event_data = validated.event.model_dump()

        event_data["department_code"] = (
            normalized_department
        )

        event = HospitalEvent.model_validate(
            event_data
        )

        initial_state: StaffAgentState = {
            "run_id": new_id(),
            "event": event.model_dump(mode="json"),
            "shift": validated.shift.value,
            "snapshot": None,
            "assessment": None,
            "optimization": None,
            "errors": [],
            "traces": [],
        }

        final_state = self.graph.invoke(
            initial_state,
            config={
                "recursion_limit": 12,
            },
        )

        return StaffAgentResult.model_validate(
            final_state["result"]
        )
