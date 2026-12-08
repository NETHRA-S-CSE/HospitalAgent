"""Internal input, state and result models for the Staff Agent."""

from typing import Literal, TypedDict

from pydantic import Field, model_validator

from agents.core.enums import (
    AgentName,
    EventType,
    FindingStatus,
    StaffShift,
)

from agents.core.models import (
    InternalModel,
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


StaffOutcome = Literal[
    "no_shortage",
    "shortage_detected",
    "optimization_infeasible",
    "insufficient_data",
    "synthetic_plan_review",
    "failed",
]


StaffRecommendation = Literal[
    "continue_monitoring",
    "request_optimization",
    "escalate_shortage",
    "retrieve_missing_evidence",
    "review_hypothetical_plan",
    "retry_analysis",
]


StaffReasoningSource = Literal[
    "groq",
    "deterministic_fallback",
]


SUPPORTED_STAFF_EVENTS = frozenset({
    EventType.RESOURCE_CHECK,
    EventType.STAFF_SHORTAGE,
    EventType.EMERGENCY_SURGE,
    EventType.PATIENT_FLOW_ALERT,
})


OUTCOME_RECOMMENDATIONS = {
    "no_shortage": "continue_monitoring",
    "shortage_detected": "request_optimization",
    "optimization_infeasible": "escalate_shortage",
    "insufficient_data": "retrieve_missing_evidence",
    "synthetic_plan_review": "review_hypothetical_plan",
    "failed": "retry_analysis",
}


OUTCOME_FINDING_STATUS = {
    "no_shortage": FindingStatus.SUCCESS,
    "shortage_detected": FindingStatus.SUCCESS,
    "optimization_infeasible": FindingStatus.INFEASIBLE,
    "insufficient_data": FindingStatus.INSUFFICIENT_DATA,
    "synthetic_plan_review": FindingStatus.SUCCESS,
    "failed": FindingStatus.FAILED,
}


OPTIMIZATION_OUTCOMES = {
    "feasible": "synthetic_plan_review",
    "infeasible": "optimization_infeasible",
    "insufficient_data": "insufficient_data",
}


class StaffAgentInput(InternalModel):
    """Staff-specific input without changing HospitalEvent."""

    event: HospitalEvent

    shift: StaffShift

    @model_validator(mode="after")
    def validate_event(self):

        if self.event.event_type not in SUPPORTED_STAFF_EVENTS:

            raise ValueError(
                "Unsupported Staff Agent event type."
            )

        return self


class StaffReasoning(InternalModel):
    """Structured reasoning based on validated evidence."""

    department_code: str = Field(
        min_length=1,
        max_length=32,
    )

    shift: StaffShift

    outcome: StaffOutcome

    projected_shortage: int | None = Field(
        default=None,
        ge=0,
        strict=True,
    )

    recommendation: StaffRecommendation

    evidence_refs: list[str] = Field(
        default_factory=list,
    )

    @model_validator(mode="after")
    def validate_reasoning(self):

        expected_recommendation = (
            OUTCOME_RECOMMENDATIONS[self.outcome]
        )

        if self.recommendation != expected_recommendation:

            raise ValueError(
                "Recommendation does not match outcome."
            )

        if any(
            not reference.strip()
            for reference in self.evidence_refs
        ):

            raise ValueError(
                "Evidence references cannot be blank."
            )

        if len(self.evidence_refs) != len(
            set(self.evidence_refs)
        ):

            raise ValueError(
                "Duplicate reasoning evidence references."
            )

        if self.outcome == "no_shortage":

            if self.projected_shortage != 0:

                raise ValueError(
                    "No-shortage reasoning requires zero shortage."
                )

        if self.outcome in (
            "shortage_detected",
            "optimization_infeasible",
            "synthetic_plan_review",
        ):

            if (
                self.projected_shortage is None
                or self.projected_shortage <= 0
            ):

                raise ValueError(
                    "This outcome requires a positive shortage."
                )

        return self


class StaffAgentResult(InternalModel):
    """Complete non-executable Staff Agent analysis."""

    run_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    agent_name: Literal["staff_agent"] = "staff_agent"

    event: HospitalEvent

    shift: StaffShift

    outcome: StaffOutcome

    snapshot: StaffCapacitySnapshot | None = None

    assessment: StaffDemandAssessment | None = None

    optimization: StaffOptimizationResult | None = None

    reasoning: StaffReasoning

    reasoning_source: StaffReasoningSource = (
        "deterministic_fallback"
    )

    finding: AgentFinding

    errors: list[WorkflowError] = Field(
        default_factory=list,
    )

    traces: list[AgentTrace] = Field(
        default_factory=list,
    )

    synthetic_only: Literal[True] = True

    executable: Literal[False] = False

    execution_performed: Literal[False] = False

    resource_change_requires_approval: Literal[
        True
    ] = True

    backend_revalidation_required: Literal[
        True
    ] = True

    def validate_context(self):

        if self.event.event_type not in SUPPORTED_STAFF_EVENTS:

            raise ValueError(
                "Unsupported Staff Agent event type."
            )

        department = self.event.department_code

        for evidence in (
            self.snapshot,
            self.assessment,
            self.optimization,
            self.reasoning,
        ):

            if evidence is None:
                continue

            if evidence.department_code != department:

                raise ValueError(
                    "Staff evidence department mismatch."
                )

            if evidence.shift != self.shift:

                raise ValueError(
                    "Staff evidence shift mismatch."
                )

        for evidence in (
            self.assessment,
            self.optimization,
        ):

            if evidence is None:
                continue

            if evidence.forecast_hours != self.event.forecast_hours:

                raise ValueError(
                    "Staff evidence forecast horizon mismatch."
                )

    def validate_evidence_chain(self):

        if self.assessment is not None:

            if self.snapshot is None:

                raise ValueError(
                    "Assessment requires a staff snapshot."
                )

            if self.assessment.snapshot_id != self.snapshot.snapshot_id:

                raise ValueError(
                    "Assessment snapshot reference mismatch."
                )

            if (
                self.assessment.resource_data_source
                != self.snapshot.data_source
            ):

                raise ValueError(
                    "Assessment resource source mismatch."
                )

            snapshot_roles = {
                item.role.casefold(): item
                for item in self.snapshot.role_summaries
            }

            assessment_roles = {
                item.role: item
                for item in self.assessment.role_assessments
            }

            if not set(snapshot_roles).issubset(
                assessment_roles
            ):

                raise ValueError(
                    "Assessment omits observed staff roles."
                )

            count_fields = (
                "total_staff",
                "available_staff",
                "on_duty_staff",
                "busy_staff",
                "off_duty_staff",
                "on_leave_staff",
            )

            for role, item in assessment_roles.items():

                source = snapshot_roles.get(role)

                for field in count_fields:

                    expected = (
                        getattr(source, field)
                        if source is not None
                        else 0
                    )

                    if getattr(item, field) != expected:

                        raise ValueError(
                            "Assessment staff counts mismatch."
                        )

                expected_workload = (
                    source.average_workload_score
                    if source is not None
                    else None
                )

                if item.average_workload_score != expected_workload:

                    raise ValueError(
                        "Assessment workload mismatch."
                    )

        if self.optimization is not None:

            if self.assessment is None:

                raise ValueError(
                    "Optimization requires a demand assessment."
                )

            for field in (
                "assessment_id",
                "snapshot_id",
                "forecast_id",
            ):

                if (
                    getattr(self.optimization, field)
                    != getattr(self.assessment, field)
                ):

                    raise ValueError(
                        f"Optimization {field} mismatch."
                    )

            if (
                self.optimization.total_requested_shortage
                != self.assessment.total_projected_shortage
            ):

                raise ValueError(
                    "Optimization total shortage mismatch."
                )

            expected_roles = {
                item.role: item.projected_shortage
                for item in self.assessment.role_assessments
                if item.projected_shortage > 0
            }

            returned_roles = {
                item.role: item.requested_shortage
                for item in self.optimization.role_coverage
            }

            if expected_roles != returned_roles:

                raise ValueError(
                    "Optimization role shortages mismatch."
                )

    def validate_outcome(self):

        shortage = (
            self.assessment.total_projected_shortage
            if self.assessment is not None
            else None
        )

        if self.reasoning.outcome != self.outcome:

            raise ValueError(
                "Reasoning outcome mismatch."
            )

        if self.reasoning.projected_shortage != shortage:

            raise ValueError(
                "Reasoning shortage mismatch."
            )

        if self.outcome == "no_shortage":

            if shortage != 0 or self.optimization is not None:

                raise ValueError(
                    "Invalid no-shortage outcome."
                )

        if self.outcome == "shortage_detected":

            if (
                shortage is None
                or shortage <= 0
                or self.optimization is not None
            ):

                raise ValueError(
                    "Invalid shortage-detected outcome."
                )

        if self.outcome in (
            "synthetic_plan_review",
            "optimization_infeasible",
        ):

            if self.optimization is None:

                raise ValueError(
                    "Outcome requires optimization evidence."
                )

        if self.optimization is not None:

            expected = OPTIMIZATION_OUTCOMES[
                self.optimization.status
            ]

            if self.outcome != expected:

                raise ValueError(
                    "Outcome does not match optimization status."
                )

        if self.outcome == "failed" and not self.errors:

            raise ValueError(
                "Failed result requires error evidence."
            )

        if (
            self.outcome == "insufficient_data"
            and self.optimization is None
            and not self.errors
        ):

            raise ValueError(
                "Insufficient-data result requires evidence."
            )

    def collect_evidence_refs(self) -> list[str]:

        references = []

        if self.snapshot is not None:

            references.append(
                self.snapshot.snapshot_id
            )

        if self.assessment is not None:

            references.extend([
                self.assessment.assessment_id,
                self.assessment.forecast_id,
            ])

        if self.optimization is not None:

            references.append(
                self.optimization.optimization_id
            )

        return references

    def validate_finding_and_traces(self):

        if self.finding.agent_name != AgentName.STAFF:

            raise ValueError(
                "Finding agent mismatch."
            )

        if self.finding.department_code != self.event.department_code:

            raise ValueError(
                "Finding department mismatch."
            )

        if self.finding.status != OUTCOME_FINDING_STATUS[
            self.outcome
        ]:

            raise ValueError(
                "Finding status does not match outcome."
            )

        references = self.collect_evidence_refs()

        expected_refs = set(references)

        if len(references) != len(expected_refs):

            raise ValueError(
                "Duplicate evidence identifiers."
            )

        for actual in (
            self.reasoning.evidence_refs,
            self.finding.evidence_refs,
        ):

            if (
                set(actual) != expected_refs
                or len(actual) != len(expected_refs)
            ):

                raise ValueError(
                    "Staff result evidence references mismatch."
                )

        for trace in self.traces:

            if trace.agent_name != AgentName.STAFF:

                raise ValueError(
                    "Trace agent mismatch."
                )

        for error in self.errors:

            if error.agent_name not in (
                None,
                AgentName.STAFF,
            ):

                raise ValueError(
                    "Error agent mismatch."
                )

    @model_validator(mode="after")
    def validate_result(self):

        self.validate_context()

        self.validate_evidence_chain()

        self.validate_outcome()

        self.validate_finding_and_traces()

        return self


class StaffAgentState(TypedDict, total=False):
    """Internal state used by the Staff Agent LangGraph."""

    run_id: str

    event: dict

    shift: str

    snapshot: dict | None

    assessment: dict | None

    optimization: dict | None

    outcome: StaffOutcome

    reasoning: dict

    reasoning_source: StaffReasoningSource

    finding: dict

    errors: list[dict]

    traces: list[dict]

    result: dict
