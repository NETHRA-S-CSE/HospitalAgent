"""Internal models for the HospitalAgent Bed Management Agent."""

from typing import Literal, TypedDict

from pydantic import Field, model_validator

from agents.core.enums import (
    AgentName,
    FindingStatus,
)

from agents.core.models import (
    InternalModel,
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
    SimulationResult,
)


BedOutcome = Literal[
    "no_shortage",
    "shortage_detected",
    "optimization_infeasible",
    "insufficient_data",
    "synthetic_plan_review",
    "failed",
]


BedRecommendation = Literal[
    "continue_monitoring",
    "request_optimization",
    "escalate_shortage",
    "retrieve_missing_evidence",
    "review_hypothetical_plan",
    "retry_analysis",
]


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


class BedReasoning(InternalModel):
    """Restricted structured reasoning response from Groq."""

    department_code: str = Field(
        min_length=1,
        max_length=32,
    )

    outcome: BedOutcome

    projected_shortage: int | None = Field(
        default=None,
        ge=0,
        strict=True,
    )

    recommendation: BedRecommendation

    evidence_refs: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_recommendation(self):

        expected = OUTCOME_RECOMMENDATIONS[
            self.outcome
        ]

        if self.recommendation != expected:
            raise ValueError(
                "Recommendation does not match outcome."
            )

        if len(set(self.evidence_refs)) != len(
            self.evidence_refs
        ):
            raise ValueError(
                "Duplicate evidence references."
            )

        if any(
            not ref.strip()
            for ref in self.evidence_refs
        ):
            raise ValueError(
                "Blank evidence reference."
            )

        return self


class BedAgentResult(InternalModel):
    """Validated output returned by the Bed Management Agent."""

    run_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    agent_name: Literal["bed_agent"] = "bed_agent"

    event: HospitalEvent

    outcome: BedOutcome

    snapshot: BedCapacitySnapshot | None = None

    assessment: BedDemandAssessment | None = None

    optimization: OptimizationResult | None = None

    simulation: SimulationResult | None = None

    reasoning: BedReasoning

    reasoning_source: Literal[
        "groq",
        "deterministic_fallback",
    ]

    finding: AgentFinding

    errors: list[WorkflowError] = Field(
        default_factory=list
    )

    traces: list[AgentTrace] = Field(
        default_factory=list
    )

    executable: Literal[False] = False

    execution_performed: Literal[False] = False

    resource_change_requires_approval: Literal[True] = True

    backend_revalidation_required: Literal[True] = True

    @model_validator(mode="after")
    def validate_evidence(self):

        department = self.event.department_code

        if self.finding.agent_name != AgentName.BED:
            raise ValueError("Incorrect finding agent.")

        if self.finding.department_code != department:
            raise ValueError("Finding department mismatch.")

        if self.reasoning.department_code != department:
            raise ValueError("Reasoning department mismatch.")

        if self.reasoning.outcome != self.outcome:
            raise ValueError("Reasoning outcome mismatch.")

        if self.finding.status != (
            OUTCOME_FINDING_STATUS[self.outcome]
        ):
            raise ValueError("Finding status mismatch.")

        evidence = set()

        if self.snapshot is not None:

            if self.snapshot.department_code != department:
                raise ValueError(
                    "Snapshot department mismatch."
                )

            evidence.add(self.snapshot.snapshot_id)

        if self.assessment is not None:

            if self.snapshot is None:
                raise ValueError(
                    "Assessment requires a snapshot."
                )

            if (
                self.assessment.snapshot_id
                != self.snapshot.snapshot_id
            ):
                raise ValueError(
                    "Assessment snapshot mismatch."
                )

            if self.assessment.department_code != department:
                raise ValueError(
                    "Assessment department mismatch."
                )

            if (
                self.assessment.forecast_hours
                != self.event.forecast_hours
            ):
                raise ValueError(
                    "Assessment horizon mismatch."
                )

            if (
                self.assessment.available_beds
                != self.snapshot.available_beds
            ):
                raise ValueError(
                    "Assessment capacity mismatch."
                )

            if (
                self.assessment.resource_data_source
                != self.snapshot.data_source
            ):
                raise ValueError(
                    "Assessment resource source mismatch."
                )

            evidence.update([
                self.assessment.assessment_id,
                self.assessment.forecast_id,
            ])

        if self.optimization is not None:

            if self.assessment is None:
                raise ValueError(
                    "Optimization requires an assessment."
                )

            expected = (
                self.assessment.assessment_id,
                self.assessment.snapshot_id,
                department,
                self.assessment.projected_shortage,
            )

            actual = (
                self.optimization.assessment_id,
                self.optimization.snapshot_id,
                self.optimization.department_code,
                self.optimization.requested_shortage,
            )

            if actual != expected:
                raise ValueError(
                    "Optimization evidence mismatch."
                )

            evidence.add(
                self.optimization.optimization_id
            )

        if self.simulation is not None:

            if (
                self.optimization is None
                or self.optimization.status != "feasible"
                or self.assessment is None
            ):
                raise ValueError(
                    "Simulation requires feasible optimization."
                )

            expected = (
                self.optimization.optimization_id,
                self.assessment.assessment_id,
                self.assessment.snapshot_id,
                department,
                self.assessment.forecast_hours,
                self.assessment.projected_shortage,
            )

            actual = (
                self.simulation.optimization_id,
                self.simulation.assessment_id,
                self.simulation.snapshot_id,
                self.simulation.department_code,
                self.simulation.forecast_hours,
                self.simulation.baseline_shortage,
            )

            if actual != expected:
                raise ValueError(
                    "Simulation evidence mismatch."
                )

            evidence.add(self.simulation.simulation_id)

        shortage = (
            self.assessment.projected_shortage
            if self.assessment is not None
            else None
        )

        if self.reasoning.projected_shortage != shortage:
            raise ValueError(
                "Reasoning shortage mismatch."
            )

        if set(self.reasoning.evidence_refs) != evidence:
            raise ValueError(
                "Reasoning evidence mismatch."
            )

        if set(self.finding.evidence_refs) != evidence:
            raise ValueError(
                "Finding evidence mismatch."
            )

        if self.outcome == "no_shortage":

            if shortage != 0:
                raise ValueError(
                    "No-shortage outcome is inconsistent."
                )

        elif self.outcome in (
            "shortage_detected",
            "optimization_infeasible",
            "synthetic_plan_review",
        ):

            if shortage is None or shortage <= 0:
                raise ValueError(
                    "Outcome requires a positive shortage."
                )

        if self.outcome == "optimization_infeasible":

            if (
                self.optimization is None
                or self.optimization.status != "infeasible"
            ):
                raise ValueError(
                    "Missing infeasible optimization result."
                )

        if self.outcome == "synthetic_plan_review":

            if (
                self.optimization is None
                or self.optimization.status != "feasible"
            ):
                raise ValueError(
                    "Plan review requires feasible provider output."
                )

        if self.optimization is not None:

            expected_outcome = {
                "feasible": "synthetic_plan_review",
                "infeasible": "optimization_infeasible",
                "insufficient_data": "insufficient_data",
            }[self.optimization.status]

            if self.outcome not in (
                expected_outcome,
                "failed",
            ):
                raise ValueError(
                    "Outcome contradicts optimization status."
                )

        if self.outcome == "failed" and not self.errors:
            raise ValueError(
                "Failed outcome requires error evidence."
            )

        if any(
            trace.agent_name != AgentName.BED
            for trace in self.traces
        ):
            raise ValueError(
                "Incorrect agent trace."
            )

        return self


class BedAgentState(TypedDict, total=False):
    """Private state for the Bed Agent LangGraph workflow."""

    run_id: str

    event: dict

    snapshot: dict | None

    assessment: dict | None

    optimization: dict | None

    simulation: dict | None

    outcome: BedOutcome

    reasoning: dict | None

    reasoning_source: str

    finding: dict | None

    errors: list[dict]

    traces: list[dict]

    result: dict
