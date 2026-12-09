"""Internal reasoning, state and result models for the Emergency Agent."""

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
    AgentFinding,
    AgentTrace,
    WorkflowError,
    new_id,
)

from agents.core.emergency_models import (
    EmergencyAgentInput,
    EmergencyEvidence,
)

from agents.core.emergency_capacity_models import (
    EmergencyCapacityAssessment,
)


EmergencyOutcome = Literal[
    "no_shortage",
    "shortage_detected",
    "insufficient_data",
    "failed",
]


EmergencyRecommendation = Literal[
    "continue_monitoring",
    "request_optimization",
    "retrieve_missing_evidence",
    "retry_analysis",
]


EmergencyReasoningSource = Literal[
    "groq",
    "deterministic_fallback",
]


EmergencyShortageDimension = Literal[
    "beds",
    "staff",
    "equipment",
]


SUPPORTED_EMERGENCY_EVENTS = frozenset({
    EventType.EMERGENCY_SURGE,
})


OUTCOME_RECOMMENDATIONS = {
    "no_shortage": "continue_monitoring",
    "shortage_detected": "request_optimization",
    "insufficient_data": "retrieve_missing_evidence",
    "failed": "retry_analysis",
}


OUTCOME_FINDING_STATUS = {
    "no_shortage": FindingStatus.SUCCESS,
    "shortage_detected": FindingStatus.SUCCESS,
    "insufficient_data": FindingStatus.INSUFFICIENT_DATA,
    "failed": FindingStatus.FAILED,
}


class EmergencyReasoning(InternalModel):
    """Structured reasoning based on emergency capacity evidence."""

    department_code: str = Field(
        min_length=1,
        max_length=32,
    )

    shift: StaffShift

    outcome: EmergencyOutcome

    projected_bed_shortage: int | None = Field(
        default=None,
        ge=0,
        strict=True,
    )

    projected_staff_shortage: int | None = Field(
        default=None,
        ge=0,
        strict=True,
    )

    projected_equipment_shortage: int | None = Field(
        default=None,
        ge=0,
        strict=True,
    )

    shortage_dimensions: list[
        EmergencyShortageDimension
    ] = Field(default_factory=list)

    recommendation: EmergencyRecommendation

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

        shortages = {
            "beds": self.projected_bed_shortage,
            "staff": self.projected_staff_shortage,
            "equipment": self.projected_equipment_shortage,
        }

        expected_dimensions = [
            dimension
            for dimension, shortage in shortages.items()
            if shortage is not None and shortage > 0
        ]

        if self.shortage_dimensions != expected_dimensions:
            raise ValueError(
                "Shortage dimensions do not match counts."
            )

        if self.outcome in (
            "no_shortage",
            "shortage_detected",
        ):

            if any(
                shortage is None
                for shortage in shortages.values()
            ):
                raise ValueError(
                    "Successful analysis requires all shortage counts."
                )

            if not self.evidence_refs:
                raise ValueError(
                    "Successful analysis requires evidence references."
                )

        if self.outcome == "no_shortage":

            if any(
                shortage != 0
                for shortage in shortages.values()
            ):
                raise ValueError(
                    "No-shortage outcome requires zero shortages."
                )

        elif self.outcome == "shortage_detected":

            if not expected_dimensions:
                raise ValueError(
                    "Shortage-detected outcome requires a shortage."
                )

        elif self.outcome in (
            "insufficient_data",
            "failed",
        ):

            if any(
                shortage is not None
                for shortage in shortages.values()
            ):
                raise ValueError(
                    "Unsuccessful analysis cannot claim shortage counts."
                )

        return self


class EmergencyAgentResult(InternalModel):
    """Complete non-executable Emergency Agent analysis."""

    run_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    agent_name: Literal[
        "emergency_agent"
    ] = "emergency_agent"

    agent_input: EmergencyAgentInput

    outcome: EmergencyOutcome

    evidence: EmergencyEvidence | None = None

    assessment: EmergencyCapacityAssessment | None = None

    reasoning: EmergencyReasoning

    reasoning_source: EmergencyReasoningSource = (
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

    optimization_performed: Literal[False] = False

    @model_validator(mode="before")
    @classmethod
    def revalidate_nested_models(cls, data):

        if not isinstance(data, dict):
            return data

        data = dict(data)

        nested_models = {
            "agent_input": EmergencyAgentInput,
            "evidence": EmergencyEvidence,
            "assessment": EmergencyCapacityAssessment,
            "reasoning": EmergencyReasoning,
            "finding": AgentFinding,
        }

        for field, model in nested_models.items():

            value = data.get(field)

            if isinstance(value, model):

                data[field] = model.model_validate(
                    value.model_dump(mode="python")
                )

        for field, model in (
            ("errors", WorkflowError),
            ("traces", AgentTrace),
        ):

            values = data.get(field)

            if isinstance(values, list):

                data[field] = [
                    model.model_validate(
                        value.model_dump(mode="python")
                    )
                    if isinstance(value, model)
                    else value
                    for value in values
                ]

        return data

    @property
    def event(self):

        return self.agent_input.event

    @property
    def shift(self):

        return self.agent_input.shift

    @property
    def department_code(self) -> str:

        return self.event.department_code.strip().upper()

    def validate_context(self):

        if self.event.event_type not in SUPPORTED_EMERGENCY_EVENTS:

            raise ValueError(
                "Unsupported Emergency Agent event type."
            )

        if self.reasoning.department_code != self.department_code:

            raise ValueError(
                "Reasoning department mismatch."
            )

        if self.reasoning.shift != self.shift:

            raise ValueError(
                "Reasoning shift mismatch."
            )

        if self.evidence is not None:

            if (
                self.evidence.agent_input.model_dump(mode="python")
                != self.agent_input.model_dump(mode="python")
            ):

                raise ValueError(
                    "Emergency evidence input mismatch."
                )

        if self.assessment is not None:

            assessment = self.assessment

            expected_context = {
                "event_id": self.event.event_id,
                "context_id": self.agent_input.context.context_id,
                "department_code": self.department_code,
                "shift": self.shift,
                "forecast_hours": self.event.forecast_hours,
                "demand_scope": self.agent_input.context.demand_scope,
            }

            for field, expected in expected_context.items():

                if getattr(assessment, field) != expected:

                    raise ValueError(
                        f"Assessment {field} mismatch."
                    )

    def validate_evidence_chain(self):

        if self.assessment is None:
            return

        if self.evidence is None:

            raise ValueError(
                "Capacity assessment requires emergency evidence."
            )

        evidence = self.evidence
        assessment = self.assessment

        if assessment.evidence_id != evidence.evidence_id:

            raise ValueError(
                "Assessment evidence identifier mismatch."
            )

        requirements = self.agent_input.context.resource_requirements

        if requirements is None or not requirements.is_complete:

            raise ValueError(
                "Assessment requires complete resource requirements."
            )

        if assessment.requirements_id != requirements.requirements_id:

            raise ValueError(
                "Assessment requirements identifier mismatch."
            )

        if assessment.source_reference != requirements.source_reference:

            raise ValueError(
                "Assessment requirement source mismatch."
            )

        if not evidence.has_all_resource_evidence:

            raise ValueError(
                "Assessment requires complete resource evidence."
            )

        expected_refs = evidence.collect_evidence_refs()

        if (
            len(assessment.evidence_refs) != len(expected_refs)
            or set(assessment.evidence_refs) != set(expected_refs)
        ):

            raise ValueError(
                "Assessment evidence references mismatch."
            )

        bed = evidence.bed_result
        staff = evidence.staff_result
        equipment = evidence.equipment_snapshot

        if (
            bed is None
            or bed.snapshot is None
            or bed.assessment is None
            or staff is None
            or staff.snapshot is None
            or staff.assessment is None
            or equipment is None
        ):

            raise ValueError(
                "Assessment resource evidence is incomplete."
            )

        expected_bed = {
            "snapshot_id": bed.snapshot.snapshot_id,
            "forecast_id": bed.assessment.forecast_id,
            "baseline_assessment_id": bed.assessment.assessment_id,
            "baseline_demand": (
                bed.assessment.predicted_additional_demand
            ),
            "available_beds": bed.snapshot.available_beds,
            "baseline_shortage": bed.assessment.projected_shortage,
            "incremental_demand": (
                requirements.required_beds
                if assessment.demand_scope == "additional_to_forecast"
                else 0
            ),
        }

        for field, expected in expected_bed.items():

            if getattr(assessment.bed_assessment, field) != expected:

                raise ValueError(
                    f"Bed assessment {field} mismatch."
                )

        expected_staff = {
            "staff_snapshot_id": staff.snapshot.snapshot_id,
            "staff_forecast_id": staff.assessment.forecast_id,
            "staff_baseline_assessment_id": (
                staff.assessment.assessment_id
            ),
            "coverage_policy": staff.assessment.coverage_policy,
        }

        for field, expected in expected_staff.items():

            if getattr(assessment, field) != expected:

                raise ValueError(
                    f"Staff assessment {field} mismatch."
                )

        baseline_roles = {
            item.role: item
            for item in staff.assessment.role_assessments
        }

        assessed_roles = {
            item.role: item
            for item in assessment.staff_assessments
        }

        if set(baseline_roles) != set(assessed_roles):

            raise ValueError(
                "Staff assessment role mismatch."
            )

        required_staff = {
            item.role: item.required_staff
            for item in requirements.staff_requirements
        }

        for role, baseline in baseline_roles.items():

            actual = assessed_roles[role]

            expected_values = {
                "baseline_required_staff": baseline.required_staff,
                "assumed_coverage": baseline.assumed_coverage,
                "baseline_shortage": baseline.projected_shortage,
                "incremental_required_staff": (
                    required_staff.get(role, 0)
                    if assessment.demand_scope == "additional_to_forecast"
                    else 0
                ),
            }

            for field, expected in expected_values.items():

                if getattr(actual, field) != expected:

                    raise ValueError(
                        f"Staff role {role} {field} mismatch."
                    )

        if assessment.equipment_snapshot_id != equipment.snapshot_id:

            raise ValueError(
                "Equipment snapshot identifier mismatch."
            )

        required_equipment = {
            item.category: item.required_equipment
            for item in requirements.equipment_requirements
        }

        assessed_equipment = {
            item.category: item
            for item in assessment.equipment_assessments
        }

        if set(required_equipment) != set(assessed_equipment):

            raise ValueError(
                "Equipment requirement categories mismatch."
            )

        observed_equipment = {
            item.category: item
            for item in equipment.category_summaries
        }

        for category, required in required_equipment.items():

            actual = assessed_equipment[category]
            observed = observed_equipment.get(category)

            expected_values = {
                "required_equipment": required,
                "observed_total_equipment": (
                    observed.total_equipment
                    if observed is not None
                    else 0
                ),
                "available_equipment": (
                    observed.available_equipment
                    if observed is not None
                    else 0
                ),
            }

            for field, expected in expected_values.items():

                if getattr(actual, field) != expected:

                    raise ValueError(
                        f"Equipment {category} {field} mismatch."
                    )

    def collect_evidence_refs(self) -> list[str]:

        references = [
            self.agent_input.context.context_id,
        ]

        requirements = self.agent_input.context.resource_requirements

        if requirements is not None:

            references.append(
                requirements.requirements_id
            )

        if self.evidence is not None:

            references = [
                self.evidence.evidence_id,
                *self.evidence.collect_evidence_refs(),
            ]

        if self.assessment is not None:

            references.extend([
                self.assessment.readiness_id,
                self.assessment.resolution_id,
                self.assessment.assessment_id,
            ])

        return references

    def validate_outcome(self):

        if self.reasoning.outcome != self.outcome:

            raise ValueError(
                "Reasoning outcome mismatch."
            )

        successful = self.outcome in (
            "no_shortage",
            "shortage_detected",
        )

        if successful:

            if self.assessment is None:

                raise ValueError(
                    "Successful result requires capacity assessment."
                )

            assessment = self.assessment

            expected_counts = (
                assessment.adjusted_bed_shortage,
                assessment.total_adjusted_staff_shortage,
                assessment.total_equipment_shortage,
            )

            actual_counts = (
                self.reasoning.projected_bed_shortage,
                self.reasoning.projected_staff_shortage,
                self.reasoning.projected_equipment_shortage,
            )

            if actual_counts != expected_counts:

                raise ValueError(
                    "Reasoning shortage counts mismatch."
                )

            if (
                self.reasoning.shortage_dimensions
                != assessment.shortage_dimensions
            ):

                raise ValueError(
                    "Reasoning shortage dimensions mismatch."
                )

            expected_outcome = (
                "shortage_detected"
                if assessment.optimization_required
                else "no_shortage"
            )

            if self.outcome != expected_outcome:

                raise ValueError(
                    "Outcome does not match capacity assessment."
                )

        else:

            if self.assessment is not None:

                raise ValueError(
                    "Unsuccessful result cannot claim a capacity assessment."
                )

            if not self.errors:

                raise ValueError(
                    "Unsuccessful result requires structured errors."
                )

    def validate_finding_and_traces(self):

        if self.finding.agent_name != AgentName.EMERGENCY:

            raise ValueError(
                "Finding agent mismatch."
            )

        if self.finding.department_code != self.department_code:

            raise ValueError(
                "Finding department mismatch."
            )

        if self.finding.status != OUTCOME_FINDING_STATUS[self.outcome]:

            raise ValueError(
                "Finding status mismatch."
            )

        references = self.collect_evidence_refs()

        expected_refs = set(references)

        if any(not ref.strip() for ref in references):

            raise ValueError(
                "Evidence identifiers cannot be blank."
            )

        if len(references) != len(expected_refs):

            raise ValueError(
                "Duplicate evidence identifiers."
            )

        for actual in (
            self.reasoning.evidence_refs,
            self.finding.evidence_refs,
        ):

            if (
                len(actual) != len(expected_refs)
                or set(actual) != expected_refs
            ):

                raise ValueError(
                    "Emergency result evidence references mismatch."
                )

        for trace in self.traces:

            if trace.agent_name != AgentName.EMERGENCY:

                raise ValueError(
                    "Trace agent mismatch."
                )

        for error in self.errors:

            if error.agent_name not in (
                None,
                AgentName.EMERGENCY,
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

    def validated_copy(self):

        return type(self).model_validate(
            self.model_dump(mode="python")
        )


    @model_validator(mode="after")
    def _validate_explicit_demand_consistency(self):
        """Reject inconsistent explicit emergency requirements.

        This is a structural consistency check, not a new
        time-sensitive readiness evaluation.
        """

        if self.assessment is None:
            return self

        if self.evidence is None:
            raise ValueError(
                "Capacity assessment requires resource evidence."
            )

        context = self.agent_input.context
        requirements = context.resource_requirements

        if requirements is None or not requirements.is_complete:
            raise ValueError(
                "Capacity assessment requires complete "
                "emergency resource requirements."
            )

        bed_result = self.evidence.bed_result
        staff_result = self.evidence.staff_result

        if (
            bed_result is None
            or bed_result.assessment is None
            or staff_result is None
            or staff_result.assessment is None
        ):
            raise ValueError(
                "Complete baseline bed and staff assessments "
                "are required."
            )

        baseline_bed_demand = (
            bed_result.assessment.predicted_additional_demand
        )

        baseline_staff_requirements = {
            item.role.strip().casefold(): item.required_staff
            for item in staff_result.assessment.role_assessments
        }

        included = (
            context.demand_scope == "included_in_forecast"
        )

        if (
            included
            and requirements.required_beds > baseline_bed_demand
        ):
            raise ValueError(
                "Included emergency bed requirement exceeds "
                "baseline forecast demand."
            )

        for requirement in requirements.staff_requirements:

            role = requirement.role.strip().casefold()
            required = requirement.required_staff

            if required == 0:
                continue

            if role not in baseline_staff_requirements:
                raise ValueError(
                    "Positive emergency staff requirement "
                    f"has no baseline forecast role: {role}."
                )

            if (
                included
                and required > baseline_staff_requirements[role]
            ):
                raise ValueError(
                    "Included emergency staff requirement "
                    f"exceeds baseline forecast for role: {role}."
                )

        return self



class EmergencyAgentState(TypedDict, total=False):
    """Internal state used by the Emergency Agent LangGraph."""

    run_id: str

    agent_input: dict

    bed_result: dict | None

    staff_result: dict | None

    equipment_snapshot: dict | None

    evidence: dict | None

    assessment: dict | None

    outcome: EmergencyOutcome

    reasoning: dict

    reasoning_source: EmergencyReasoningSource

    finding: dict

    errors: list[dict]

    traces: list[dict]

    result: dict
