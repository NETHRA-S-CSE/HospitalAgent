"""Provisional internal emergency coordination models.

Synthetic operational decision support only.
These models are not finalized cross-member contracts.
"""

from typing import Literal

from pydantic import (
    Field,
    model_validator,
)

from agents.core.enums import (
    EventType,
    StaffShift,
)

from agents.core.models import (
    InternalModel,
    HospitalEvent,
    new_id,
)

from agents.core.bed_agent_models import (
    BedAgentResult,
)

from agents.core.staff_agent_models import (
    StaffAgentResult,
)


EmergencyDemandScope = Literal[
    "included_in_forecast",
    "additional_to_forecast",
    "unknown",
]


class EmergencyContext(InternalModel):
    """Explicit synthetic emergency context."""

    context_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    expected_arrivals: int = Field(
        ge=0,
        strict=True,
    )

    demand_scope: EmergencyDemandScope

    supplied_priority_references: list[str] = Field(
        default_factory=list,
    )

    synthetic_only: Literal[True] = True

    @model_validator(mode="after")
    def validate_priorities(self):

        references = self.supplied_priority_references

        if any(
            not reference.strip()
            for reference in references
        ):

            raise ValueError(
                "Priority references cannot be blank."
            )

        if len(references) != len(set(references)):

            raise ValueError(
                "Duplicate priority references."
            )

        return self


class EmergencyAgentInput(InternalModel):
    """Emergency-specific input without modifying HospitalEvent."""

    event: HospitalEvent

    shift: StaffShift

    context: EmergencyContext

    synthetic_only: Literal[True] = True

    @model_validator(mode="after")
    def validate_event(self):

        if self.event.event_type != EventType.EMERGENCY_SURGE:

            raise ValueError(
                "Emergency Agent requires an emergency surge event."
            )

        return self


class EmergencyEvidence(InternalModel):
    """Validated evidence from existing specialized agents."""

    evidence_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    agent_input: EmergencyAgentInput

    bed_result: BedAgentResult | None = None

    staff_result: StaffAgentResult | None = None

    synthetic_only: Literal[True] = True

    executable: Literal[False] = False

    execution_performed: Literal[False] = False

    resource_change_requires_approval: Literal[True] = True

    backend_revalidation_required: Literal[True] = True

    def collect_evidence_refs(self) -> list[str]:

        references = [
            self.agent_input.context.context_id,
        ]

        for result in (
            self.bed_result,
            self.staff_result,
        ):

            if result is None:
                continue

            references.append(result.run_id)

            references.extend(
                result.reasoning.evidence_refs
            )

        return references

    @model_validator(mode="after")
    def validate_evidence(self):

        event = self.agent_input.event

        expected_department = (
            event.department_code.strip().upper()
        )

        for result in (
            self.bed_result,
            self.staff_result,
        ):

            if result is None:
                continue

            result_event = result.event

            if result_event.event_id != event.event_id:

                raise ValueError(
                    "Emergency evidence event mismatch."
                )

            if (
                result_event.department_code
                != expected_department
            ):

                raise ValueError(
                    "Emergency evidence department mismatch."
                )

            if result_event.event_type != event.event_type:

                raise ValueError(
                    "Emergency evidence event type mismatch."
                )

            if (
                result_event.forecast_hours
                != event.forecast_hours
            ):

                raise ValueError(
                    "Emergency evidence forecast horizon mismatch."
                )

        if self.staff_result is not None:

            if self.staff_result.shift != self.agent_input.shift:

                raise ValueError(
                    "Emergency evidence staff shift mismatch."
                )

        references = self.collect_evidence_refs()

        if any(
            not reference.strip()
            for reference in references
        ):

            raise ValueError(
                "Emergency evidence references cannot be blank."
            )

        if len(references) != len(set(references)):

            raise ValueError(
                "Duplicate emergency evidence references."
            )

        return self

    @property
    def bed_projected_shortage(self) -> int | None:

        if (
            self.bed_result is None
            or self.bed_result.assessment is None
        ):

            return None

        return self.bed_result.assessment.projected_shortage

    @property
    def staff_projected_shortage(self) -> int | None:

        if (
            self.staff_result is None
            or self.staff_result.assessment is None
        ):

            return None

        return (
            self.staff_result.assessment.total_projected_shortage
        )

    @property
    def has_bed_and_staff_assessments(self) -> bool:

        return (
            self.bed_projected_shortage is not None
            and self.staff_projected_shortage is not None
        )

    @property
    def missing_evidence(self) -> list[str]:

        missing = []

        if self.bed_projected_shortage is None:

            missing.append("bed_assessment")

        if self.staff_projected_shortage is None:

            missing.append("staff_assessment")

        if self.agent_input.context.demand_scope == "unknown":

            missing.append("emergency_demand_scope")

        return missing
