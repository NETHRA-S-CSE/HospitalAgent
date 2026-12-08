"""Provisional internal emergency coordination models.

Synthetic operational decision support only.
These models are not finalized cross-member contracts.
"""

from typing import Literal

from pydantic import (
    Field,
    model_validator,
)

from agents.core.equipment_models import (
    EquipmentCapacitySnapshot,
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


from agents.core.emergency_requirement_models import (
    EmergencyResourceRequirements,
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

    resource_requirements: EmergencyResourceRequirements | None = None

    supplied_priority_references: list[str] = Field(
        default_factory=list,
    )

    synthetic_only: Literal[True] = True

    @model_validator(mode="before")
    @classmethod
    def revalidate_resource_requirements(cls, data):
        """Revalidate supplied requirements without corrupting model types."""

        if isinstance(data, cls):
            data = data.model_dump(mode="python")

        if not isinstance(data, dict):
            return data

        payload = dict(data)

        requirements = payload.get("resource_requirements")

        if isinstance(requirements, EmergencyResourceRequirements):

            payload["resource_requirements"] = (
                requirements.validated_copy()
            )

        return payload

    @property
    def has_resource_requirements(self) -> bool:

        return self.resource_requirements is not None

    @property
    def has_complete_resource_requirements(self) -> bool:

        return (
            self.resource_requirements is not None
            and self.resource_requirements.is_complete
        )

    @property
    def missing_requirement_dimensions(self) -> list[str]:

        if self.resource_requirements is None:

            return ["beds", "staff", "equipment"]

        return self.resource_requirements.missing_requirement_dimensions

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

    equipment_snapshot: EquipmentCapacitySnapshot | None = None

    synthetic_only: Literal[True] = True

    executable: Literal[False] = False

    execution_performed: Literal[False] = False

    resource_change_requires_approval: Literal[True] = True

    backend_revalidation_required: Literal[True] = True

    def collect_evidence_refs(self) -> list[str]:

        references = [
            self.agent_input.context.context_id,
        ]

        requirements = (
            self.agent_input.context.resource_requirements
        )

        if requirements is not None:

            references.append(
                requirements.requirements_id
            )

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

        if self.equipment_snapshot is not None:
            references.append(
                self.equipment_snapshot.snapshot_id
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


    @model_validator(mode="after")
    def validate_equipment_evidence(self):
        """Ensure equipment belongs to the emergency department."""

        if self.equipment_snapshot is None:
            return self

        department = (
            self.agent_input.event.department_code
            .strip()
            .upper()
        )

        if self.equipment_snapshot.department_code != department:
            raise ValueError(
                "Equipment snapshot department mismatch."
            )

        references = self.collect_evidence_refs()

        if len(references) != len(set(references)):
            raise ValueError(
                "Duplicate emergency evidence references."
            )

        return self

    @property
    def has_equipment_evidence(self) -> bool:
        """Distinguish missing equipment from confirmed empty data."""

        return self.equipment_snapshot is not None

    @property
    def has_all_resource_evidence(self) -> bool:
        """Check evidence presence, not freshness or readiness."""

        return (
            self.has_bed_and_staff_assessments
            and self.has_equipment_evidence
        )

    @property
    def missing_resource_evidence(self) -> list[str]:
        """Extend existing missing evidence checks."""

        missing = list(self.missing_evidence)

        if self.equipment_snapshot is None:
            missing.append("equipment_snapshot")

        return missing


    @model_validator(mode="before")
    @classmethod
    def revalidate_nested_evidence(cls, data):
        """Reconstruct nested models from their current values."""

        if isinstance(data, cls):
            data = data.model_dump(mode="python")

        if not isinstance(data, dict):
            return data

        payload = dict(data)

        nested_models = {
            "agent_input": EmergencyAgentInput,
            "bed_result": BedAgentResult,
            "staff_result": StaffAgentResult,
            "equipment_snapshot": EquipmentCapacitySnapshot,
        }

        for field_name, model_type in nested_models.items():

            value = payload.get(field_name)

            if isinstance(value, model_type):

                payload[field_name] = model_type.model_validate(
                    value.model_dump(mode="python")
                )

        return payload

    def validated_copy(self):
        """Revalidate current evidence before downstream use."""

        return type(self).model_validate(
            self.model_dump(mode="python")
        )
