"""Explicit emergency resource requirements.

Provisional internal Member 1 models.

Requirements are supplied by synthetic scenarios.
They are not inferred from patient arrivals or generated
by an LLM, and do not represent clinical staffing standards.
"""

from typing import Literal

from pydantic import (
    Field,
    field_validator,
    model_validator,
)

from agents.core.models import (
    InternalModel,
    new_id,
)


EmergencyEquipmentCategory = Literal[
    "ventilator",
    "wheelchair",
    "patient_monitor",
    "infusion_pump",
]


class EmergencyStaffRequirement(InternalModel):
    """Explicit emergency staffing requirement for one role."""

    role: str = Field(
        min_length=1,
        max_length=64,
    )

    required_staff: int = Field(
        ge=0,
        strict=True,
    )

    @field_validator("role")
    @classmethod
    def normalize_role(cls, value: str) -> str:

        return value.strip().casefold()


class EmergencyEquipmentRequirement(InternalModel):
    """Explicit emergency requirement for one equipment category."""

    category: EmergencyEquipmentCategory

    required_equipment: int = Field(
        ge=0,
        strict=True,
    )


class EmergencyResourceRequirements(InternalModel):
    """Explicit scenario-supplied emergency requirements."""

    requirements_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    source_reference: str = Field(
        min_length=1,
        max_length=128,
    )

    source_type: Literal[
        "synthetic_scenario"
    ] = "synthetic_scenario"

    required_beds: int | None = Field(
        default=None,
        ge=0,
        strict=True,
    )

    staff_requirements: list[
        EmergencyStaffRequirement
    ] | None = None

    equipment_requirements: list[
        EmergencyEquipmentRequirement
    ] | None = None

    synthetic_only: Literal[True] = True

    executable: Literal[False] = False

    execution_performed: Literal[False] = False

    resource_change_requires_approval: Literal[True] = True

    backend_revalidation_required: Literal[True] = True

    @model_validator(mode="before")
    @classmethod
    def revalidate_nested_requirements(cls, data):
        """Preserve nested model types during assignment validation."""

        if isinstance(data, cls):

            data = data.model_dump(mode="python")

        if not isinstance(data, dict):

            return data

        payload = dict(data)

        nested_models = {
            "staff_requirements": EmergencyStaffRequirement,
            "equipment_requirements": EmergencyEquipmentRequirement,
        }

        for field_name, model_type in nested_models.items():

            values = payload.get(field_name)

            if not isinstance(values, list):

                continue

            payload[field_name] = [
                model_type.model_validate(
                    value.model_dump(mode="python")
                )
                if isinstance(value, model_type)
                else value
                for value in values
            ]

        return payload

    @model_validator(mode="after")
    def validate_unique_requirements(self):

        if self.staff_requirements is not None:

            roles = [
                requirement.role
                for requirement in self.staff_requirements
            ]

            if len(roles) != len(set(roles)):

                raise ValueError(
                    "Duplicate emergency staffing roles."
                )

        if self.equipment_requirements is not None:

            categories = [
                requirement.category
                for requirement in self.equipment_requirements
            ]

            if len(categories) != len(set(categories)):

                raise ValueError(
                    "Duplicate emergency equipment categories."
                )

        return self

    @property
    def missing_requirement_dimensions(self) -> list[str]:
        """Identify dimensions without explicit requirements."""

        missing = []

        if self.required_beds is None:

            missing.append("beds")

        if self.staff_requirements is None:

            missing.append("staff")

        if self.equipment_requirements is None:

            missing.append("equipment")

        return missing

    @property
    def is_complete(self) -> bool:
        """Check whether all dimensions are explicitly supplied."""

        return not self.missing_requirement_dimensions

    @property
    def total_required_staff(self) -> int | None:

        if self.staff_requirements is None:

            return None

        return sum(
            requirement.required_staff
            for requirement in self.staff_requirements
        )

    @property
    def total_required_equipment(self) -> int | None:

        if self.equipment_requirements is None:

            return None

        return sum(
            requirement.required_equipment
            for requirement in self.equipment_requirements
        )

    def get_staff_requirement(
        self,
        role: str,
    ) -> EmergencyStaffRequirement | None:

        if self.staff_requirements is None:

            return None

        normalized_role = role.strip().casefold()

        for requirement in self.staff_requirements:

            if requirement.role == normalized_role:

                return requirement

        return None

    def get_equipment_requirement(
        self,
        category: EmergencyEquipmentCategory,
    ) -> EmergencyEquipmentRequirement | None:

        if self.equipment_requirements is None:

            return None

        for requirement in self.equipment_requirements:

            if requirement.category == category:

                return requirement

        return None

    def validated_copy(self):
        """Return an independently validated requirements model."""

        return type(self).model_validate(
            self.model_dump(mode="python")
        )
