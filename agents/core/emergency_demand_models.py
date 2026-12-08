"""Resolved synthetic emergency demand.

Separates incremental forecast demand from explicit
equipment requirements. No capacity calculations or execution.
"""

from typing import Literal

from pydantic import Field, model_validator

from agents.core.models import InternalModel, new_id

from agents.core.emergency_requirement_models import (
    EmergencyStaffRequirement,
    EmergencyEquipmentRequirement,
)


class ResolvedEmergencyDemand(InternalModel):

    resolution_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    context_id: str = Field(min_length=1)

    requirements_id: str = Field(min_length=1)

    source_reference: str = Field(
        min_length=1,
        max_length=128,
    )

    demand_scope: Literal[
        "included_in_forecast",
        "additional_to_forecast",
    ]

    incremental_bed_demand: int = Field(
        ge=0,
        strict=True,
    )

    incremental_staff_demand: list[
        EmergencyStaffRequirement
    ]

    explicit_equipment_demand: list[
        EmergencyEquipmentRequirement
    ]

    policy_version: Literal[
        "synthetic_emergency_demand_v1"
    ] = "synthetic_emergency_demand_v1"

    synthetic_only: Literal[True] = True

    executable: Literal[False] = False

    execution_performed: Literal[False] = False

    resource_change_requires_approval: Literal[True] = True

    backend_revalidation_required: Literal[True] = True

    @model_validator(mode="after")
    def validate_resolved_demand(self):

        roles = [
            item.role
            for item in self.incremental_staff_demand
        ]

        categories = [
            item.category
            for item in self.explicit_equipment_demand
        ]

        if len(roles) != len(set(roles)):
            raise ValueError("Duplicate incremental staff roles.")

        if len(categories) != len(set(categories)):
            raise ValueError("Duplicate equipment categories.")

        if self.demand_scope == "included_in_forecast":

            if self.incremental_bed_demand != 0:
                raise ValueError(
                    "Included bed demand must not be added again."
                )

            if any(
                item.required_staff != 0
                for item in self.incremental_staff_demand
            ):
                raise ValueError(
                    "Included staff demand must not be added again."
                )

        return self

    @property
    def total_incremental_staff_demand(self) -> int:

        return sum(
            item.required_staff
            for item in self.incremental_staff_demand
        )

    def validated_copy(self):

        return type(self).model_validate(
            self.model_dump(mode="python")
        )
