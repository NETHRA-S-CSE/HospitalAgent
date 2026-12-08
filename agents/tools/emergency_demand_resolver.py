"""Deterministic emergency demand scope resolution."""

from pydantic import ValidationError

from agents.core.emergency_models import EmergencyContext

from agents.core.emergency_demand_models import (
    ResolvedEmergencyDemand,
)

from agents.core.exceptions import InvalidResourceDataError


class EmergencyDemandResolver:
    """Resolve explicitly supplied synthetic emergency demand."""

    def resolve(
        self,
        context: EmergencyContext,
    ) -> ResolvedEmergencyDemand:

        if not isinstance(context, EmergencyContext):

            raise InvalidResourceDataError(
                "Expected an EmergencyContext instance."
            )

        try:

            validated = EmergencyContext.model_validate(
                context.model_dump(mode="python")
            )

        except ValidationError as exc:

            raise InvalidResourceDataError(
                "Invalid emergency context."
            ) from exc

        if validated.demand_scope == "unknown":

            raise InvalidResourceDataError(
                "Emergency demand scope is unknown."
            )

        requirements = validated.resource_requirements

        if requirements is None:

            raise InvalidResourceDataError(
                "Explicit emergency requirements are missing."
            )

        if not requirements.is_complete:

            missing = ", ".join(
                requirements.missing_requirement_dimensions
            )

            raise InvalidResourceDataError(
                f"Incomplete emergency requirements: {missing}."
            )

        additional = (
            validated.demand_scope == "additional_to_forecast"
        )

        bed_demand = (
            requirements.required_beds
            if additional
            else 0
        )

        staff_demand = [
            {
                "role": item.role,
                "required_staff": (
                    item.required_staff
                    if additional
                    else 0
                ),
            }
            for item in requirements.staff_requirements
        ]

        equipment_demand = [
            item.model_dump(mode="python")
            for item in requirements.equipment_requirements
        ]

        return ResolvedEmergencyDemand(
            context_id=validated.context_id,
            requirements_id=requirements.requirements_id,
            source_reference=requirements.source_reference,
            demand_scope=validated.demand_scope,
            incremental_bed_demand=bed_demand,
            incremental_staff_demand=staff_demand,
            explicit_equipment_demand=equipment_demand,
        )
