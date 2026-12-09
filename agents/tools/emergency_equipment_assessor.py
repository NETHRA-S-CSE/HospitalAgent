"""Deterministic category-wise emergency equipment assessment.

Internal Member 1 component.
Synthetic operational decision support only.

No equipment allocation, clinical suitability determination,
resource transfer, or execution.
"""

from agents.core.emergency_models import (
    EmergencyEvidence,
)

from agents.core.emergency_demand_models import (
    ResolvedEmergencyDemand,
)

from agents.core.emergency_capacity_models import (
    EmergencyEquipmentAssessment,
)

from agents.core.exceptions import (
    InvalidResourceDataError,
)

from agents.tools.emergency_demand_validator import (
    EmergencyDemandValidator,
)


class EmergencyEquipmentAssessor:
    """Calculate emergency equipment shortages by category."""

    def __init__(self):

        self._validator = EmergencyDemandValidator()

    def assess(
        self,
        evidence: EmergencyEvidence,
    ) -> list[EmergencyEquipmentAssessment]:
        """Validate evidence and assess equipment requirements."""

        validated, _, resolved = (
            self._validator.validate(evidence)
        )

        return self._calculate(
            validated,
            resolved,
        )

    @staticmethod
    def _calculate(
        evidence: EmergencyEvidence,
        resolved: ResolvedEmergencyDemand,
    ) -> list[EmergencyEquipmentAssessment]:
        """Calculate using already validated emergency evidence.

        This method is not an independent validation boundary.
        The emergency demand validator must run first.
        """

        context = evidence.agent_input.context

        requirements = context.resource_requirements

        if (
            requirements is None
            or not requirements.is_complete
        ):

            raise InvalidResourceDataError(
                "Complete emergency requirements are required."
            )

        if (
            resolved.context_id != context.context_id
            or resolved.requirements_id
            != requirements.requirements_id
            or resolved.source_reference
            != requirements.source_reference
            or resolved.demand_scope
            != context.demand_scope
        ):

            raise InvalidResourceDataError(
                "Resolved emergency demand provenance mismatch."
            )

        snapshot = evidence.equipment_snapshot

        if snapshot is None:

            raise InvalidResourceDataError(
                "Complete equipment evidence is required."
            )

        department = (
            evidence.agent_input.event.department_code
            .strip()
            .upper()
        )

        if (
            snapshot.department_code.strip().upper()
            != department
        ):

            raise InvalidResourceDataError(
                "Equipment department mismatch."
            )

        expected = {
            item.category: item.required_equipment
            for item in requirements.equipment_requirements
        }

        if len(expected) != len(
            requirements.equipment_requirements
        ):

            raise InvalidResourceDataError(
                "Duplicate equipment requirements."
            )

        explicit = {
            item.category: item.required_equipment
            for item in resolved.explicit_equipment_demand
        }

        if len(explicit) != len(
            resolved.explicit_equipment_demand
        ):

            raise InvalidResourceDataError(
                "Duplicate resolved equipment categories."
            )

        if explicit != expected:

            raise InvalidResourceDataError(
                "Resolved equipment demand mismatch."
            )

        observed = {
            item.category: item
            for item in snapshot.category_summaries
        }

        if len(observed) != len(
            snapshot.category_summaries
        ):

            raise InvalidResourceDataError(
                "Duplicate observed equipment categories."
            )

        if sum(
            item.total_equipment
            for item in observed.values()
        ) != snapshot.total_equipment:

            raise InvalidResourceDataError(
                "Equipment snapshot total mismatch."
            )

        for category, item in observed.items():

            status_total = (
                item.available_equipment
                + item.in_use_equipment
                + item.maintenance_equipment
                + item.reserved_equipment
            )

            if status_total != item.total_equipment:

                raise InvalidResourceDataError(
                    f"Equipment status count mismatch: {category}."
                )

        assessments = []

        for category in sorted(explicit):

            required = explicit[category]

            summary = observed.get(category)

            # Missing category in a complete, validated
            # snapshot means zero observed local availability.

            available = (
                summary.available_equipment
                if summary is not None
                else 0
            )

            shortage = max(
                0,
                required - available,
            )

            assessments.append(
                EmergencyEquipmentAssessment(
                    category=category,
                    observed_total_equipment=(
                        summary.total_equipment
                        if summary is not None
                        else 0
                    ),
                    required_equipment=required,
                    available_equipment=available,
                    projected_shortage=shortage,
                )
            )

        return assessments
