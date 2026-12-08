"""Cross-evidence validation for synthetic emergency demand."""

from agents.core.emergency_models import EmergencyEvidence

from agents.core.emergency_demand_models import (
    ResolvedEmergencyDemand,
)

from agents.core.emergency_readiness_models import (
    EmergencyReadinessResult,
)

from agents.core.exceptions import InvalidResourceDataError

from agents.tools.emergency_evidence_gate import (
    EmergencyEvidenceGate,
)

from agents.tools.emergency_demand_resolver import (
    EmergencyDemandResolver,
)


class EmergencyDemandValidator:
    """Validate emergency demand against current resource evidence."""

    def __init__(self):

        self._gate = EmergencyEvidenceGate()

        self._resolver = EmergencyDemandResolver()

    def validate(
        self,
        evidence: EmergencyEvidence,
    ) -> tuple[
        EmergencyEvidence,
        EmergencyReadinessResult,
        ResolvedEmergencyDemand,
    ]:

        validated, readiness = self._gate.require_ready(
            evidence
        )

        context = validated.agent_input.context

        resolved = self._resolver.resolve(context)

        requirements = context.resource_requirements

        if requirements is None or not requirements.is_complete:

            raise InvalidResourceDataError(
                "Complete emergency requirements are required."
            )

        bed_result = validated.bed_result

        staff_result = validated.staff_result

        if (
            bed_result is None
            or bed_result.assessment is None
            or staff_result is None
            or staff_result.assessment is None
            or validated.equipment_snapshot is None
        ):

            raise InvalidResourceDataError(
                "Complete resource evidence is required."
            )

        bed_assessment = bed_result.assessment

        staff_assessment = staff_result.assessment

        baseline_staff = {
            item.role.strip().casefold(): item
            for item in staff_assessment.role_assessments
        }

        included = (
            context.demand_scope == "included_in_forecast"
        )

        if included:

            if (
                requirements.required_beds
                > bed_assessment.predicted_additional_demand
            ):

                raise InvalidResourceDataError(
                    "Included emergency bed requirements exceed "
                    "baseline forecast demand."
                )

        for requirement in requirements.staff_requirements:

            role = requirement.role

            quantity = requirement.required_staff

            if quantity == 0:

                continue

            baseline = baseline_staff.get(role)

            if baseline is None:

                raise InvalidResourceDataError(
                    f"Missing baseline staff forecast for role: {role}."
                )

            if included and quantity > baseline.required_staff:

                raise InvalidResourceDataError(
                    f"Included emergency staff requirements exceed "
                    f"baseline forecast demand for role: {role}."
                )

        return (
            validated,
            readiness,
            resolved.validated_copy(),
        )
