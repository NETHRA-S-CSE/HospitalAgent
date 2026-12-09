"""Deterministic emergency bed capacity assessment.

Internal Member 1 component.
Synthetic operational decision support only.

No resource allocation, clinical decisions, or execution.
"""

from agents.core.emergency_models import (
    EmergencyEvidence,
)

from agents.core.emergency_demand_models import (
    ResolvedEmergencyDemand,
)

from agents.core.emergency_capacity_models import (
    EmergencyBedAssessment,
)

from agents.core.exceptions import (
    InvalidResourceDataError,
)

from agents.tools.emergency_demand_validator import (
    EmergencyDemandValidator,
)


class EmergencyBedAssessor:
    """Calculate emergency bed shortages from validated evidence."""

    def __init__(self):

        self._validator = EmergencyDemandValidator()

    def assess(
        self,
        evidence: EmergencyEvidence,
    ) -> EmergencyBedAssessment:
        """Validate emergency evidence and calculate bed demand."""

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
    ) -> EmergencyBedAssessment:
        """Internal calculation for already validated inputs.

        This method is not an independent evidence validation
        boundary. Callers must use the demand validator first.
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

        expected_incremental = (
            requirements.required_beds
            if context.demand_scope == "additional_to_forecast"
            else 0
        )

        if (
            resolved.incremental_bed_demand
            != expected_incremental
        ):

            raise InvalidResourceDataError(
                "Resolved incremental bed demand mismatch."
            )

        result = evidence.bed_result

        if (
            result is None
            or result.snapshot is None
            or result.assessment is None
        ):

            raise InvalidResourceDataError(
                "Complete bed evidence is required."
            )

        snapshot = result.snapshot

        baseline = result.assessment

        if baseline.snapshot_id != snapshot.snapshot_id:

            raise InvalidResourceDataError(
                "Bed snapshot reference mismatch."
            )

        if baseline.available_beds != snapshot.available_beds:

            raise InvalidResourceDataError(
                "Baseline bed availability mismatch."
            )

        baseline_demand = (
            baseline.predicted_additional_demand
        )

        incremental_demand = (
            resolved.incremental_bed_demand
        )

        available_beds = snapshot.available_beds

        adjusted_demand = (
            baseline_demand
            + incremental_demand
        )

        baseline_shortage = max(
            0,
            baseline_demand - available_beds,
        )

        adjusted_shortage = max(
            0,
            adjusted_demand - available_beds,
        )

        if baseline_shortage != baseline.projected_shortage:

            raise InvalidResourceDataError(
                "Baseline bed shortage mismatch."
            )

        return EmergencyBedAssessment(
            snapshot_id=snapshot.snapshot_id,
            forecast_id=baseline.forecast_id,
            baseline_assessment_id=baseline.assessment_id,
            baseline_demand=baseline_demand,
            incremental_demand=incremental_demand,
            available_beds=available_beds,
            adjusted_demand=adjusted_demand,
            baseline_shortage=baseline_shortage,
            adjusted_shortage=adjusted_shortage,
        )
