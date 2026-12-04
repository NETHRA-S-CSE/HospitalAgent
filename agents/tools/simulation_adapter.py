"""Validated hypothetical simulation adapter."""

from pydantic import ValidationError

from agents.core.enums import DataSource

from agents.core.exceptions import (
    AgentError,
    ProviderUnavailableError,
)

from agents.core.forecast_models import (
    BedDemandAssessment,
)

from agents.core.planning_models import (
    OptimizationResult,
    SimulationRequest,
    SimulationResult,
)

from agents.tools.interfaces import (
    SimulationProvider,
)


class InvalidSimulationResponse(ValueError):
    """Invalid simulation request or response."""


class SimulationAdapter:

    def __init__(
        self,
        provider: SimulationProvider,
    ):

        self.provider = provider

    def simulate(
        self,
        assessment: BedDemandAssessment,
        optimization: OptimizationResult,
    ) -> SimulationResult:

        try:
            assessment = (
                BedDemandAssessment.model_validate(
                    assessment.model_dump()
                )
            )

            optimization = (
                OptimizationResult.model_validate(
                    optimization.model_dump()
                )
            )

        except (ValidationError, AttributeError) as exc:

            raise InvalidSimulationResponse(
                "Invalid simulation input."
            ) from exc

        if optimization.status != "feasible":

            raise InvalidSimulationResponse(
                "Simulation requires a feasible provider result."
            )

        expected = (
            assessment.assessment_id,
            assessment.snapshot_id,
            assessment.department_code,
            assessment.projected_shortage,
        )

        actual = (
            optimization.assessment_id,
            optimization.snapshot_id,
            optimization.department_code,
            optimization.requested_shortage,
        )

        if actual != expected:

            raise InvalidSimulationResponse(
                "Optimization does not match assessment."
            )

        request = SimulationRequest(
            optimization_id=optimization.optimization_id,
            assessment_id=assessment.assessment_id,
            snapshot_id=assessment.snapshot_id,
            department_code=assessment.department_code,
            forecast_hours=assessment.forecast_hours,
            baseline_shortage=assessment.projected_shortage,
        )

        try:
            raw_result = self.provider.simulate_bed_plan(
                request
            )

            provider_source = self.provider.data_source

        except AgentError:
            raise

        except Exception as exc:

            raise ProviderUnavailableError(
                "Simulation provider unavailable."
            ) from exc

        try:
            result = SimulationResult.model_validate(
                raw_result
            )

            source = DataSource(provider_source)

        except (ValidationError, ValueError, TypeError) as exc:

            raise InvalidSimulationResponse(
                "Simulation response failed validation."
            ) from exc

        expected = (
            request.optimization_id,
            request.assessment_id,
            request.snapshot_id,
            request.department_code,
            request.forecast_hours,
            request.baseline_shortage,
            source,
        )

        actual = (
            result.optimization_id,
            result.assessment_id,
            result.snapshot_id,
            result.department_code,
            result.forecast_hours,
            result.baseline_shortage,
            result.data_source,
        )

        if actual != expected:

            raise InvalidSimulationResponse(
                "Simulation evidence mismatch."
            )

        return result
