"""Validated optimization adapter."""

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
    OptimizationRequest,
    OptimizationResult,
)

from agents.tools.interfaces import (
    OptimizationProvider,
)


class InvalidOptimizationResponse(ValueError):
    """Invalid optimization request or response."""


class OptimizationAdapter:

    def __init__(
        self,
        provider: OptimizationProvider,
    ):

        self.provider = provider

    def optimize(
        self,
        assessment: BedDemandAssessment,
    ) -> OptimizationResult:

        try:
            assessment = (
                BedDemandAssessment.model_validate(
                    assessment.model_dump()
                )
            )

            request = OptimizationRequest(
                assessment_id=assessment.assessment_id,
                snapshot_id=assessment.snapshot_id,
                department_code=assessment.department_code,
                forecast_hours=assessment.forecast_hours,
                projected_shortage=assessment.projected_shortage,
            )

        except (ValidationError, AttributeError) as exc:

            raise InvalidOptimizationResponse(
                "Invalid assessment or no projected shortage."
            ) from exc

        try:
            raw_result = self.provider.optimize_beds(
                request
            )

            provider_source = self.provider.data_source

        except AgentError:
            raise

        except Exception as exc:

            raise ProviderUnavailableError(
                "Optimization provider unavailable."
            ) from exc

        try:
            result = OptimizationResult.model_validate(
                raw_result
            )

            source = DataSource(provider_source)

        except (ValidationError, ValueError, TypeError) as exc:

            raise InvalidOptimizationResponse(
                "Optimization response failed validation."
            ) from exc

        expected = (
            request.assessment_id,
            request.snapshot_id,
            request.department_code,
            request.projected_shortage,
            source,
        )

        actual = (
            result.assessment_id,
            result.snapshot_id,
            result.department_code,
            result.requested_shortage,
            result.data_source,
        )

        if actual != expected:

            raise InvalidOptimizationResponse(
                "Optimization evidence mismatch."
            )

        return result
