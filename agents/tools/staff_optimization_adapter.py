"""Validated staff optimization integration adapter."""

from datetime import timedelta

from pydantic import ValidationError

from agents.core.enums import DataSource

from agents.core.exceptions import (
    AgentError,
    ProviderUnavailableError,
)

from agents.core.models import utc_now

from agents.core.staff_forecast_models import (
    StaffDemandAssessment,
)

from agents.core.staff_optimization_models import (
    StaffOptimizationRequest,
    StaffOptimizationResult,
)

from agents.tools.interfaces import (
    StaffOptimizationProvider,
)


class InvalidStaffOptimizationRequest(AgentError):
    """Invalid staffing optimization input."""

    error_code = "invalid_staff_optimization_request"


class InvalidStaffOptimizationResponse(AgentError):
    """Invalid staffing optimization provider response."""

    error_code = "invalid_staff_optimization_response"


class StaffOptimizationAdapter:
    """Validate hypothetical staffing optimization results."""

    def __init__(
        self,
        provider: StaffOptimizationProvider,
    ):

        self.provider = provider

    @staticmethod
    def validate_assessment(
        assessment: StaffDemandAssessment,
    ) -> StaffDemandAssessment:

        try:

            if isinstance(
                assessment,
                StaffDemandAssessment,
            ):

                assessment = assessment.model_dump()

            validated = (
                StaffDemandAssessment.model_validate(
                    assessment
                )
            )

        except (
            ValidationError,
            ValueError,
            TypeError,
        ) as exc:

            raise InvalidStaffOptimizationRequest(
                "Invalid staff demand assessment."
            ) from exc

        if not validated.optimization_required:

            raise InvalidStaffOptimizationRequest(
                "Staff optimization requires a positive shortage."
            )

        return validated

    @staticmethod
    def build_request(
        assessment: StaffDemandAssessment,
    ) -> StaffOptimizationRequest:

        try:

            return (
                StaffOptimizationRequest.from_assessment(
                    assessment
                )
            )

        except (
            ValidationError,
            ValueError,
            TypeError,
        ) as exc:

            raise InvalidStaffOptimizationRequest(
                "Unable to construct staff optimization request."
            ) from exc

    @staticmethod
    def validate_response(
        raw_result: dict,
        raw_source,
        request: StaffOptimizationRequest,
        requested_at,
    ) -> StaffOptimizationResult:

        if not isinstance(raw_result, dict):

            raise InvalidStaffOptimizationResponse(
                "Staff optimization response must be a dictionary."
            )

        try:

            source = DataSource(raw_source)

            result = StaffOptimizationResult.model_validate(
                raw_result
            )

        except (
            ValidationError,
            ValueError,
            TypeError,
        ) as exc:

            raise InvalidStaffOptimizationResponse(
                "Invalid staff optimization response schema."
            ) from exc

        if source not in (
            DataSource.SYNTHETIC_MOCK,
            DataSource.INTELLIGENCE,
        ):

            raise InvalidStaffOptimizationResponse(
                "Unsupported staff optimization source."
            )

        if result.data_source != source:

            raise InvalidStaffOptimizationResponse(
                "Staff optimization source mismatch."
            )

        reference_fields = (
            "assessment_id",
            "snapshot_id",
            "forecast_id",
            "department_code",
            "shift",
            "forecast_hours",
        )

        for field in reference_fields:

            if getattr(result, field) != getattr(request, field):

                raise InvalidStaffOptimizationResponse(
                    f"Staff optimization {field} mismatch."
                )

        if (
            result.total_requested_shortage
            != request.total_projected_shortage
        ):

            raise InvalidStaffOptimizationResponse(
                "Staff optimization total shortage mismatch."
            )

        requested_roles = {
            item.role: item.projected_shortage
            for item in request.role_shortages
        }

        returned_roles = {
            item.role: item.requested_shortage
            for item in result.role_coverage
        }

        if returned_roles != requested_roles:

            raise InvalidStaffOptimizationResponse(
                "Staff optimization role shortages mismatch."
            )

        if result.generated_at < requested_at:

            raise InvalidStaffOptimizationResponse(
                "Staff optimization response predates request."
            )

        if result.generated_at > (
            utc_now() + timedelta(seconds=5)
        ):

            raise InvalidStaffOptimizationResponse(
                "Staff optimization timestamp is in the future."
            )

        return result

    def optimize(
        self,
        assessment: StaffDemandAssessment,
    ) -> StaffOptimizationResult:

        assessment = self.validate_assessment(
            assessment
        )

        request = self.build_request(
            assessment
        )

        requested_at = utc_now()

        try:

            # Pass a separate copy so a provider cannot
            # modify the original validation reference.

            provider_request = (
                StaffOptimizationRequest.model_validate(
                    request.model_dump()
                )
            )

            raw_result = self.provider.optimize_staff(
                provider_request
            )

            raw_source = self.provider.data_source

        except AgentError:

            raise

        except Exception as exc:

            raise ProviderUnavailableError(
                "Unable to retrieve staff optimization result."
            ) from exc

        return self.validate_response(
            raw_result,
            raw_source,
            request,
            requested_at,
        )
