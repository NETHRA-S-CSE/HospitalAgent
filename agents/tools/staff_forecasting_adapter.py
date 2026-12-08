"""Validated staffing forecast integration adapter."""

from datetime import timedelta

from pydantic import ValidationError

from agents.core.enums import DataSource

from agents.core.exceptions import (
    AgentError,
    InvalidResourceDataError,
    InvalidForecastError,
    ProviderUnavailableError,
)

from agents.core.models import utc_now

from agents.core.staff_models import (
    StaffCapacitySnapshot,
)

from agents.core.staff_forecast_models import (
    StaffForecastRequest,
    StaffForecastResult,
    StaffRoleAssessment,
    StaffDemandAssessment,
)

from agents.tools.interfaces import (
    StaffForecastProvider,
)


class StaffForecastingAdapter:
    """Validate forecasts and calculate staffing gaps."""

    def __init__(
        self,
        provider: StaffForecastProvider,
    ):

        self.provider = provider

    @staticmethod
    def validate_snapshot(
        snapshot: StaffCapacitySnapshot,
    ) -> StaffCapacitySnapshot:

        try:

            if isinstance(
                snapshot,
                StaffCapacitySnapshot,
            ):

                snapshot = snapshot.model_dump()

            validated = (
                StaffCapacitySnapshot.model_validate(
                    snapshot
                )
            )

        except (ValidationError, TypeError) as exc:

            raise InvalidResourceDataError(
                "Invalid staff capacity snapshot."
            ) from exc

        if validated.data_source not in (
            DataSource.SYNTHETIC_MOCK,
            DataSource.BACKEND,
        ):

            raise InvalidResourceDataError(
                "Unsupported staff resource source."
            )

        if validated.captured_at > utc_now():

            raise InvalidResourceDataError(
                "Staff snapshot timestamp is in the future."
            )

        normalized_roles = [
            summary.role.strip().casefold()
            for summary in validated.role_summaries
        ]

        if len(normalized_roles) != len(
            set(normalized_roles)
        ):

            raise InvalidResourceDataError(
                "Duplicate normalized staff roles."
            )

        return validated

    def get_staff_forecast(
        self,
        snapshot: StaffCapacitySnapshot,
        forecast_hours: int,
    ) -> StaffForecastResult:

        snapshot = self.validate_snapshot(
            snapshot
        )

        try:

            request = StaffForecastRequest(
                snapshot_id=snapshot.snapshot_id,
                department_code=snapshot.department_code,
                shift=snapshot.shift,
                forecast_hours=forecast_hours,
            )

        except ValidationError as exc:

            raise InvalidForecastError(
                "Invalid staffing forecast request."
            ) from exc

        try:

            raw_result = (
                self.provider.predict_staff_demand(
                    request
                )
            )

            raw_source = self.provider.data_source

        except AgentError:

            raise

        except Exception as exc:

            raise ProviderUnavailableError(
                "Unable to retrieve staffing forecast."
            ) from exc

        try:

            source = DataSource(raw_source)

            result = StaffForecastResult.model_validate(
                raw_result
            )

        except (
            ValidationError,
            ValueError,
            TypeError,
        ) as exc:

            raise InvalidForecastError(
                "Invalid staffing forecast response."
            ) from exc

        if source not in (
            DataSource.SYNTHETIC_MOCK,
            DataSource.INTELLIGENCE,
        ):

            raise InvalidForecastError(
                "Unsupported staffing forecast source."
            )

        if result.data_source != source:

            raise InvalidForecastError(
                "Staff forecast source mismatch."
            )

        if result.snapshot_id != request.snapshot_id:

            raise InvalidForecastError(
                "Staff forecast snapshot mismatch."
            )

        if result.department_code != request.department_code:

            raise InvalidForecastError(
                "Staff forecast department mismatch."
            )

        if result.shift != request.shift:

            raise InvalidForecastError(
                "Staff forecast shift mismatch."
            )

        if result.forecast_hours != request.forecast_hours:

            raise InvalidForecastError(
                "Staff forecast horizon mismatch."
            )

        if result.generated_at < snapshot.captured_at:

            raise InvalidForecastError(
                "Staff forecast predates resource snapshot."
            )

        if result.generated_at > (
            utc_now() + timedelta(seconds=5)
        ):

            raise InvalidForecastError(
                "Staff forecast timestamp is in the future."
            )

        resource_roles = {
            summary.role.strip().casefold()
            for summary in snapshot.role_summaries
        }

        forecast_roles = {
            requirement.role
            for requirement in result.role_requirements
        }

        missing_roles = resource_roles - forecast_roles

        if missing_roles:

            raise InvalidForecastError(
                "Missing staffing requirements for roles: "
                + ", ".join(sorted(missing_roles))
            )

        return result

    @staticmethod
    def assess_roles(
        snapshot: StaffCapacitySnapshot,
        forecast: StaffForecastResult,
    ) -> list[StaffRoleAssessment]:

        summaries = {
            summary.role.strip().casefold(): summary
            for summary in snapshot.role_summaries
        }

        assessments = []

        for requirement in sorted(
            forecast.role_requirements,
            key=lambda item: item.role,
        ):

            summary = summaries.get(
                requirement.role
            )

            if summary is None:

                total_staff = 0
                available_staff = 0
                on_duty_staff = 0
                busy_staff = 0
                off_duty_staff = 0
                on_leave_staff = 0
                average_workload = None

            else:

                total_staff = summary.total_staff

                available_staff = (
                    summary.available_staff
                )

                on_duty_staff = (
                    summary.on_duty_staff
                )

                busy_staff = summary.busy_staff

                off_duty_staff = (
                    summary.off_duty_staff
                )

                on_leave_staff = (
                    summary.on_leave_staff
                )

                average_workload = (
                    summary.average_workload_score
                )

            coverage = (
                available_staff
                + on_duty_staff
                + busy_staff
            )

            shortage = max(
                0,
                requirement.required_staff
                - coverage,
            )

            assessments.append(
                StaffRoleAssessment(
                    role=requirement.role,
                    required_staff=(
                        requirement.required_staff
                    ),
                    total_staff=total_staff,
                    available_staff=available_staff,
                    on_duty_staff=on_duty_staff,
                    busy_staff=busy_staff,
                    off_duty_staff=off_duty_staff,
                    on_leave_staff=on_leave_staff,
                    assumed_coverage=coverage,
                    projected_shortage=shortage,
                    average_workload_score=(
                        average_workload
                    ),
                )
            )

        return assessments

    def assess_staff_demand(
        self,
        snapshot: StaffCapacitySnapshot,
        forecast_hours: int,
    ) -> StaffDemandAssessment:

        snapshot = self.validate_snapshot(
            snapshot
        )

        forecast = self.get_staff_forecast(
            snapshot,
            forecast_hours,
        )

        assessments = self.assess_roles(
            snapshot,
            forecast,
        )

        assumptions = list(
            dict.fromkeys([
                *forecast.assumptions,
                "Available, on-duty and busy staff count toward assumed coverage.",
                "Off-duty and on-leave staff are excluded from assumed coverage.",
                "Assumed coverage is not spare capacity.",
                "Shortages are calculated independently for each role.",
                "Workload scores are descriptive evidence only.",
                "No qualification or reassignment eligibility is established.",
                "No staff allocation or execution is performed.",
            ])
        )

        return StaffDemandAssessment(
            snapshot_id=snapshot.snapshot_id,
            forecast_id=forecast.forecast_id,
            department_code=snapshot.department_code,
            shift=snapshot.shift,
            forecast_hours=forecast.forecast_hours,
            role_assessments=assessments,
            total_required_staff=sum(
                role.required_staff
                for role in assessments
            ),
            total_assumed_coverage=sum(
                role.assumed_coverage
                for role in assessments
            ),
            total_projected_shortage=sum(
                role.projected_shortage
                for role in assessments
            ),
            resource_data_source=snapshot.data_source,
            forecast_data_source=forecast.data_source,
            forecast_generated_at=forecast.generated_at,
            assumptions=assumptions,
        )
