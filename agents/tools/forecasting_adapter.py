"""Validated forecasting adapter for HospitalAgent."""

from datetime import timedelta

from pydantic import ValidationError

from agents.core.enums import DataSource

from agents.core.exceptions import (
    AgentError,
    InvalidForecastError,
    InvalidResourceDataError,
    ProviderUnavailableError,
    StaleResourceDataError,
)

from agents.core.forecast_models import (
    BedForecastRequest,
    BedForecastResult,
    BedDemandAssessment,
)

from agents.core.models import (
    BedCapacitySnapshot,
    utc_now,
)

from agents.tools.interfaces import (
    ForecastProvider,
)


class ForecastingAdapter:
    """Validate forecasts against resource evidence."""

    def __init__(
        self,
        provider: ForecastProvider,
    ):

        self.provider = provider

    def get_bed_forecast(
        self,
        snapshot: BedCapacitySnapshot,
        forecast_hours: int,
    ) -> BedForecastResult:

        try:
            snapshot = (
                BedCapacitySnapshot.model_validate(
                    snapshot.model_dump()
                )
            )

        except (ValidationError, AttributeError) as exc:
            raise InvalidResourceDataError(
                "Invalid resource snapshot."
            ) from exc

        if snapshot.data_source not in (
            DataSource.SYNTHETIC_MOCK,
            DataSource.BACKEND,
        ):
            raise InvalidResourceDataError(
                "Unsupported resource snapshot source."
            )

        if snapshot.captured_at > utc_now():
            raise InvalidResourceDataError(
                "Resource snapshot is future dated."
            )

        try:
            request = BedForecastRequest(
                snapshot_id=snapshot.snapshot_id,
                department_code=snapshot.department_code,
                forecast_hours=forecast_hours,
            )

        except ValidationError as exc:
            raise InvalidForecastError(
                "Invalid forecasting request."
            ) from exc

        try:
            raw_result = (
                self.provider.predict_bed_demand(
                    request
                )
            )

            provider_source = (
                self.provider.data_source
            )

        except AgentError:
            raise

        except Exception as exc:
            raise ProviderUnavailableError(
                "Unable to retrieve bed demand forecast."
            ) from exc

        try:
            forecast = (
                BedForecastResult.model_validate(
                    raw_result
                )
            )

            source = DataSource(provider_source)

        except (ValidationError, ValueError, TypeError) as exc:
            raise InvalidForecastError(
                "Forecast failed schema validation."
            ) from exc

        if forecast.department_code != (
            snapshot.department_code
        ):
            raise InvalidForecastError(
                "Forecast department mismatch."
            )

        if forecast.snapshot_id != (
            snapshot.snapshot_id
        ):
            raise InvalidForecastError(
                "Forecast snapshot reference mismatch."
            )

        if forecast.forecast_hours != forecast_hours:
            raise InvalidForecastError(
                "Forecast horizon mismatch."
            )

        if forecast.data_source != source:
            raise InvalidForecastError(
                "Forecast source mismatch."
            )

        if forecast.generated_at < snapshot.captured_at:
            raise StaleResourceDataError(
                "Forecast predates the resource snapshot."
            )

        if forecast.generated_at > (
            utc_now() + timedelta(seconds=5)
        ):
            raise InvalidForecastError(
                "Forecast timestamp is in the future."
            )

        return forecast

    def assess_bed_demand(
        self,
        snapshot: BedCapacitySnapshot,
        forecast_hours: int,
    ) -> BedDemandAssessment:

        # Work from one validated copy of the snapshot.
        try:
            snapshot = (
                BedCapacitySnapshot.model_validate(
                    snapshot.model_dump()
                )
            )

        except (ValidationError, AttributeError) as exc:
            raise InvalidResourceDataError(
                "Invalid resource snapshot."
            ) from exc

        forecast = self.get_bed_forecast(
            snapshot,
            forecast_hours,
        )

        shortage = max(
            0,
            forecast.predicted_additional_demand
            - snapshot.available_beds,
        )

        return BedDemandAssessment(
            snapshot_id=snapshot.snapshot_id,

            forecast_id=forecast.forecast_id,

            department_code=snapshot.department_code,

            forecast_hours=forecast.forecast_hours,

            available_beds=snapshot.available_beds,

            predicted_additional_demand=(
                forecast.predicted_additional_demand
            ),

            projected_shortage=shortage,

            resource_data_source=snapshot.data_source,

            forecast_data_source=forecast.data_source,
            forecast_generated_at=forecast.generated_at,

            assumptions=forecast.assumptions,
        )
