"""Fixed synthetic forecast scenarios.

These fixtures are not trained ML predictions.
Member 2 owns the actual forecasting implementation.
"""

from agents.core.enums import DataSource

from agents.core.exceptions import (
    InvalidForecastError,
)

from agents.core.forecast_models import (
    BedForecastRequest,
    BedForecastResult,
)
from agents.core.models import utc_now


FORECAST_FIXTURES = {
    "ICU": {6: 3, 12: 4, 24: 6},
    "ER": {6: 4, 12: 6, 24: 10},
    "MED": {6: 1, 12: 3, 24: 5},
    "SURG": {6: 1, 12: 2, 24: 3},
    "PED": {6: 0, 12: 1, 24: 2},
}


class MockForecastProvider:
    """Return predefined synthetic forecast evidence."""

    @property
    def data_source(self) -> DataSource:

        return DataSource.SYNTHETIC_MOCK

    def predict_bed_demand(
        self,
        request: BedForecastRequest,
    ) -> dict:

        department = request.department_code
        hours = request.forecast_hours

        if department not in FORECAST_FIXTURES:
            raise InvalidForecastError(
                "No synthetic forecast for department."
            )

        department_forecasts = (
            FORECAST_FIXTURES[department]
        )

        if hours not in department_forecasts:
            raise InvalidForecastError(
                "Synthetic forecasts support "
                "6, 12 and 24 hour horizons only."
            )

        result = BedForecastResult(
            generated_at=utc_now(),
            snapshot_id=request.snapshot_id,

            department_code=department,

            forecast_hours=hours,

            predicted_additional_demand=(
                department_forecasts[hours]
            ),

            assumed_departures=0,

            data_source=self.data_source,

            assumptions=[
                "Fixed synthetic forecast scenario.",
                "No departures during forecast window.",
                "No capacity changes during forecast window.",
                "Not a trained ML prediction.",
            ],
        )

        return result.model_dump(mode="json")
