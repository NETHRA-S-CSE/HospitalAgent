"""Read-only validation of a possibly incomplete inventory forecast batch."""

from pydantic import ValidationError

from agents.core.enums import DataSource
from agents.core.exceptions import (
    InvalidForecastError, ProviderUnavailableError, StaleResourceDataError,
)
from agents.core.inventory_forecast_models import InventoryForecast, validate_forecasts
from agents.core.inventory_models import InventoryContext, InventorySnapshot
from agents.core.models import utc_now
from agents.tools.inventory_interfaces import InventoryForecastProvider


class InventoryForecastingAdapter:
    def __init__(self, provider: InventoryForecastProvider):
        self.provider = provider

    def forecast(
        self, snapshot: InventorySnapshot, context: InventoryContext
    ) -> tuple[InventoryForecast, ...]:
        snapshot = InventorySnapshot.model_validate(snapshot)
        context = InventoryContext.model_validate(context)
        if not snapshot.fresh_at(utc_now()):
            raise StaleResourceDataError("Stale forecast input.")
        source = self.provider.data_source
        if source not in (DataSource.SYNTHETIC_MOCK, DataSource.INTELLIGENCE):
            raise InvalidForecastError("Unsupported inventory forecast source.")
        try:
            raw = self.provider.forecast(snapshot.model_copy(deep=True), context.forecast_days)
        except ValidationError:
            raise InvalidForecastError("Malformed inventory forecasting evidence.") from None
        except (ConnectionError, TimeoutError, ProviderUnavailableError):
            raise ProviderUnavailableError("Inventory forecast is unavailable.") from None
        if raw is None:
            raise ProviderUnavailableError("Inventory forecast is unavailable.")
        if not isinstance(raw, list):
            raise InvalidForecastError("Expected a forecast list.")
        try:
            forecasts = tuple(InventoryForecast.model_validate(record) for record in raw)
            if any(f.data_source != source for f in forecasts):
                raise ValueError("Forecast source mismatch.")
            validate_forecasts(snapshot, context, forecasts, utc_now())
        except ValueError:
            raise InvalidForecastError("Invalid inventory forecast evidence.") from None
        if not snapshot.fresh_at(utc_now()):
            raise StaleResourceDataError("Stale inventory at forecast return.")
        return forecasts
