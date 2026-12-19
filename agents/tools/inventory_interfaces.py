"""Read-only internal ports. No orders, history synthesis or database operations."""

from typing import Protocol

from agents.core.enums import DataSource
from agents.core.inventory_forecast_models import InventoryForecast
from agents.core.inventory_models import InventorySnapshot


class InventoryResourceProvider(Protocol):
    data_source: DataSource

    def get_snapshot(self) -> InventorySnapshot | dict | None:
        ...


class InventoryForecastProvider(Protocol):
    data_source: DataSource

    def forecast(
        self, snapshot: InventorySnapshot, forecast_days: int
    ) -> list[InventoryForecast | dict] | None:
        ...
