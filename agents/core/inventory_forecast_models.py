"""Evidence for cumulative hospital demand in each SKU's own integer units."""

from datetime import UTC, date, timedelta
from re import fullmatch
from typing import Literal

from pydantic import Field, field_validator, model_validator

from agents.core.enums import DataSource
from agents.core.inventory_models import (
    CATALOG, Days, InventoryContext, InventoryModel, InventorySnapshot, Quantity,
    Reference, Timestamp, Unit,
)


class HistoryProvenance(InventoryModel):
    """Provider attestations for days covered by BOTH histories, never fabricated rows."""

    consumption_ref: Reference
    occupancy_ref: Reference
    utc_days: tuple[date, ...] = Field(min_length=31)

    @field_validator("utc_days", mode="before")
    @classmethod
    def require_dates(cls, values):
        if not isinstance(values, (tuple, list)) or any(
            type(day) is not date and (
                not isinstance(day, str) or not fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", day)
            )
            for day in values
        ):
            raise ValueError("Expected UTC calendar dates.")
        return values

    @model_validator(mode="after")
    def consecutive(self):
        if any(b - a != timedelta(days=1) for a, b in zip(self.utc_days, self.utc_days[1:])):
            raise ValueError("Missing or unordered UTC inventory history.")
        return self


class InventoryForecast(InventoryModel):
    forecast_id: Reference
    snapshot_id: Reference
    sku: Reference
    unit: Unit
    forecast_days: Days
    predicted_consumption: Quantity
    data_source: Literal[DataSource.SYNTHETIC_MOCK, DataSource.INTELLIGENCE]
    generated_at: Timestamp
    assumptions: tuple[Reference, ...] = Field(min_length=1)
    history: HistoryProvenance | None = None

    @model_validator(mode="after")
    def check_history(self):
        if self.sku not in CATALOG or CATALOG[self.sku][2] != self.unit:
            raise ValueError("Unknown forecast SKU or unit.")
        if self.data_source == DataSource.INTELLIGENCE:
            if self.history is None:
                raise ValueError("Both caller-supplied histories are required.")
            lag = self.generated_at.astimezone(UTC).date() - self.history.utc_days[-1]
            if lag.days not in (0, 1):
                raise ValueError("Stale or future inventory history.")
        elif self.history is not None:
            raise ValueError("Mock predictions do not use history.")
        return self


def validate_forecasts(
    snapshot: InventorySnapshot, context: InventoryContext,
    forecasts: tuple[InventoryForecast, ...], as_of: Timestamp,
) -> None:
    """A valid subset can support individual assessments, never full coverage."""
    items = {i.sku: i for i in snapshot.items}
    seen = set()
    refs = {snapshot.snapshot_id}
    if len({f.data_source for f in forecasts}) > 1:
        raise ValueError("Mixed inventory forecast sources.")
    for forecast in forecasts:
        item = items.get(forecast.sku)
        if (
            item is None or forecast.sku in seen or forecast.forecast_id in refs
            or forecast.snapshot_id != snapshot.snapshot_id
            or forecast.unit != item.unit or forecast.forecast_days != context.forecast_days
            or not snapshot.captured_at <= forecast.generated_at <= as_of
        ):
            raise ValueError("Inventory forecast provenance mismatch.")
        seen.add(forecast.sku)
        refs.add(forecast.forecast_id)
