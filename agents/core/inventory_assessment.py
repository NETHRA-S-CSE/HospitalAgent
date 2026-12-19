"""Deterministic replenishment review. Counts never combine SKU quantities."""

from enum import StrEnum
from typing import Literal

from pydantic import StrictBool

from agents.core.inventory_forecast_models import InventoryForecast
from agents.core.inventory_models import (
    InventoryItem, InventoryModel, InventorySnapshot, Quantity, Reference, Unit,
)


class StockCondition(StrEnum):
    ZERO = "zero_stock"
    BELOW = "below_threshold"
    AT = "at_threshold"
    ABOVE = "above_threshold"
    UNKNOWN = "unknown"


def stock_condition(item: InventoryItem | None) -> StockCondition:
    if item is None:
        return StockCondition.UNKNOWN
    if item.quantity == 0:  # Includes a zero threshold and zero deficit.
        return StockCondition.ZERO
    if item.quantity < item.reorder_threshold:
        return StockCondition.BELOW
    if item.quantity == item.reorder_threshold:
        return StockCondition.AT
    return StockCondition.ABOVE


class InventoryAssessment(InventoryModel):
    sku: Reference
    unit: Unit
    quantity: Quantity
    reorder_threshold: Quantity
    condition: StockCondition
    replenishment_alert: StrictBool
    threshold_deficit: Quantity
    forecast_id: Reference | None
    predicted_consumption: Quantity | None
    projected_shortage: Quantity | None
    expiry_status: Literal["unknown"]


def assess_current_stock(snapshot: InventorySnapshot) -> tuple[InventoryAssessment, ...]:
    return tuple(
        InventoryAssessment(
            sku=item.sku, unit=item.unit, quantity=item.quantity,
            reorder_threshold=item.reorder_threshold, condition=stock_condition(item),
            replenishment_alert=item.quantity <= item.reorder_threshold,
            threshold_deficit=max(0, item.reorder_threshold - item.quantity),
            forecast_id=None, predicted_consumption=None, projected_shortage=None,
            expiry_status="unknown",
        )
        for item in snapshot.items
    )


def assess_projected_demand(
    current: tuple[InventoryAssessment, ...], forecasts: tuple[InventoryForecast, ...]
) -> tuple[InventoryAssessment, ...]:
    """Join already validated evidence by SKU, independent of provider ordering."""
    by_sku = {f.sku: f for f in forecasts}
    assessments = []
    for row in current:
        forecast = by_sku.get(row.sku)
        if forecast is not None:
            row = row.model_copy(update={
                "forecast_id": forecast.forecast_id,
                "predicted_consumption": forecast.predicted_consumption,
                "projected_shortage": max(0, forecast.predicted_consumption - row.quantity),
            })
        assessments.append(row)
    return tuple(assessments)


class InventorySummary(InventoryModel):
    """Affected is the distinct union of current alerts and projected shortages.

    Totals requiring forecasts stay null without full nonempty coverage.
    """

    scope: Literal["hospital_wide"]
    observed_sku_count: Quantity | None
    current_alert_sku_count: Quantity | None
    forecasted_sku_count: Quantity
    projected_shortage_sku_count: Quantity | None
    affected_sku_count: Quantity | None
    expiry_assessment_available: StrictBool

    @property
    def complete(self) -> bool:
        return self.affected_sku_count is not None


def summarize(
    snapshot: InventorySnapshot | None, rows: tuple[InventoryAssessment, ...]
) -> InventorySummary:
    current = {r.sku for r in rows if r.replenishment_alert}
    projected = {r.sku for r in rows if r.projected_shortage}
    coverage = sum(r.projected_shortage is not None for r in rows)
    complete = bool(rows) and coverage == len(rows)
    return InventorySummary(
        scope="hospital_wide", observed_sku_count=len(rows) if snapshot else None,
        current_alert_sku_count=len(current) if snapshot else None,
        forecasted_sku_count=coverage,
        projected_shortage_sku_count=len(projected) if complete else None,
        affected_sku_count=len(current | projected) if complete else None,
        expiry_assessment_available=False,
    )
