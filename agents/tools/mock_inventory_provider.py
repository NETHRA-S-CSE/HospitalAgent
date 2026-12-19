"""Synthetic Member 3 seed quantities and explicit example consumption, no training data."""

from types import MappingProxyType

from agents.core.enums import DataSource
from agents.core.inventory_forecast_models import InventoryForecast
from agents.core.inventory_models import CATALOG, InventoryItem, InventorySnapshot
from agents.core.models import new_id, utc_now


# SKU -> quantity, threshold, illustrative cumulative consumption at 1, 3 and 7 days.
FIXTURES = MappingProxyType({
    "SUP-GLV-001": (450, 150, (15, 45, 105)),
    "SUP-MSK-002": (40, 50, (5, 15, 35)),
    "SUP-SYR-003": (600, 200, (20, 60, 140)),
    "SUP-IVF-004": (18, 30, (2, 6, 14)),
    "SUP-SUT-005": (95, 40, (4, 12, 28)),
    "SUP-OXY-006": (25, 25, (3, 9, 21)),
    "SUP-SAN-007": (110, 35, (6, 18, 42)),
    "SUP-BCT-008": (320, 100, (10, 30, 70)),
})


class MockInventoryProvider:
    data_source = DataSource.SYNTHETIC_MOCK

    def get_snapshot(self) -> InventorySnapshot:
        now = utc_now()
        return InventorySnapshot(
            snapshot_id=new_id(), scope="hospital_wide", data_source=self.data_source,
            synthetic_only=True, captured_at=now,
            items=tuple(
                InventoryItem(
                    id=index, sku=sku, name=name, category=category, unit=unit,
                    quantity=FIXTURES[sku][0], reorder_threshold=FIXTURES[sku][1],
                    updated_at=now,
                )
                for index, (sku, (name, category, unit)) in enumerate(CATALOG.items(), 1)
            ),
        )


class MockInventoryForecastProvider:
    data_source = DataSource.SYNTHETIC_MOCK

    def forecast(self, snapshot: InventorySnapshot, forecast_days: int) -> list[InventoryForecast]:
        index = (1, 3, 7).index(forecast_days)
        return [
            InventoryForecast(
                forecast_id=new_id(), snapshot_id=snapshot.snapshot_id,
                sku=item.sku, unit=item.unit, forecast_days=forecast_days,
                predicted_consumption=FIXTURES[item.sku][2][index],
                data_source=self.data_source, generated_at=utc_now(),
                assumptions=("Predefined mock consumption. No incoming shipments.",),
            )
            for item in snapshot.items
        ]
