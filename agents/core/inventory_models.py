"""Provisional hospital-wide stock contracts. No batch or expiry evidence exists."""

from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Annotated, Literal

from pydantic import AwareDatetime, BeforeValidator, ConfigDict, Field, StrictInt, model_validator

from agents.core.enums import DataSource
from agents.core.models import InternalModel
from agents.core.validation import detached


# A provisional offline observation window, not an inventory service SLA.
MAX_AGE = timedelta(minutes=5)
Quantity = Annotated[int, Field(strict=True, ge=0)]
Reference = Annotated[str, Field(strict=True, min_length=1)]
Days = Annotated[Literal[1, 3, 7], BeforeValidator(
    lambda value: value if type(value) is int else None
)]
Unit = Literal["boxes", "units", "bags", "packs", "bottles", "tubes"]
Category = Literal[
    "ppe", "consumables", "iv_fluids", "surgical", "respiratory", "hygiene", "diagnostics"
]
# The eight SKUs supported by the current handover and seeded by Member 3.
CATALOG = MappingProxyType({
    "SUP-GLV-001": ("Nitrile Examination Gloves", "ppe", "boxes"),
    "SUP-MSK-002": ("N95 Respirator Masks", "ppe", "boxes"),
    "SUP-SYR-003": ("Sterile Syringes 10ml", "consumables", "units"),
    "SUP-IVF-004": ("IV Normal Saline 0.9% (500ml)", "iv_fluids", "bags"),
    "SUP-SUT-005": ("Absorbable Surgical Sutures", "surgical", "packs"),
    "SUP-OXY-006": ("Adult Oxygen Face Masks", "respiratory", "units"),
    "SUP-SAN-007": ("Alcohol Hand Sanitizer (500ml)", "hygiene", "bottles"),
    "SUP-BCT-008": ("Vacuum Blood Collection Tubes", "diagnostics", "tubes"),
})


def _require_timestamp(value):
    if isinstance(value, datetime) or (isinstance(value, str) and "T" in value):
        return value
    raise ValueError("Expected an aware datetime or ISO timestamp.")


Timestamp = Annotated[AwareDatetime, BeforeValidator(_require_timestamp)]


class InventoryModel(InternalModel):
    model_config = ConfigDict(frozen=True, revalidate_instances="always", hide_input_in_errors=True)

    @model_validator(mode="before")
    @classmethod
    def recheck(cls, data):
        return detached(data)


class InventoryContext(InventoryModel):
    forecast_days: Days


class InventoryItem(InventoryModel):
    id: StrictInt = Field(gt=0)
    sku: Reference = Field(max_length=64)
    name: Reference = Field(max_length=160)
    category: Category
    quantity: Quantity
    reorder_threshold: Quantity
    unit: Unit
    updated_at: Timestamp

    @model_validator(mode="after")
    def check_catalog(self):
        if self.sku not in CATALOG or CATALOG[self.sku][1:] != (self.category, self.unit):
            raise ValueError("Unknown inventory SKU or inconsistent category/unit.")
        return self


class InventorySnapshot(InventoryModel):
    snapshot_id: Reference
    scope: Literal["hospital_wide"]
    items: tuple[InventoryItem, ...]
    captured_at: Timestamp
    data_source: Literal[DataSource.SYNTHETIC_MOCK, DataSource.BACKEND]
    synthetic_only: Literal[True]

    @model_validator(mode="after")
    def check_records(self):
        if (len({i.sku for i in self.items}) != len(self.items)
                or len({i.id for i in self.items}) != len(self.items)):
            raise ValueError("Duplicate inventory identity.")
        if any(i.updated_at > self.captured_at for i in self.items):
            raise ValueError("Inventory record postdates capture.")
        return self

    def fresh_at(self, at: datetime) -> bool:
        return timedelta(0) <= at - self.captured_at <= MAX_AGE and all(
            at - item.updated_at <= MAX_AGE for item in self.items
        )
