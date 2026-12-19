"""Check source, identity and freshness at the resource boundary."""

from pydantic import ValidationError

from agents.core.exceptions import (
    InvalidResourceDataError, ProviderUnavailableError, StaleResourceDataError,
)
from agents.core.inventory_models import InventorySnapshot
from agents.core.models import utc_now
from agents.tools.inventory_interfaces import InventoryResourceProvider


class InventoryResourceAdapter:
    def __init__(self, provider: InventoryResourceProvider):
        self.provider = provider

    def get_snapshot(self) -> InventorySnapshot:
        try:
            raw = self.provider.get_snapshot()
        except ValidationError:
            raise InvalidResourceDataError("Malformed inventory resource evidence.") from None
        except (ConnectionError, TimeoutError, ProviderUnavailableError):
            raise ProviderUnavailableError("Inventory is unavailable.") from None
        if raw is None:
            raise ProviderUnavailableError("Inventory is unavailable.")
        try:
            snapshot = InventorySnapshot.model_validate(raw)
        except ValueError:
            raise InvalidResourceDataError("Invalid inventory snapshot.") from None
        if snapshot.data_source != self.provider.data_source or snapshot.captured_at > utc_now():
            raise InvalidResourceDataError("Invalid inventory provenance.")
        if not snapshot.fresh_at(utc_now()):
            raise StaleResourceDataError("Stale inventory evidence.")
        return snapshot
