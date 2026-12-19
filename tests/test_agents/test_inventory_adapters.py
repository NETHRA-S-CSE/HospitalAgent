"""Raw dict and previously validated object boundaries for the two inventory ports."""

from datetime import UTC, timedelta
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from agents.core.enums import DataSource
from agents.core.exceptions import (
    InvalidForecastError, InvalidResourceDataError, ProviderUnavailableError, StaleResourceDataError,
)
from agents.core.inventory_forecast_models import InventoryForecast
from agents.core.inventory_models import InventoryContext, InventorySnapshot
from agents.core.models import utc_now
from agents.tools.inventory_forecasting_adapter import InventoryForecastingAdapter
from agents.tools.inventory_resource_adapter import InventoryResourceAdapter
from agents.tools.mock_inventory_provider import MockInventoryForecastProvider, MockInventoryProvider


@pytest.fixture
def snapshot():
    return InventoryResourceAdapter(MockInventoryProvider()).get_snapshot()


def read_snapshot(raw, source=DataSource.SYNTHETIC_MOCK):
    provider = Mock(data_source=source)
    provider.get_snapshot.return_value = raw
    return InventoryResourceAdapter(provider).get_snapshot()


def test_capture_scope_catalog_and_round_trip(snapshot):
    assert snapshot.scope == "hospital_wide"
    assert InventorySnapshot.model_validate_json(snapshot.model_dump_json()) == snapshot
    assert read_snapshot(snapshot.model_dump()) == snapshot
    assert [(i.sku, i.quantity, i.reorder_threshold, i.unit) for i in snapshot.items] == [
        ("SUP-GLV-001", 450, 150, "boxes"), ("SUP-MSK-002", 40, 50, "boxes"),
        ("SUP-SYR-003", 600, 200, "units"), ("SUP-IVF-004", 18, 30, "bags"),
        ("SUP-SUT-005", 95, 40, "packs"), ("SUP-OXY-006", 25, 25, "units"),
        ("SUP-SAN-007", 110, 35, "bottles"), ("SUP-BCT-008", 320, 100, "tubes"),
    ]
    assert not any("department" in key for i in snapshot.items for key in i.model_dump())


@pytest.mark.parametrize("change", [
    {"sku": ""}, {"sku": "FAKE"}, {"name": " "}, {"unit": "tubes"}, {"unit": ""},
    {"category": "pharmacy"}, {"category": "surgical"}, {"id": False}, {"id": 0},
    {"department_code": "ER"}, {"expiry_date": "2028-01-01"}, {"batch": "invented"},
    {"updated_at": "2026-12-01T12:00:00"}, {"updated_at": 1000000000},
    {"updated_at": utc_now() + timedelta(days=1)},
])
def test_invalid_item(snapshot, change):
    raw = snapshot.model_dump(mode="json")
    raw["items"][0].update(change)
    with pytest.raises(InvalidResourceDataError):
        read_snapshot(raw)


@pytest.mark.parametrize("field", ["quantity", "reorder_threshold"])
@pytest.mark.parametrize("bad", [-1, 1.5, 1.0, "50", True, False, float("inf"), float("nan"), None])
def test_no_coercion(snapshot, field, bad):
    object.__setattr__(snapshot.items[0], field, bad)
    with pytest.raises(InvalidResourceDataError):
        read_snapshot(snapshot)


@pytest.mark.parametrize("change", [
    {"snapshot_id": " "}, {"scope": "ICU"}, {"data_source": "backend"},
    {"data_source": "intelligence"}, {"synthetic_only": 1}, {"synthetic_only": False},
    {"captured_at": "2030-01-01T00:00:00"}, {"captured_at": utc_now() + timedelta(days=1)},
    {"items": None},
])
def test_invalid_snapshot(snapshot, change):
    with pytest.raises(InvalidResourceDataError):
        read_snapshot(snapshot.model_copy(update=change))


def test_empty_missing_and_duplicates(snapshot):
    assert read_snapshot(snapshot.model_copy(update={"items": ()})).items == ()
    with pytest.raises(ProviderUnavailableError):
        read_snapshot(None)
    raw = snapshot.model_dump()
    del raw["items"]
    with pytest.raises(InvalidResourceDataError):
        read_snapshot(raw)
    for change in ({"id": 2}, {"sku": "SUP-MSK-002"}):
        item = snapshot.items[0].model_copy(update=change)
        with pytest.raises(InvalidResourceDataError):
            read_snapshot(snapshot.model_copy(update={"items": (item, snapshot.items[1])}))


def test_stale_observation_and_stale_record(snapshot):
    old = utc_now() - timedelta(hours=1)
    for captured in (old, snapshot.captured_at):
        with pytest.raises(StaleResourceDataError):
            read_snapshot(snapshot.model_copy(update={
                "captured_at": captured,
                "items": [snapshot.items[0].model_copy(update={"updated_at": old})],
            }))


@pytest.mark.parametrize("days", [1, 3, 7])
def test_explicit_mock_horizons(snapshot, days):
    adapter = InventoryForecastingAdapter(MockInventoryForecastProvider())
    forecasts = adapter.forecast(snapshot, InventoryContext(forecast_days=days))
    assert len(forecasts) == len(snapshot.items)
    for item, forecast in zip(snapshot.items, forecasts, strict=True):
        assert forecast.snapshot_id == snapshot.snapshot_id
        assert forecast.forecast_days == days
        assert forecast.unit == item.unit and forecast.sku == item.sku
        assert forecast.data_source == "synthetic_mock" and forecast.history is None
        assert "mock" in forecast.assumptions[0]


@pytest.mark.parametrize("days", [None, "1", True, 1.0, 0, 2, 6, 8, 24, 72, 168])
def test_no_implicit_hour_conversion(days):
    with pytest.raises(ValidationError):
        InventoryContext(forecast_days=days)


@pytest.mark.parametrize("change", [
    {"forecast_id": ""}, {"snapshot_id": "other"}, {"unit": "units"},
    {"sku": "SUP-MSK-002"}, {"sku": "invented"}, {"forecast_days": 1},
    {"predicted_consumption": True}, {"predicted_consumption": "1"},
    {"predicted_consumption": 1.5}, {"predicted_consumption": -1},
    {"predicted_consumption": float("inf")}, {"predicted_consumption": float("nan")},
    {"generated_at": None}, {"generated_at": "2026-12-12T00:00:00"},
    {"generated_at": utc_now() - timedelta(days=1)},
    {"generated_at": utc_now() + timedelta(days=1)},
    {"data_source": "backend"}, {"data_source": "intelligence"}, {"assumptions": []},
])
def test_reject_wrong_or_unexpected_forecast(snapshot, change):
    snapshot = snapshot.model_copy(update={"items": snapshot.items[:1]})
    forecast = MockInventoryForecastProvider().forecast(snapshot, 3)[0]
    provider = Mock(data_source=DataSource.SYNTHETIC_MOCK)
    provider.forecast.return_value = [forecast.model_copy(update=change)]
    with pytest.raises(InvalidForecastError):
        InventoryForecastingAdapter(provider).forecast(snapshot, InventoryContext(forecast_days=3))


@pytest.mark.parametrize("case", ["duplicate_sku", "duplicate_id", "snapshot_id", "source", "shape"])
def test_batch_provenance(snapshot, case):
    forecasts = MockInventoryForecastProvider().forecast(snapshot, 3)
    provider = Mock(data_source=DataSource.SYNTHETIC_MOCK)
    if case == "duplicate_sku":
        forecasts.append(forecasts[0].model_copy(update={"forecast_id": "other"}))
    elif case == "duplicate_id":
        forecasts[1] = forecasts[1].model_copy(update={"forecast_id": forecasts[0].forecast_id})
    elif case == "snapshot_id":
        forecasts[0] = forecasts[0].model_copy(update={"forecast_id": snapshot.snapshot_id})
    elif case == "source":
        provider.data_source = DataSource.INTELLIGENCE
    provider.forecast.return_value = forecasts if case != "shape" else {}
    with pytest.raises(InvalidForecastError):
        InventoryForecastingAdapter(provider).forecast(snapshot, InventoryContext(forecast_days=3))


@pytest.mark.parametrize("case", ["missing", "short", "gap", "duplicate", "stale", "future", "no_occupancy", "unix", "valid"])
def test_intelligence_requires_both_histories_and_consecutive_utc_coverage(snapshot, case):
    # Date-only schema examples, never used as operational observations.
    raw = MockInventoryForecastProvider().forecast(snapshot, 3)[0].model_dump()
    raw["data_source"] = "intelligence"
    end = raw["generated_at"].astimezone(UTC).date()
    end += timedelta(days={"stale": -2, "future": 1}.get(case, 0))
    dates = [end - timedelta(days=i) for i in reversed(range(31))]
    if case == "short":
        dates.pop(0)
    if case == "gap":
        dates[0] -= timedelta(days=1)
    if case == "duplicate":
        dates[1] = dates[0]
    if case != "missing":
        raw["history"] = dict(consumption_ref="consumption", occupancy_ref="occupancy", utc_days=dates)
    if case == "unix":
        dates[0] = str(int(utc_now().replace(
            year=dates[0].year, month=dates[0].month, day=dates[0].day,
            hour=0, minute=0, second=0, microsecond=0,
        ).timestamp()))
    if case == "no_occupancy":
        del raw["history"]["occupancy_ref"]
    if case == "valid":
        model = InventoryForecast.model_validate(raw)
        assert InventoryForecast.model_validate_json(model.model_dump_json()) == model
    else:
        with pytest.raises(ValidationError):
            InventoryForecast.model_validate(raw)
