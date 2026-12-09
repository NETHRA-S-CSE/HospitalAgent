'''Deterministic bed forecast timestamp boundary tests.'''

from datetime import (
    datetime,
    timedelta,
    timezone,
)

import pytest

from agents.core.enums import DataSource

from agents.core.exceptions import (
    InvalidForecastError,
    StaleResourceDataError,
)

from agents.tools.forecasting_adapter import (
    ForecastingAdapter,
)

from agents.tools.mock_forecast_provider import (
    MockForecastProvider,
)

from agents.tools.mock_provider import (
    MockResourceProvider,
)

from agents.tools.resource_adapter import (
    ResourceAdapter,
)


FIXED_NOW = datetime(
    2026,
    1,
    1,
    12,
    0,
    tzinfo=timezone.utc,
)


class FixedTimestampProvider:

    data_source = DataSource.SYNTHETIC_MOCK

    def __init__(self, generated_at):

        self.generated_at = generated_at

    def predict_bed_demand(self, request):

        payload = (
            MockForecastProvider()
            .predict_bed_demand(request)
        )

        payload["generated_at"] = (
            self.generated_at.isoformat()
        )

        return payload


@pytest.fixture
def fixed_snapshot(monkeypatch):

    snapshot = ResourceAdapter(
        MockResourceProvider()
    ).get_bed_snapshot("ICU")

    snapshot.captured_at = (
        FIXED_NOW - timedelta(seconds=10)
    )

    monkeypatch.setattr(
        "agents.tools.forecasting_adapter.utc_now",
        lambda: FIXED_NOW,
    )

    return snapshot


@pytest.mark.parametrize(
    "microseconds",
    [
        0,
        1,
        1_000_000,
        4_999_999,
        5_000_000,
    ],
)
@pytest.mark.parametrize(
    "method",
    [
        "get_bed_forecast",
        "assess_bed_demand",
    ],
)
def test_future_tolerance_acceptance(
    fixed_snapshot,
    microseconds,
    method,
):

    timestamp = FIXED_NOW + timedelta(
        microseconds=microseconds
    )

    adapter = ForecastingAdapter(
        FixedTimestampProvider(timestamp)
    )

    result = getattr(adapter, method)(
        fixed_snapshot,
        6,
    )

    if method == "get_bed_forecast":

        assert result.generated_at == timestamp

    else:

        assert (
            result.forecast_generated_at
            == timestamp
        )


@pytest.mark.parametrize(
    "microseconds",
    [
        5_000_001,
        6_000_000,
        60_000_000,
    ],
)
@pytest.mark.parametrize(
    "method",
    [
        "get_bed_forecast",
        "assess_bed_demand",
    ],
)
def test_future_tolerance_rejection(
    fixed_snapshot,
    microseconds,
    method,
):

    timestamp = FIXED_NOW + timedelta(
        microseconds=microseconds
    )

    adapter = ForecastingAdapter(
        FixedTimestampProvider(timestamp)
    )

    with pytest.raises(
        InvalidForecastError,
        match="future",
    ):

        getattr(adapter, method)(
            fixed_snapshot,
            6,
        )


@pytest.mark.parametrize(
    "microseconds",
    [0, 1],
)
def test_snapshot_chronology_acceptance(
    fixed_snapshot,
    microseconds,
):

    timestamp = (
        fixed_snapshot.captured_at
        + timedelta(microseconds=microseconds)
    )

    adapter = ForecastingAdapter(
        FixedTimestampProvider(timestamp)
    )

    result = adapter.get_bed_forecast(
        fixed_snapshot,
        6,
    )

    assert result.generated_at == timestamp


def test_snapshot_chronology_rejection(
    fixed_snapshot,
):

    timestamp = (
        fixed_snapshot.captured_at
        - timedelta(microseconds=1)
    )

    adapter = ForecastingAdapter(
        FixedTimestampProvider(timestamp)
    )

    with pytest.raises(StaleResourceDataError):

        adapter.get_bed_forecast(
            fixed_snapshot,
            6,
        )


def test_timezone_offset_boundary(
    fixed_snapshot,
):

    offset = timezone(
        timedelta(hours=5, minutes=30)
    )

    timestamp = (
        FIXED_NOW + timedelta(seconds=5)
    ).astimezone(offset)

    adapter = ForecastingAdapter(
        FixedTimestampProvider(timestamp)
    )

    forecast = adapter.get_bed_forecast(
        fixed_snapshot,
        6,
    )

    assert forecast.generated_at == timestamp

    assert (
        forecast.generated_at.utcoffset()
        == timedelta(hours=5, minutes=30)
    )


def test_boundary_validation_preserves_snapshot(
    fixed_snapshot,
):

    original = fixed_snapshot.model_dump()

    adapter = ForecastingAdapter(
        FixedTimestampProvider(FIXED_NOW)
    )

    adapter.assess_bed_demand(
        fixed_snapshot,
        6,
    )

    assert fixed_snapshot.model_dump() == original
