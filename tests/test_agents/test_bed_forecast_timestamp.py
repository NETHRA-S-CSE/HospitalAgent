'''Regression tests for explicit bed forecast timestamps.'''

from datetime import (
    datetime,
    timedelta,
    timezone,
)

import pytest

from pydantic import ValidationError

from agents.core.enums import DataSource

from agents.core.exceptions import (
    InvalidForecastError,
    StaleResourceDataError,
)

from agents.core.forecast_models import (
    BedForecastRequest,
    BedForecastResult,
    BedDemandAssessment,
)

from agents.core.models import utc_now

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


MISSING = object()


INVALID_TIMESTAMPS = [
    pytest.param(MISSING, id="missing"),
    pytest.param(None, id="null"),
    pytest.param("", id="empty"),
    pytest.param("invalid-date", id="invalid"),
    pytest.param(
        datetime(2026, 1, 1, 12, 0),
        id="naive-datetime",
    ),
    pytest.param(
        "2026-01-01T12:00:00",
        id="naive-string",
    ),
]


@pytest.fixture
def request_data():

    return BedForecastRequest(
        snapshot_id="timestamp-regression-snapshot",
        department_code="ICU",
        forecast_hours=6,
    )


@pytest.fixture
def valid_payload(request_data):

    return MockForecastProvider().predict_bed_demand(
        request_data
    )


@pytest.fixture
def snapshot():

    return ResourceAdapter(
        MockResourceProvider()
    ).get_bed_snapshot("ICU")


def replace_timestamp(payload, value):

    result = dict(payload)

    if value is MISSING:

        result.pop("generated_at", None)

    else:

        result["generated_at"] = value

    return result


class TimestampOverrideProvider:

    data_source = DataSource.SYNTHETIC_MOCK

    def __init__(self, timestamp):

        self.timestamp = timestamp

        self.base_provider = MockForecastProvider()

    def predict_bed_demand(self, request):

        payload = (
            self.base_provider.predict_bed_demand(
                request
            )
        )

        return replace_timestamp(
            payload,
            self.timestamp,
        )


# =======================================
# Model boundary
# =======================================


def test_generated_at_is_required():

    field = BedForecastResult.model_fields[
        "generated_at"
    ]

    assert field.is_required()


def test_generated_at_has_no_default_factory():

    field = BedForecastResult.model_fields[
        "generated_at"
    ]

    assert field.default_factory is None


def test_assessment_timestamp_remains_optional():

    field = BedDemandAssessment.model_fields[
        "forecast_generated_at"
    ]

    assert not field.is_required()

    assert field.default is None

    assert field.default_factory is None


@pytest.mark.parametrize(
    "timestamp",
    INVALID_TIMESTAMPS,
)
def test_model_rejects_invalid_timestamp(
    valid_payload,
    timestamp,
):

    payload = replace_timestamp(
        valid_payload,
        timestamp,
    )

    with pytest.raises(ValidationError) as error:

        BedForecastResult.model_validate(
            payload
        )

    assert any(
        item["loc"] == ("generated_at",)
        for item in error.value.errors()
    )


def test_model_preserves_historical_timestamp(
    valid_payload,
):

    historical = datetime(
        2026,
        1,
        1,
        12,
        0,
        tzinfo=timezone.utc,
    )

    payload = replace_timestamp(
        valid_payload,
        historical,
    )

    forecast = BedForecastResult.model_validate(
        payload
    )

    assert forecast.generated_at == historical


def test_model_preserves_timezone_offset(
    valid_payload,
):

    offset = timedelta(
        hours=5,
        minutes=30,
    )

    timestamp = datetime(
        2026,
        1,
        1,
        12,
        0,
        tzinfo=timezone(offset),
    )

    forecast = BedForecastResult.model_validate(
        replace_timestamp(
            valid_payload,
            timestamp,
        )
    )

    assert forecast.generated_at == timestamp

    assert (
        forecast.generated_at.utcoffset()
        == offset
    )


def test_model_preserves_json_timestamp(
    valid_payload,
):

    original = BedForecastResult.model_validate(
        valid_payload
    )

    restored = (
        BedForecastResult.model_validate_json(
            original.model_dump_json()
        )
    )

    assert (
        restored.generated_at
        == original.generated_at
    )


def test_model_preserves_microsecond_precision(
    valid_payload,
):

    timestamp = datetime(
        2026,
        1,
        1,
        12,
        0,
        0,
        123456,
        tzinfo=timezone.utc,
    )

    forecast = BedForecastResult.model_validate(
        replace_timestamp(
            valid_payload,
            timestamp,
        )
    )

    assert (
        forecast.generated_at.microsecond
        == 123456
    )


# =======================================
# Provider boundary
# =======================================


@pytest.mark.parametrize(
    "department",
    ["ER", "MED", "ICU", "SURG", "PED"],
)
@pytest.mark.parametrize(
    "hours",
    [6, 12, 24],
)
def test_mock_provider_supplies_timestamp(
    department,
    hours,
):

    request = BedForecastRequest(
        snapshot_id="provider-timestamp-test",
        department_code=department,
        forecast_hours=hours,
    )

    provider = MockForecastProvider()

    before = utc_now()

    payload = provider.predict_bed_demand(
        request
    )

    after = utc_now()

    assert "generated_at" in payload

    forecast = BedForecastResult.model_validate(
        payload
    )

    assert (
        before <= forecast.generated_at <= after
    )

    assert (
        forecast.generated_at.utcoffset()
        == timedelta(0)
    )

    assert (
        forecast.snapshot_id
        == request.snapshot_id
    )

    assert (
        forecast.department_code
        == department
    )

    assert forecast.forecast_hours == hours


# =======================================
# Adapter boundary
# =======================================


@pytest.mark.parametrize(
    "timestamp",
    INVALID_TIMESTAMPS,
)
@pytest.mark.parametrize(
    "method",
    [
        "get_bed_forecast",
        "assess_bed_demand",
    ],
)
def test_adapter_rejects_invalid_timestamp(
    snapshot,
    timestamp,
    method,
):

    adapter = ForecastingAdapter(
        TimestampOverrideProvider(timestamp)
    )

    operation = getattr(
        adapter,
        method,
    )

    with pytest.raises(InvalidForecastError):

        operation(snapshot, 6)


def test_adapter_preserves_provider_timestamp(
    snapshot,
):

    timestamp = snapshot.captured_at

    adapter = ForecastingAdapter(
        TimestampOverrideProvider(timestamp)
    )

    forecast = adapter.get_bed_forecast(
        snapshot,
        6,
    )

    assert forecast.generated_at == timestamp


def test_assessment_preserves_provider_timestamp(
    snapshot,
):

    timestamp = snapshot.captured_at

    adapter = ForecastingAdapter(
        TimestampOverrideProvider(timestamp)
    )

    assessment = adapter.assess_bed_demand(
        snapshot,
        6,
    )

    assert (
        assessment.forecast_generated_at
        == timestamp
    )

    assert (
        assessment.snapshot_id
        == snapshot.snapshot_id
    )

    assert assessment.projected_shortage == 2


def test_adapter_rejects_timestamp_before_snapshot(
    snapshot,
):

    timestamp = (
        snapshot.captured_at
        - timedelta(microseconds=1)
    )

    adapter = ForecastingAdapter(
        TimestampOverrideProvider(timestamp)
    )

    with pytest.raises(StaleResourceDataError):

        adapter.get_bed_forecast(
            snapshot,
            6,
        )


def test_adapter_accepts_timestamp_equal_to_snapshot(
    snapshot,
):

    adapter = ForecastingAdapter(
        TimestampOverrideProvider(
            snapshot.captured_at
        )
    )

    forecast = adapter.get_bed_forecast(
        snapshot,
        6,
    )

    assert (
        forecast.generated_at
        == snapshot.captured_at
    )


def test_adapter_rejects_far_future_timestamp(
    snapshot,
):

    timestamp = (
        utc_now()
        + timedelta(minutes=10)
    )

    adapter = ForecastingAdapter(
        TimestampOverrideProvider(timestamp)
    )

    with pytest.raises(InvalidForecastError):

        adapter.get_bed_forecast(
            snapshot,
            6,
        )


def test_assessment_json_preserves_timestamp(
    snapshot,
):

    timestamp = snapshot.captured_at

    adapter = ForecastingAdapter(
        TimestampOverrideProvider(timestamp)
    )

    original = adapter.assess_bed_demand(
        snapshot,
        6,
    )

    restored = (
        BedDemandAssessment.model_validate_json(
            original.model_dump_json()
        )
    )

    assert (
        restored.forecast_generated_at
        == timestamp
    )


def test_timestamp_validation_preserves_snapshot(
    snapshot,
):

    original = snapshot.model_dump()

    adapter = ForecastingAdapter(
        TimestampOverrideProvider(
            snapshot.captured_at
        )
    )

    adapter.assess_bed_demand(
        snapshot,
        6,
    )

    assert snapshot.model_dump() == original


def test_invalid_timestamp_preserves_snapshot(
    snapshot,
):

    original = snapshot.model_dump()

    adapter = ForecastingAdapter(
        TimestampOverrideProvider(MISSING)
    )

    with pytest.raises(InvalidForecastError):

        adapter.assess_bed_demand(
            snapshot,
            6,
        )

    assert snapshot.model_dump() == original


def test_missing_timestamp_does_not_create_assessment(
    snapshot,
):

    adapter = ForecastingAdapter(
        TimestampOverrideProvider(MISSING)
    )

    with pytest.raises(InvalidForecastError) as error:

        adapter.assess_bed_demand(
            snapshot,
            6,
        )

    assert isinstance(
        error.value.__cause__,
        ValidationError,
    )

    assert any(
        item["loc"] == ("generated_at",)
        and item["type"] == "missing"
        for item in error.value.__cause__.errors()
    )
