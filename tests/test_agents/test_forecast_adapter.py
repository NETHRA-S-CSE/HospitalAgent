"""Offline tests for forecasting adapters."""

from datetime import timedelta

import pytest

from pydantic import ValidationError

from agents.core.enums import DataSource

from agents.core.exceptions import (
    InvalidForecastError,
    InvalidResourceDataError,
    ProviderUnavailableError,
    StaleResourceDataError,
)

from agents.core.forecast_models import (
    BedForecastResult,
    BedDemandAssessment,
)

from agents.core.models import utc_now

from agents.tools.mock_provider import (
    MockResourceProvider,
)

from agents.tools.mock_forecast_provider import (
    MockForecastProvider,
)

from agents.tools.resource_adapter import (
    ResourceAdapter,
)

from agents.tools.forecasting_adapter import (
    ForecastingAdapter,
)


@pytest.fixture
def resource_adapter():

    return ResourceAdapter(
        MockResourceProvider()
    )


@pytest.fixture
def forecast_adapter():

    return ForecastingAdapter(
        MockForecastProvider()
    )


class ModifiedProvider(MockForecastProvider):

    def __init__(self, **changes):

        self.changes = changes

    def predict_bed_demand(self, request):

        result = super().predict_bed_demand(
            request
        )

        result.update(self.changes)

        return result


class FailingProvider:

    data_source = DataSource.INTELLIGENCE

    def predict_bed_demand(self, request):

        raise TimeoutError(
            "Synthetic forecasting timeout"
        )


@pytest.mark.parametrize(
    "department,hours,available,demand,shortage",
    [
        ("ICU", 6, 1, 3, 2),
        ("MED", 6, 2, 1, 0),
        ("ER", 12, 1, 6, 5),
        ("SURG", 6, 1, 1, 0),
        ("PED", 6, 1, 0, 0),
        ("ICU", 24, 1, 6, 5),
    ],
)
def test_forecast_scenarios(
    resource_adapter,
    forecast_adapter,
    department,
    hours,
    available,
    demand,
    shortage,
):

    snapshot = (
        resource_adapter.get_bed_snapshot(
            department
        )
    )

    assessment = (
        forecast_adapter.assess_bed_demand(
            snapshot,
            hours,
        )
    )

    assert assessment.available_beds == available

    assert (
        assessment.predicted_additional_demand
        == demand
    )

    assert assessment.projected_shortage == shortage

    assert assessment.optimization_required == (
        shortage > 0
    )


def test_snapshot_reference_preserved(
    resource_adapter,
    forecast_adapter,
):

    snapshot = resource_adapter.get_bed_snapshot(
        "ICU"
    )

    forecast = forecast_adapter.get_bed_forecast(
        snapshot,
        6,
    )

    assert forecast.snapshot_id == snapshot.snapshot_id


def test_forecast_sources_preserved(
    resource_adapter,
    forecast_adapter,
):

    snapshot = resource_adapter.get_bed_snapshot(
        "ICU"
    )

    assessment = forecast_adapter.assess_bed_demand(
        snapshot,
        6,
    )

    assert assessment.resource_data_source == (
        DataSource.SYNTHETIC_MOCK
    )

    assert assessment.forecast_data_source == (
        DataSource.SYNTHETIC_MOCK
    )


@pytest.mark.parametrize(
    "hours",
    [0, -1, 25, "6", True],
)
def test_invalid_forecast_hours(
    resource_adapter,
    forecast_adapter,
    hours,
):

    snapshot = resource_adapter.get_bed_snapshot(
        "ICU"
    )

    with pytest.raises(InvalidForecastError):

        forecast_adapter.get_bed_forecast(
            snapshot,
            hours,
        )


def test_unsupported_mock_horizon(
    resource_adapter,
    forecast_adapter,
):

    snapshot = resource_adapter.get_bed_snapshot(
        "ICU"
    )

    with pytest.raises(InvalidForecastError):

        forecast_adapter.get_bed_forecast(
            snapshot,
            8,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"department_code": "ER"},
        {"snapshot_id": "wrong-snapshot"},
        {"forecast_hours": 12},
        {"predicted_additional_demand": -1},
        {"predicted_additional_demand": "3"},
        {"data_source": "intelligence"},
        {"data_source": "backend"},
        {"assumed_departures": 1},
        {"assumptions": []},
        {"assumptions": ["   "]},
        {"unexpected_field": True},
    ],
)
def test_invalid_provider_responses(
    resource_adapter,
    changes,
):

    snapshot = resource_adapter.get_bed_snapshot(
        "ICU"
    )

    adapter = ForecastingAdapter(
        ModifiedProvider(**changes)
    )

    with pytest.raises(InvalidForecastError):

        adapter.get_bed_forecast(
            snapshot,
            6,
        )


def test_forecast_predates_snapshot(
    resource_adapter,
):

    snapshot = resource_adapter.get_bed_snapshot(
        "ICU"
    )

    adapter = ForecastingAdapter(
        ModifiedProvider(
            generated_at=(
                snapshot.captured_at
                - timedelta(minutes=10)
            )
        )
    )

    with pytest.raises(StaleResourceDataError):

        adapter.get_bed_forecast(
            snapshot,
            6,
        )


def test_future_forecast_timestamp(
    resource_adapter,
):

    snapshot = resource_adapter.get_bed_snapshot(
        "ICU"
    )

    adapter = ForecastingAdapter(
        ModifiedProvider(
            generated_at=(
                utc_now() + timedelta(hours=1)
            )
        )
    )

    with pytest.raises(InvalidForecastError):

        adapter.get_bed_forecast(
            snapshot,
            6,
        )


def test_future_resource_snapshot(
    resource_adapter,
    forecast_adapter,
):

    snapshot = resource_adapter.get_bed_snapshot(
        "ICU"
    )

    snapshot = snapshot.model_copy(
        update={
            "captured_at": (
                utc_now() + timedelta(hours=1)
            )
        }
    )

    with pytest.raises(InvalidResourceDataError):

        forecast_adapter.get_bed_forecast(
            snapshot,
            6,
        )


def test_provider_timeout(
    resource_adapter,
):

    snapshot = resource_adapter.get_bed_snapshot(
        "ICU"
    )

    adapter = ForecastingAdapter(
        FailingProvider()
    )

    with pytest.raises(ProviderUnavailableError):

        adapter.get_bed_forecast(
            snapshot,
            6,
        )


def test_inconsistent_snapshot_rejected(
    resource_adapter,
    forecast_adapter,
):

    snapshot = resource_adapter.get_bed_snapshot(
        "ICU"
    )

    invalid_snapshot = snapshot.model_copy(
        update={"available_beds": 99}
    )

    with pytest.raises(InvalidResourceDataError):

        forecast_adapter.get_bed_forecast(
            invalid_snapshot,
            6,
        )


def test_inconsistent_assessment_rejected(
    resource_adapter,
    forecast_adapter,
):

    snapshot = resource_adapter.get_bed_snapshot(
        "ICU"
    )

    assessment = forecast_adapter.assess_bed_demand(
        snapshot,
        6,
    )

    data = assessment.model_dump()

    data["projected_shortage"] = 0

    with pytest.raises(ValidationError):

        BedDemandAssessment.model_validate(data)


def test_forecast_ids_unique(
    resource_adapter,
    forecast_adapter,
):

    snapshot = resource_adapter.get_bed_snapshot(
        "ICU"
    )

    first = forecast_adapter.get_bed_forecast(
        snapshot,
        6,
    )

    second = forecast_adapter.get_bed_forecast(
        snapshot,
        6,
    )

    assert first.forecast_id != second.forecast_id


def test_forecast_assumptions_preserved(
    resource_adapter,
    forecast_adapter,
):

    snapshot = resource_adapter.get_bed_snapshot(
        "ICU"
    )

    assessment = forecast_adapter.assess_bed_demand(
        snapshot,
        6,
    )

    assert (
        "Not a trained ML prediction."
        in assessment.assumptions
    )


def test_reserved_beds_not_counted_as_available(
    resource_adapter,
    forecast_adapter,
):

    snapshot = resource_adapter.get_bed_snapshot(
        "ER"
    )

    assessment = forecast_adapter.assess_bed_demand(
        snapshot,
        6,
    )

    assert snapshot.reserved_beds == 1

    assert assessment.available_beds == 1

    assert assessment.projected_shortage == 3
