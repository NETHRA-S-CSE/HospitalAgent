"""Tests for synthetic staff forecasting integration."""

from datetime import timedelta

import pytest

from agents.core.enums import DataSource

from agents.core.exceptions import (
    InvalidForecastError,
    InvalidResourceDataError,
    ProviderUnavailableError,
)

from agents.core.models import utc_now

from agents.core.staff_forecast_models import (
    StaffForecastRequest,
    StaffDemandAssessment,
)

from agents.tools.mock_staff_provider import (
    MockStaffProvider,
)

from agents.tools.staff_resource_adapter import (
    StaffResourceAdapter,
)

from agents.tools.mock_staff_forecast_provider import (
    MockStaffForecastProvider,
)

from agents.tools.staff_forecasting_adapter import (
    StaffForecastingAdapter,
)


# --------------------------------------------------
# Test helpers
# --------------------------------------------------

def make_snapshot(
    department="ICU",
    shift="day",
):

    adapter = StaffResourceAdapter(
        MockStaffProvider()
    )

    return adapter.get_staff_snapshot(
        department,
        shift,
    )


def make_adapter():

    return StaffForecastingAdapter(
        MockStaffForecastProvider()
    )


def make_request(**overrides):

    data = {
        "snapshot_id": "snapshot-001",
        "department_code": "ICU",
        "shift": "day",
        "forecast_hours": 6,
    }

    data.update(overrides)

    return StaffForecastRequest.model_validate(
        data
    )


def get_role(assessment, role):

    return next(
        item
        for item in assessment.role_assessments
        if item.role == role
    )


class ControlledForecastProvider:
    """Modify mock responses for isolated testing."""

    def __init__(
        self,
        overrides=None,
        source=DataSource.SYNTHETIC_MOCK,
        transform=None,
    ):

        self.overrides = overrides or {}
        self.source = source
        self.transform = transform

    @property
    def data_source(self):

        return self.source

    def predict_staff_demand(self, request):

        result = (
            MockStaffForecastProvider()
            .predict_staff_demand(request)
        )

        result.update(self.overrides)

        if self.transform is not None:

            result = self.transform(result)

        return result


class FailingForecastProvider:

    @property
    def data_source(self):

        return DataSource.SYNTHETIC_MOCK

    def predict_staff_demand(self, request):

        raise RuntimeError(
            "Synthetic provider failure."
        )


class UnavailableForecastProvider:

    @property
    def data_source(self):

        return DataSource.SYNTHETIC_MOCK

    def predict_staff_demand(self, request):

        raise ProviderUnavailableError(
            "Forecast provider unavailable."
        )


# --------------------------------------------------
# Mock forecast provider tests
# --------------------------------------------------

def test_mock_provider_source():

    provider = MockStaffForecastProvider()

    assert (
        provider.data_source
        == DataSource.SYNTHETIC_MOCK
    )


@pytest.mark.parametrize(
    "department,expected",
    [
        ("ER", 6),
        ("ICU", 5),
        ("MED", 3),
        ("SURG", 2),
        ("PED", 2),
    ],
)
def test_mock_department_requirements(
    department,
    expected,
):

    provider = MockStaffForecastProvider()

    result = provider.predict_staff_demand(
        make_request(
            department_code=department
        )
    )

    assert sum(
        item["required_staff"]
        for item in result["role_requirements"]
    ) == expected


@pytest.mark.parametrize(
    "hours",
    [6, 12, 24],
)
def test_supported_horizons(hours):

    result = (
        MockStaffForecastProvider()
        .predict_staff_demand(
            make_request(
                forecast_hours=hours
            )
        )
    )

    assert result["forecast_hours"] == hours


@pytest.mark.parametrize(
    "hours",
    [1, 8, 18],
)
def test_unsupported_horizons(hours):

    with pytest.raises(InvalidForecastError):

        MockStaffForecastProvider().predict_staff_demand(
            make_request(
                forecast_hours=hours
            )
        )


def test_unknown_department():

    with pytest.raises(InvalidForecastError):

        MockStaffForecastProvider().predict_staff_demand(
            make_request(
                department_code="UNKNOWN"
            )
        )


def test_mock_explicit_zero_requirement():

    result = (
        MockStaffForecastProvider()
        .predict_staff_demand(make_request())
    )

    requirements = {
        item["role"]: item["required_staff"]
        for item in result["role_requirements"]
    }

    assert requirements == {
        "doctor": 2,
        "nurse": 3,
        "support": 0,
    }


def test_mock_returns_independent_responses():

    provider = MockStaffForecastProvider()

    first = provider.predict_staff_demand(
        make_request()
    )

    first["role_requirements"][0][
        "required_staff"
    ] = 999

    second = provider.predict_staff_demand(
        make_request()
    )

    assert (
        second["role_requirements"][0]["required_staff"]
        == 2
    )


# --------------------------------------------------
# Forecast adapter success tests
# --------------------------------------------------

def test_valid_forecast():

    snapshot = make_snapshot()

    result = make_adapter().get_staff_forecast(
        snapshot,
        6,
    )

    assert result.snapshot_id == snapshot.snapshot_id
    assert result.department_code == "ICU"
    assert result.shift == "day"
    assert result.forecast_hours == 6
    assert result.total_required_staff == 5


def test_forecast_timestamp_order():

    snapshot = make_snapshot()

    result = make_adapter().get_staff_forecast(
        snapshot,
        6,
    )

    assert (
        result.generated_at
        >= snapshot.captured_at
    )


@pytest.mark.parametrize(
    "department,shift,required,coverage,shortage",
    [
        ("ICU", "day", 5, 2, 3),
        ("ER", "day", 6, 3, 3),
        ("MED", "evening", 3, 1, 2),
        ("ICU", "night", 5, 0, 5),
        ("PED", "day", 2, 0, 2),
    ],
)
def test_verified_assessment_scenarios(
    department,
    shift,
    required,
    coverage,
    shortage,
):

    snapshot = make_snapshot(
        department,
        shift,
    )

    assessment = make_adapter().assess_staff_demand(
        snapshot,
        6,
    )

    assert assessment.total_required_staff == required
    assert assessment.total_assumed_coverage == coverage
    assert assessment.total_projected_shortage == shortage


def test_icu_role_shortages():

    assessment = make_adapter().assess_staff_demand(
        make_snapshot(),
        6,
    )

    assert get_role(
        assessment,
        "doctor",
    ).projected_shortage == 1

    assert get_role(
        assessment,
        "nurse",
    ).projected_shortage == 2

    assert get_role(
        assessment,
        "support",
    ).projected_shortage == 0


def test_workload_scores_preserved():

    assessment = make_adapter().assess_staff_demand(
        make_snapshot(),
        6,
    )

    assert get_role(
        assessment,
        "doctor",
    ).average_workload_score == 52.0

    assert get_role(
        assessment,
        "nurse",
    ).average_workload_score == 74.0


def test_busy_staff_assumed_coverage():

    assessment = make_adapter().assess_staff_demand(
        make_snapshot("ER", "day"),
        6,
    )

    nurse = get_role(
        assessment,
        "nurse",
    )

    assert nurse.busy_staff == 1
    assert nurse.available_staff == 0
    assert nurse.assumed_coverage == 1


def test_on_leave_staff_excluded():

    assessment = make_adapter().assess_staff_demand(
        make_snapshot("PED", "day"),
        6,
    )

    nurse = get_role(
        assessment,
        "nurse",
    )

    assert nurse.on_leave_staff == 1
    assert nurse.assumed_coverage == 0
    assert nurse.projected_shortage == 1


def test_missing_role_has_zero_coverage():

    assessment = make_adapter().assess_staff_demand(
        make_snapshot("MED", "evening"),
        6,
    )

    doctor = get_role(
        assessment,
        "doctor",
    )

    assert doctor.total_staff == 0
    assert doctor.assumed_coverage == 0
    assert doctor.projected_shortage == 1
    assert doctor.average_workload_score is None


def test_empty_shift_workload_unknown():

    assessment = make_adapter().assess_staff_demand(
        make_snapshot("ICU", "night"),
        6,
    )

    assert all(
        role.average_workload_score is None
        for role in assessment.role_assessments
    )


def test_no_shortage_scenario():

    provider = ControlledForecastProvider(
        overrides={
            "role_requirements": [
                {
                    "role": "doctor",
                    "required_staff": 1,
                },
                {
                    "role": "nurse",
                    "required_staff": 1,
                },
                {
                    "role": "support",
                    "required_staff": 0,
                },
            ]
        }
    )

    assessment = (
        StaffForecastingAdapter(provider)
        .assess_staff_demand(
            make_snapshot(),
            6,
        )
    )

    assert assessment.total_required_staff == 2
    assert assessment.total_assumed_coverage == 2
    assert assessment.total_projected_shortage == 0
    assert assessment.optimization_required is False


def test_role_surplus_cannot_cover_other_role():

    provider = ControlledForecastProvider(
        overrides={
            "role_requirements": [
                {
                    "role": "doctor",
                    "required_staff": 0,
                },
                {
                    "role": "nurse",
                    "required_staff": 2,
                },
                {
                    "role": "support",
                    "required_staff": 0,
                },
            ]
        }
    )

    assessment = (
        StaffForecastingAdapter(provider)
        .assess_staff_demand(
            make_snapshot(),
            6,
        )
    )

    assert assessment.total_required_staff == 2
    assert assessment.total_assumed_coverage == 2
    assert assessment.total_projected_shortage == 1
    assert assessment.optimization_required is True


def test_supported_horizon_does_not_multiply_headcount():

    snapshot = make_snapshot()

    adapter = make_adapter()

    first = adapter.assess_staff_demand(
        snapshot,
        6,
    )

    second = adapter.assess_staff_demand(
        snapshot,
        24,
    )

    assert first.total_required_staff == second.total_required_staff

    assert first.total_projected_shortage == second.total_projected_shortage


# --------------------------------------------------
# Reference and schema validation tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "field,value",
    [
        ("snapshot_id", "wrong-snapshot"),
        ("department_code", "ER"),
        ("shift", "night"),
        ("forecast_hours", 12),
    ],
)
def test_mismatched_forecast_reference(
    field,
    value,
):

    provider = ControlledForecastProvider(
        overrides={field: value}
    )

    with pytest.raises(InvalidForecastError):

        StaffForecastingAdapter(
            provider
        ).get_staff_forecast(
            make_snapshot(),
            6,
        )


@pytest.mark.parametrize(
    "hours",
    [0, -1, 25, True, "6", 6.5],
)
def test_invalid_adapter_request(hours):

    with pytest.raises(InvalidForecastError):

        make_adapter().get_staff_forecast(
            make_snapshot(),
            hours,
        )


def test_invalid_snapshot_schema():

    with pytest.raises(InvalidResourceDataError):

        make_adapter().get_staff_forecast(
            {},
            6,
        )


def test_future_snapshot_rejected():

    snapshot = make_snapshot().model_copy(
        update={
            "captured_at": (
                utc_now() + timedelta(hours=1)
            )
        }
    )

    with pytest.raises(InvalidResourceDataError):

        make_adapter().get_staff_forecast(
            snapshot,
            6,
        )


def test_missing_resource_role_requirement():

    provider = ControlledForecastProvider(
        overrides={
            "role_requirements": [
                {
                    "role": "doctor",
                    "required_staff": 2,
                }
            ]
        }
    )

    with pytest.raises(
        InvalidForecastError,
        match="Missing staffing requirements",
    ):

        StaffForecastingAdapter(
            provider
        ).get_staff_forecast(
            make_snapshot(),
            6,
        )


def test_duplicate_forecast_roles():

    provider = ControlledForecastProvider(
        overrides={
            "role_requirements": [
                {
                    "role": "doctor",
                    "required_staff": 2,
                },
                {
                    "role": "DOCTOR",
                    "required_staff": 3,
                },
            ]
        }
    )

    with pytest.raises(InvalidForecastError):

        StaffForecastingAdapter(
            provider
        ).get_staff_forecast(
            make_snapshot(),
            6,
        )


def test_negative_staff_requirement():

    provider = ControlledForecastProvider(
        overrides={
            "role_requirements": [
                {
                    "role": "doctor",
                    "required_staff": -1,
                }
            ]
        }
    )

    with pytest.raises(InvalidForecastError):

        StaffForecastingAdapter(
            provider
        ).get_staff_forecast(
            make_snapshot(),
            6,
        )


@pytest.mark.parametrize(
    "response",
    [None, [], {}, "invalid response"],
)
def test_malformed_provider_response(response):

    provider = ControlledForecastProvider(
        transform=lambda result: response
    )

    with pytest.raises(InvalidForecastError):

        StaffForecastingAdapter(
            provider
        ).get_staff_forecast(
            make_snapshot(),
            6,
        )


# --------------------------------------------------
# Provenance validation tests
# --------------------------------------------------

def test_forecast_source_mismatch():

    provider = ControlledForecastProvider(
        overrides={
            "data_source": "intelligence"
        }
    )

    with pytest.raises(InvalidForecastError):

        StaffForecastingAdapter(
            provider
        ).get_staff_forecast(
            make_snapshot(),
            6,
        )


def test_invalid_provider_source():

    provider = ControlledForecastProvider(
        source="unknown_source"
    )

    with pytest.raises(InvalidForecastError):

        StaffForecastingAdapter(
            provider
        ).get_staff_forecast(
            make_snapshot(),
            6,
        )


def test_backend_cannot_be_forecast_source():

    provider = ControlledForecastProvider(
        source=DataSource.BACKEND,
        overrides={
            "data_source": "backend"
        },
    )

    with pytest.raises(InvalidForecastError):

        StaffForecastingAdapter(
            provider
        ).get_staff_forecast(
            make_snapshot(),
            6,
        )


def test_controlled_intelligence_source_accepted():

    provider = ControlledForecastProvider(
        source=DataSource.INTELLIGENCE,
        overrides={
            "data_source": "intelligence"
        },
    )

    assessment = (
        StaffForecastingAdapter(provider)
        .assess_staff_demand(
            make_snapshot(),
            6,
        )
    )

    assert (
        assessment.forecast_data_source
        == DataSource.INTELLIGENCE
    )

    assert (
        assessment.resource_data_source
        == DataSource.SYNTHETIC_MOCK
    )


# --------------------------------------------------
# Timestamp validation tests
# --------------------------------------------------

def test_forecast_predates_snapshot():

    snapshot = make_snapshot()

    provider = ControlledForecastProvider(
        overrides={
            "generated_at": (
                snapshot.captured_at
                - timedelta(minutes=1)
            )
        }
    )

    with pytest.raises(
        InvalidForecastError,
        match="predates",
    ):

        StaffForecastingAdapter(
            provider
        ).get_staff_forecast(
            snapshot,
            6,
        )


def test_future_forecast_rejected():

    provider = ControlledForecastProvider(
        overrides={
            "generated_at": (
                utc_now() + timedelta(hours=1)
            )
        }
    )

    with pytest.raises(
        InvalidForecastError,
        match="future",
    ):

        StaffForecastingAdapter(
            provider
        ).get_staff_forecast(
            make_snapshot(),
            6,
        )


def test_missing_forecast_timestamp():

    def remove_timestamp(result):

        result.pop("generated_at")

        return result

    provider = ControlledForecastProvider(
        transform=remove_timestamp
    )

    with pytest.raises(InvalidForecastError):

        StaffForecastingAdapter(
            provider
        ).get_staff_forecast(
            make_snapshot(),
            6,
        )


def test_naive_forecast_timestamp():

    provider = ControlledForecastProvider(
        overrides={
            "generated_at": (
                utc_now().replace(tzinfo=None)
            )
        }
    )

    with pytest.raises(InvalidForecastError):

        StaffForecastingAdapter(
            provider
        ).get_staff_forecast(
            make_snapshot(),
            6,
        )


# --------------------------------------------------
# Failure handling tests
# --------------------------------------------------

def test_provider_failure_wrapped():

    adapter = StaffForecastingAdapter(
        FailingForecastProvider()
    )

    with pytest.raises(ProviderUnavailableError):

        adapter.get_staff_forecast(
            make_snapshot(),
            6,
        )


def test_existing_provider_error_preserved():

    adapter = StaffForecastingAdapter(
        UnavailableForecastProvider()
    )

    with pytest.raises(
        ProviderUnavailableError,
        match="Forecast provider unavailable",
    ):

        adapter.get_staff_forecast(
            make_snapshot(),
            6,
        )


# --------------------------------------------------
# Assessment integrity tests
# --------------------------------------------------

def test_assessment_snapshot_reference():

    snapshot = make_snapshot()

    assessment = make_adapter().assess_staff_demand(
        snapshot,
        6,
    )

    assert assessment.snapshot_id == snapshot.snapshot_id
    assert assessment.department_code == snapshot.department_code
    assert assessment.shift == snapshot.shift
    assert assessment.forecast_id


def test_assessment_preserves_synthetic_policy():

    assessment = make_adapter().assess_staff_demand(
        make_snapshot(),
        6,
    )

    assert assessment.synthetic_only is True

    assert (
        assessment.coverage_policy
        == "synthetic_assigned_coverage_v1"
    )

    assert (
        "Assumed coverage is not spare capacity."
        in assessment.assumptions
    )

    assert (
        "No staff allocation or execution is performed."
        in assessment.assumptions
    )


def test_assessment_roles_sorted():

    assessment = make_adapter().assess_staff_demand(
        make_snapshot(),
        6,
    )

    roles = [
        item.role
        for item in assessment.role_assessments
    ]

    assert roles == sorted(roles)


def test_assessment_json_roundtrip():

    assessment = make_adapter().assess_staff_demand(
        make_snapshot(),
        6,
    )

    restored = StaffDemandAssessment.model_validate_json(
        assessment.model_dump_json()
    )

    assert restored == assessment


def test_snapshot_not_modified():

    snapshot = make_snapshot()

    before = snapshot.model_dump_json()

    make_adapter().assess_staff_demand(
        snapshot,
        6,
    )

    assert snapshot.model_dump_json() == before


def test_independent_assessment_identifiers():

    snapshot = make_snapshot()

    adapter = make_adapter()

    first = adapter.assess_staff_demand(
        snapshot,
        6,
    )

    second = adapter.assess_staff_demand(
        snapshot,
        6,
    )

    assert first.assessment_id != second.assessment_id

    assert first.forecast_id != second.forecast_id

    assert first.snapshot_id == second.snapshot_id
