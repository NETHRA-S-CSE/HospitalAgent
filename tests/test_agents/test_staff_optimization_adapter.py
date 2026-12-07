"""Automated tests for the staff optimization integration layer."""

from datetime import timedelta

import pytest

from agents.core.enums import DataSource

from agents.core.exceptions import (
    AgentError,
    ProviderUnavailableError,
)

from agents.core.models import utc_now

from agents.core.staff_optimization_models import (
    StaffOptimizationRequest,
    StaffOptimizationResult,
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

from agents.tools.mock_staff_optimization_provider import (
    MockStaffOptimizationProvider,
)

from agents.tools.staff_optimization_adapter import (
    StaffOptimizationAdapter,
    InvalidStaffOptimizationRequest,
    InvalidStaffOptimizationResponse,
)


# --------------------------------------------------
# Test fixtures
# --------------------------------------------------

@pytest.fixture
def assessment():

    resources = StaffResourceAdapter(
        MockStaffProvider()
    )

    snapshot = resources.get_staff_snapshot(
        "ICU",
        "day",
    )

    forecasts = StaffForecastingAdapter(
        MockStaffForecastProvider()
    )

    return forecasts.assess_staff_demand(
        snapshot,
        6,
    )


@pytest.fixture
def request_data(assessment):

    return StaffOptimizationRequest.from_assessment(
        assessment
    )


class ModifiedResponseProvider(
    MockStaffOptimizationProvider
):
    """Return deliberately modified provider responses."""

    def __init__(self, modifier):

        super().__init__(status="feasible")

        self.modifier = modifier

    def optimize_staff(self, request):

        result = super().optimize_staff(request)

        return self.modifier(result)


def replace_field(field, value):

    def modify(result):

        result[field] = value

        return result

    return modify


# --------------------------------------------------
# Mock provider tests
# --------------------------------------------------

def test_default_provider_status():

    provider = MockStaffOptimizationProvider()

    assert provider.status == "insufficient_data"


def test_mock_provider_source():

    provider = MockStaffOptimizationProvider()

    assert provider.data_source == DataSource.SYNTHETIC_MOCK


@pytest.mark.parametrize(
    "status",
    ["unknown", "", None, True],
)
def test_invalid_mock_scenario(status):

    with pytest.raises(ValueError):

        MockStaffOptimizationProvider(
            status=status
        )


@pytest.mark.parametrize(
    "status,covered,remaining",
    [
        ("feasible", 3, 0),
        ("infeasible", 0, 3),
        ("insufficient_data", 0, 3),
    ],
)
def test_mock_provider_outcomes(
    request_data,
    status,
    covered,
    remaining,
):

    provider = MockStaffOptimizationProvider(
        status=status
    )

    raw = provider.optimize_staff(
        request_data
    )

    result = StaffOptimizationResult.model_validate(
        raw
    )

    assert result.status == status

    assert result.total_requested_shortage == 3

    assert result.total_covered_shortage == covered

    assert result.total_remaining_shortage == remaining


def test_mock_provider_preserves_references(
    request_data,
):

    result = MockStaffOptimizationProvider().optimize_staff(
        request_data
    )

    for field in (
        "assessment_id",
        "snapshot_id",
        "forecast_id",
        "department_code",
        "shift",
        "forecast_hours",
    ):

        assert result[field] == getattr(
            request_data,
            field,
        )


def test_mock_provider_returns_fresh_results(
    request_data,
):

    provider = MockStaffOptimizationProvider(
        status="feasible"
    )

    first = provider.optimize_staff(
        request_data
    )

    second = provider.optimize_staff(
        request_data
    )

    assert first["optimization_id"] != second["optimization_id"]

    first["role_coverage"][0]["covered_shortage"] = 0

    assert second["role_coverage"][0]["covered_shortage"] > 0


def test_mock_provider_does_not_mutate_request(
    request_data,
):

    before = request_data.model_dump()

    MockStaffOptimizationProvider(
        status="feasible"
    ).optimize_staff(request_data)

    assert request_data.model_dump() == before


# --------------------------------------------------
# Valid adapter integration tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "status,covered,remaining",
    [
        ("feasible", 3, 0),
        ("infeasible", 0, 3),
        ("insufficient_data", 0, 3),
    ],
)
def test_adapter_valid_outcomes(
    assessment,
    status,
    covered,
    remaining,
):

    adapter = StaffOptimizationAdapter(
        MockStaffOptimizationProvider(status)
    )

    result = adapter.optimize(
        assessment
    )

    assert result.status == status

    assert result.total_requested_shortage == 3

    assert result.total_covered_shortage == covered

    assert result.total_remaining_shortage == remaining


def test_adapter_preserves_assessment_references(
    assessment,
):

    adapter = StaffOptimizationAdapter(
        MockStaffOptimizationProvider()
    )

    result = adapter.optimize(
        assessment
    )

    for field in (
        "assessment_id",
        "snapshot_id",
        "forecast_id",
        "department_code",
        "shift",
        "forecast_hours",
    ):

        assert getattr(result, field) == getattr(
            assessment,
            field,
        )


def test_adapter_role_specific_coverage(
    assessment,
):

    result = StaffOptimizationAdapter(
        MockStaffOptimizationProvider("feasible")
    ).optimize(assessment)

    coverage = {
        item.role: item.covered_shortage
        for item in result.role_coverage
    }

    assert coverage == {
        "doctor": 1,
        "nurse": 2,
    }


def test_adapter_safety_flags(
    assessment,
):

    result = StaffOptimizationAdapter(
        MockStaffOptimizationProvider("feasible")
    ).optimize(assessment)

    assert result.synthetic_only is True

    assert result.hypothetical is True

    assert result.executable is False

    assert result.execution_performed is False

    assert result.resource_change_requires_approval is True

    assert result.backend_revalidation_required is True


def test_adapter_does_not_mutate_assessment(
    assessment,
):

    before = assessment.model_dump()

    StaffOptimizationAdapter(
        MockStaffOptimizationProvider("feasible")
    ).optimize(assessment)

    assert assessment.model_dump() == before


def test_role_order_does_not_affect_validation(
    assessment,
):

    def modify(result):

        result["role_coverage"].reverse()

        return result

    adapter = StaffOptimizationAdapter(
        ModifiedResponseProvider(modify)
    )

    result = adapter.optimize(assessment)

    assert result.total_covered_shortage == 3


def test_result_json_roundtrip(assessment):

    result = StaffOptimizationAdapter(
        MockStaffOptimizationProvider("feasible")
    ).optimize(assessment)

    restored = StaffOptimizationResult.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


# --------------------------------------------------
# Invalid assessment tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "invalid_input",
    [None, [], {}, "invalid", 42],
)
def test_invalid_assessment_rejected(
    invalid_input,
):

    adapter = StaffOptimizationAdapter(
        MockStaffOptimizationProvider()
    )

    with pytest.raises(
        InvalidStaffOptimizationRequest
    ):

        adapter.optimize(invalid_input)


def test_invalid_assessment_totals(assessment):

    data = assessment.model_dump()

    data["total_projected_shortage"] = 99

    adapter = StaffOptimizationAdapter(
        MockStaffOptimizationProvider()
    )

    with pytest.raises(
        InvalidStaffOptimizationRequest
    ):

        adapter.optimize(data)


def test_mutated_assessment_rejected(
    assessment,
):

    shortage_index = next(
        index
        for index, role in enumerate(assessment.role_assessments)
        if role.projected_shortage > 0
    )

    assessment.role_assessments.pop(shortage_index)

    adapter = StaffOptimizationAdapter(
        MockStaffOptimizationProvider()
    )

    with pytest.raises(
        InvalidStaffOptimizationRequest
    ):

        adapter.optimize(assessment)


def test_no_shortage_does_not_call_provider():

    class ZeroRequirementProvider(
        MockStaffForecastProvider
    ):

        def predict_staff_demand(self, request):

            result = super().predict_staff_demand(
                request
            )

            for role in result["role_requirements"]:

                role["required_staff"] = 0

            return result

    class CountingProvider(
        MockStaffOptimizationProvider
    ):

        calls = 0

        def optimize_staff(self, request):

            self.calls += 1

            return super().optimize_staff(request)

    snapshot = StaffResourceAdapter(
        MockStaffProvider()
    ).get_staff_snapshot("ICU", "day")

    no_shortage = StaffForecastingAdapter(
        ZeroRequirementProvider()
    ).assess_staff_demand(snapshot, 6)

    provider = CountingProvider()

    adapter = StaffOptimizationAdapter(provider)

    assert no_shortage.total_projected_shortage == 0

    with pytest.raises(
        InvalidStaffOptimizationRequest,
        match="positive shortage",
    ):

        adapter.optimize(no_shortage)

    assert provider.calls == 0


# --------------------------------------------------
# Reference mismatch tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "field,value",
    [
        ("assessment_id", "incorrect-assessment"),
        ("snapshot_id", "incorrect-snapshot"),
        ("forecast_id", "incorrect-forecast"),
        ("department_code", "ER"),
        ("shift", "night"),
        ("forecast_hours", 12),
    ],
)
def test_reference_mismatch_rejected(
    assessment,
    field,
    value,
):

    provider = ModifiedResponseProvider(
        replace_field(field, value)
    )

    adapter = StaffOptimizationAdapter(
        provider
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse,
        match=field,
    ):

        adapter.optimize(assessment)


# --------------------------------------------------
# Role-specific mismatch tests
# --------------------------------------------------

def test_swapped_role_shortages_rejected(
    assessment,
):

    def modify(result):

        for role in result["role_coverage"]:

            count = (
                2 if role["role"] == "doctor" else 1
            )

            role["requested_shortage"] = count

            role["covered_shortage"] = count

        return result

    adapter = StaffOptimizationAdapter(
        ModifiedResponseProvider(modify)
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse,
        match="role shortages mismatch",
    ):

        adapter.optimize(assessment)


def test_unrequested_role_rejected(
    assessment,
):

    def modify(result):

        result["role_coverage"][0]["role"] = "support"

        return result

    adapter = StaffOptimizationAdapter(
        ModifiedResponseProvider(modify)
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse,
        match="role shortages mismatch",
    ):

        adapter.optimize(assessment)


def test_missing_role_rejected_even_when_total_matches(
    assessment,
):

    def modify(result):

        result["role_coverage"] = [
            {
                "role": "doctor",
                "requested_shortage": 3,
                "covered_shortage": 3,
            }
        ]

        return result

    adapter = StaffOptimizationAdapter(
        ModifiedResponseProvider(modify)
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse,
        match="role shortages mismatch",
    ):

        adapter.optimize(assessment)


def test_internally_valid_but_wrong_total(
    assessment,
):

    def modify(result):

        result["role_coverage"] = [
            {
                "role": "doctor",
                "requested_shortage": 2,
                "covered_shortage": 2,
            },
            {
                "role": "nurse",
                "requested_shortage": 2,
                "covered_shortage": 2,
            },
        ]

        result["total_requested_shortage"] = 4

        result["total_covered_shortage"] = 4

        return result

    adapter = StaffOptimizationAdapter(
        ModifiedResponseProvider(modify)
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse,
        match="total shortage mismatch",
    ):

        adapter.optimize(assessment)


# --------------------------------------------------
# Invalid response schema tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "response",
    [None, [], "invalid", 42, True],
)
def test_non_dictionary_response(
    assessment,
    response,
):

    adapter = StaffOptimizationAdapter(
        ModifiedResponseProvider(
            lambda result: response
        )
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse,
        match="dictionary",
    ):

        adapter.optimize(assessment)


@pytest.mark.parametrize(
    "field",
    [
        "assessment_id",
        "snapshot_id",
        "forecast_id",
        "role_coverage",
        "status",
        "generated_at",
        "data_source",
    ],
)
def test_missing_required_response_field(
    assessment,
    field,
):

    def modify(result):

        del result[field]

        return result

    adapter = StaffOptimizationAdapter(
        ModifiedResponseProvider(modify)
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse,
        match="schema",
    ):

        adapter.optimize(assessment)


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "unknown"),
        ("total_requested_shortage", 99),
        ("total_covered_shortage", 99),
        ("total_remaining_shortage", -1),
        ("constraints", []),
        ("explanation", ""),
        ("unexpected_field", "unexpected"),
    ],
)
def test_invalid_response_fields(
    assessment,
    field,
    value,
):

    adapter = StaffOptimizationAdapter(
        ModifiedResponseProvider(
            replace_field(field, value)
        )
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse
    ):

        adapter.optimize(assessment)


@pytest.mark.parametrize(
    "field,value",
    [
        ("synthetic_only", False),
        ("hypothetical", False),
        ("executable", True),
        ("execution_performed", True),
        ("resource_change_requires_approval", False),
        ("backend_revalidation_required", False),
    ],
)
def test_unsafe_provider_response_rejected(
    assessment,
    field,
    value,
):

    adapter = StaffOptimizationAdapter(
        ModifiedResponseProvider(
            replace_field(field, value)
        )
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse
    ):

        adapter.optimize(assessment)


# --------------------------------------------------
# Data source validation tests
# --------------------------------------------------

def test_provider_response_source_mismatch(
    assessment,
):

    adapter = StaffOptimizationAdapter(
        ModifiedResponseProvider(
            replace_field(
                "data_source",
                "intelligence",
            )
        )
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse,
        match="source mismatch",
    ):

        adapter.optimize(assessment)


def test_backend_result_source_rejected(
    assessment,
):

    adapter = StaffOptimizationAdapter(
        ModifiedResponseProvider(
            replace_field(
                "data_source",
                "backend",
            )
        )
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse
    ):

        adapter.optimize(assessment)


def test_invalid_provider_source(assessment):

    class InvalidSourceProvider(
        MockStaffOptimizationProvider
    ):

        @property
        def data_source(self):

            return "unknown"

        def optimize_staff(self, request):

            return MockStaffOptimizationProvider(
                "feasible"
            ).optimize_staff(request)

    adapter = StaffOptimizationAdapter(
        InvalidSourceProvider()
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse
    ):

        adapter.optimize(assessment)


def test_unsupported_backend_provider_source(
    assessment,
):

    class BackendSourceProvider(
        MockStaffOptimizationProvider
    ):

        @property
        def data_source(self):

            return DataSource.BACKEND

        def optimize_staff(self, request):

            return MockStaffOptimizationProvider(
                "feasible"
            ).optimize_staff(request)

    adapter = StaffOptimizationAdapter(
        BackendSourceProvider()
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse,
        match="Unsupported",
    ):

        adapter.optimize(assessment)


def test_intelligence_provider_contract(
    assessment,
):

    class IntelligenceContractProvider(
        MockStaffOptimizationProvider
    ):

        @property
        def data_source(self):

            return DataSource.INTELLIGENCE

    adapter = StaffOptimizationAdapter(
        IntelligenceContractProvider("feasible")
    )

    result = adapter.optimize(assessment)

    assert result.data_source == DataSource.INTELLIGENCE

    assert result.executable is False


# --------------------------------------------------
# Timestamp validation tests
# --------------------------------------------------

def test_response_predating_request_rejected(
    assessment,
):

    def modify(result):

        result["generated_at"] = (
            utc_now() - timedelta(minutes=1)
        ).isoformat()

        return result

    adapter = StaffOptimizationAdapter(
        ModifiedResponseProvider(modify)
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse,
        match="predates request",
    ):

        adapter.optimize(assessment)


def test_future_timestamp_rejected(
    assessment,
):

    def modify(result):

        result["generated_at"] = (
            utc_now() + timedelta(minutes=1)
        ).isoformat()

        return result

    adapter = StaffOptimizationAdapter(
        ModifiedResponseProvider(modify)
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse,
        match="future",
    ):

        adapter.optimize(assessment)


def test_small_clock_difference_allowed(
    assessment,
):

    def modify(result):

        result["generated_at"] = (
            utc_now() + timedelta(seconds=2)
        ).isoformat()

        return result

    adapter = StaffOptimizationAdapter(
        ModifiedResponseProvider(modify)
    )

    result = adapter.optimize(assessment)

    assert result.status == "feasible"


def test_timezone_missing_rejected(
    assessment,
):

    adapter = StaffOptimizationAdapter(
        ModifiedResponseProvider(
            replace_field(
                "generated_at",
                "2026-01-01T12:00:00",
            )
        )
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse
    ):

        adapter.optimize(assessment)


# --------------------------------------------------
# Provider failure handling
# --------------------------------------------------

@pytest.mark.parametrize(
    "exception_type",
    [
        RuntimeError,
        TimeoutError,
        ConnectionError,
    ],
)
def test_provider_failure_wrapped(
    assessment,
    exception_type,
):

    class FailingProvider(
        MockStaffOptimizationProvider
    ):

        def optimize_staff(self, request):

            raise exception_type(
                "Controlled provider failure."
            )

    adapter = StaffOptimizationAdapter(
        FailingProvider()
    )

    with pytest.raises(
        ProviderUnavailableError
    ) as error:

        adapter.optimize(assessment)

    assert isinstance(
        error.value.__cause__,
        exception_type,
    )


def test_existing_agent_error_preserved(
    assessment,
):

    class ControlledProviderError(AgentError):

        error_code = "controlled_provider_error"

    class FailingProvider(
        MockStaffOptimizationProvider
    ):

        def optimize_staff(self, request):

            raise ControlledProviderError(
                "Controlled error."
            )

    adapter = StaffOptimizationAdapter(
        FailingProvider()
    )

    with pytest.raises(
        ControlledProviderError
    ) as error:

        adapter.optimize(assessment)

    assert (
        error.value.error_code
        == "controlled_provider_error"
    )


def test_source_property_failure_wrapped(
    assessment,
):

    class BrokenSourceProvider(
        MockStaffOptimizationProvider
    ):

        @property
        def data_source(self):

            raise RuntimeError(
                "Source unavailable."
            )

        def optimize_staff(self, request):

            return MockStaffOptimizationProvider(
                "feasible"
            ).optimize_staff(request)

    adapter = StaffOptimizationAdapter(
        BrokenSourceProvider()
    )

    with pytest.raises(
        ProviderUnavailableError
    ):

        adapter.optimize(assessment)


# --------------------------------------------------
# Request mutation protection
# --------------------------------------------------

def test_provider_cannot_change_reference_validation(
    assessment,
):

    class MutatingProvider(
        MockStaffOptimizationProvider
    ):

        def optimize_staff(self, request):

            request.assessment_id = "modified-assessment"

            return super().optimize_staff(request)

    adapter = StaffOptimizationAdapter(
        MutatingProvider("feasible")
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse,
        match="assessment_id",
    ):

        adapter.optimize(assessment)


def test_provider_cannot_change_nested_role_validation(
    assessment,
):

    class MutatingProvider(
        MockStaffOptimizationProvider
    ):

        def optimize_staff(self, request):

            for role in request.role_shortages:

                role.projected_shortage = (
                    2 if role.role == "doctor" else 1
                )

            return super().optimize_staff(request)

    adapter = StaffOptimizationAdapter(
        MutatingProvider("feasible")
    )

    with pytest.raises(
        InvalidStaffOptimizationResponse,
        match="role shortages mismatch",
    ):

        adapter.optimize(assessment)


# --------------------------------------------------
# Additional end-to-end scenarios
# --------------------------------------------------

@pytest.mark.parametrize(
    "department,shift,expected_shortage",
    [
        ("ICU", "day", 3),
        ("ER", "day", 3),
        ("MED", "evening", 2),
        ("ICU", "night", 5),
    ],
)
def test_end_to_end_staff_optimization(
    department,
    shift,
    expected_shortage,
):

    snapshot = StaffResourceAdapter(
        MockStaffProvider()
    ).get_staff_snapshot(
        department,
        shift,
    )

    assessment = StaffForecastingAdapter(
        MockStaffForecastProvider()
    ).assess_staff_demand(
        snapshot,
        6,
    )

    result = StaffOptimizationAdapter(
        MockStaffOptimizationProvider("feasible")
    ).optimize(assessment)

    assert result.department_code == department

    assert result.shift == shift

    assert result.total_requested_shortage == expected_shortage

    assert result.total_covered_shortage == expected_shortage

    assert result.total_remaining_shortage == 0

    assert result.execution_performed is False


def test_normalized_input_and_24_hour_horizon():

    snapshot = StaffResourceAdapter(
        MockStaffProvider()
    ).get_staff_snapshot(
        " icu ",
        " DAY ",
    )

    assessment = StaffForecastingAdapter(
        MockStaffForecastProvider()
    ).assess_staff_demand(
        snapshot,
        24,
    )

    result = StaffOptimizationAdapter(
        MockStaffOptimizationProvider("feasible")
    ).optimize(assessment)

    assert result.department_code == "ICU"

    assert result.shift == "day"

    assert result.forecast_hours == 24

    assert result.total_covered_shortage == 3


def test_repeated_optimization_has_unique_ids(
    assessment,
):

    adapter = StaffOptimizationAdapter(
        MockStaffOptimizationProvider("feasible")
    )

    first = adapter.optimize(assessment)

    second = adapter.optimize(assessment)

    assert first.optimization_id != second.optimization_id

    assert first.assessment_id == second.assessment_id

    assert first.total_covered_shortage == second.total_covered_shortage
