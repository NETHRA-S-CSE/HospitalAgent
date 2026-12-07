"""Tests for staff optimization models."""

from datetime import datetime

import pytest

from pydantic import ValidationError

from agents.core.models import utc_now

from agents.core.staff_optimization_models import (
    StaffRoleShortage,
    StaffOptimizationRequest,
    StaffRoleCoverage,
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


# --------------------------------------------------
# Test helpers
# --------------------------------------------------

def make_assessment():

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


def make_request(**overrides):

    data = {
        "assessment_id": "assessment-001",
        "snapshot_id": "snapshot-001",
        "forecast_id": "forecast-001",
        "department_code": "ICU",
        "shift": "day",
        "forecast_hours": 6,
        "role_shortages": [
            {
                "role": "doctor",
                "projected_shortage": 1,
            },
            {
                "role": "nurse",
                "projected_shortage": 2,
            },
        ],
        "total_projected_shortage": 3,
    }

    data.update(overrides)

    return StaffOptimizationRequest.model_validate(
        data
    )


def make_coverage(**overrides):

    data = {
        "role": "doctor",
        "requested_shortage": 1,
        "covered_shortage": 1,
    }

    data.update(overrides)

    return StaffRoleCoverage.model_validate(
        data
    )


def make_result(
    status="feasible",
    **overrides,
):

    feasible = status == "feasible"

    data = {
        "assessment_id": "assessment-001",
        "snapshot_id": "snapshot-001",
        "forecast_id": "forecast-001",
        "department_code": "ICU",
        "shift": "day",
        "forecast_hours": 6,
        "status": status,
        "role_coverage": [
            {
                "role": "doctor",
                "requested_shortage": 1,
                "covered_shortage": (
                    1 if feasible else 0
                ),
            },
            {
                "role": "nurse",
                "requested_shortage": 2,
                "covered_shortage": (
                    2 if feasible else 0
                ),
            },
        ],
        "total_requested_shortage": 3,
        "total_covered_shortage": (
            3 if feasible else 0
        ),
        "total_remaining_shortage": (
            0 if feasible else 3
        ),
        "constraints": [
            "Synthetic optimization only.",
            "Staff eligibility must be verified.",
            "Human approval is required for changes.",
        ],
        "explanation": (
            "Hypothetical optimization response."
        ),
        "data_source": "synthetic_mock",
        "generated_at": utc_now(),
    }

    data.update(overrides)

    return StaffOptimizationResult.model_validate(
        data
    )


# --------------------------------------------------
# Role shortage tests
# --------------------------------------------------

def test_valid_role_shortage():

    shortage = StaffRoleShortage(
        role="doctor",
        projected_shortage=1,
    )

    assert shortage.role == "doctor"
    assert shortage.projected_shortage == 1


def test_role_normalization():

    shortage = StaffRoleShortage(
        role=" Nurse ",
        projected_shortage=2,
    )

    assert shortage.role == "nurse"


@pytest.mark.parametrize(
    "shortage",
    [0, -1, True, "2", 1.5],
)
def test_invalid_role_shortage(shortage):

    with pytest.raises(ValidationError):

        StaffRoleShortage(
            role="doctor",
            projected_shortage=shortage,
        )


def test_blank_role_rejected():

    with pytest.raises(ValidationError):

        StaffRoleShortage(
            role="   ",
            projected_shortage=1,
        )


# --------------------------------------------------
# Optimization request tests
# --------------------------------------------------

def test_valid_request():

    request = make_request()

    assert request.department_code == "ICU"
    assert request.shift == "day"
    assert request.total_projected_shortage == 3
    assert request.synthetic_only is True


@pytest.mark.parametrize(
    "field",
    [
        "assessment_id",
        "snapshot_id",
        "forecast_id",
    ],
)
def test_required_references(field):

    with pytest.raises(ValidationError):

        make_request(**{field: ""})


@pytest.mark.parametrize(
    "hours",
    [0, -1, 25, True, "6", 6.5],
)
def test_invalid_forecast_hours(hours):

    with pytest.raises(ValidationError):

        make_request(
            forecast_hours=hours
        )


def test_invalid_shift():

    with pytest.raises(ValidationError):

        make_request(
            shift="unknown"
        )


def test_empty_role_shortages():

    with pytest.raises(ValidationError):

        make_request(
            role_shortages=[]
        )


def test_duplicate_role_shortages():

    with pytest.raises(ValidationError):

        make_request(
            role_shortages=[
                {
                    "role": "doctor",
                    "projected_shortage": 1,
                },
                {
                    "role": "DOCTOR",
                    "projected_shortage": 2,
                },
            ]
        )


def test_inconsistent_total_shortage():

    with pytest.raises(ValidationError):

        make_request(
            total_projected_shortage=4
        )


def test_request_rejects_real_data_flag():

    with pytest.raises(ValidationError):

        make_request(
            synthetic_only=False
        )


def test_request_from_existing_assessment():

    assessment = make_assessment()

    request = (
        StaffOptimizationRequest.from_assessment(
            assessment
        )
    )

    assert request.assessment_id == assessment.assessment_id

    assert request.snapshot_id == assessment.snapshot_id

    assert request.forecast_id == assessment.forecast_id

    assert request.department_code == assessment.department_code

    assert request.shift == assessment.shift

    assert request.forecast_hours == assessment.forecast_hours

    assert request.total_projected_shortage == 3


def test_request_excludes_zero_shortage_roles():

    request = (
        StaffOptimizationRequest.from_assessment(
            make_assessment()
        )
    )

    shortages = {
        item.role: item.projected_shortage
        for item in request.role_shortages
    }

    assert shortages == {
        "doctor": 1,
        "nurse": 2,
    }


def test_no_shortage_assessment_rejected():

    class NoShortageProvider(
        MockStaffForecastProvider
    ):

        def predict_staff_demand(
            self,
            request,
        ):

            result = super().predict_staff_demand(
                request
            )

            for requirement in result["role_requirements"]:

                requirement["required_staff"] = 0

            return result

    resources = StaffResourceAdapter(
        MockStaffProvider()
    )

    snapshot = resources.get_staff_snapshot(
        "ICU",
        "day",
    )

    forecasts = StaffForecastingAdapter(
        NoShortageProvider()
    )

    assessment = forecasts.assess_staff_demand(
        snapshot,
        6,
    )

    assert assessment.total_projected_shortage == 0

    with pytest.raises(
        ValueError,
        match="positive shortage",
    ):

        StaffOptimizationRequest.from_assessment(
            assessment
        )


def test_request_json_roundtrip():

    original = make_request()

    restored = (
        StaffOptimizationRequest.model_validate_json(
            original.model_dump_json()
        )
    )

    assert restored == original


# --------------------------------------------------
# Role coverage tests
# --------------------------------------------------

def test_valid_role_coverage():

    coverage = make_coverage()

    assert coverage.remaining_shortage == 0


def test_unresolved_role_coverage():

    coverage = make_coverage(
        covered_shortage=0
    )

    assert coverage.remaining_shortage == 1


def test_partial_role_coverage():

    coverage = make_coverage(
        requested_shortage=3,
        covered_shortage=1,
    )

    assert coverage.remaining_shortage == 2


def test_coverage_cannot_exceed_shortage():

    with pytest.raises(ValidationError):

        make_coverage(
            covered_shortage=2
        )


@pytest.mark.parametrize(
    "coverage",
    [-1, True, "1", 0.5],
)
def test_invalid_covered_shortage(coverage):

    with pytest.raises(ValidationError):

        make_coverage(
            covered_shortage=coverage
        )


# --------------------------------------------------
# Optimization result tests
# --------------------------------------------------

def test_feasible_result():

    result = make_result()

    assert result.status == "feasible"

    assert result.total_requested_shortage == 3

    assert result.total_covered_shortage == 3

    assert result.total_remaining_shortage == 0

    assert result.coverage_rate_pct == 100.0


@pytest.mark.parametrize(
    "status",
    ["infeasible", "insufficient_data"],
)
def test_unsuccessful_result(status):

    result = make_result(
        status=status
    )

    assert result.total_covered_shortage == 0

    assert result.total_remaining_shortage == 3

    assert result.coverage_rate_pct == 0.0


def test_unknown_optimization_status():

    with pytest.raises(ValidationError):

        make_result(
            status="unknown"
        )


def test_feasible_result_requires_full_coverage():

    with pytest.raises(ValidationError):

        make_result(
            role_coverage=[
                {
                    "role": "doctor",
                    "requested_shortage": 1,
                    "covered_shortage": 1,
                },
                {
                    "role": "nurse",
                    "requested_shortage": 2,
                    "covered_shortage": 1,
                },
            ],
            total_covered_shortage=2,
            total_remaining_shortage=1,
        )


@pytest.mark.parametrize(
    "status",
    ["infeasible", "insufficient_data"],
)
def test_unsuccessful_result_cannot_claim_coverage(
    status,
):

    with pytest.raises(ValidationError):

        make_result(
            status=status,
            role_coverage=[
                {
                    "role": "doctor",
                    "requested_shortage": 1,
                    "covered_shortage": 1,
                },
                {
                    "role": "nurse",
                    "requested_shortage": 2,
                    "covered_shortage": 0,
                },
            ],
            total_covered_shortage=1,
            total_remaining_shortage=2,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("total_requested_shortage", 4),
        ("total_covered_shortage", 2),
        ("total_remaining_shortage", 1),
    ],
)
def test_inconsistent_result_totals(
    field,
    value,
):

    with pytest.raises(ValidationError):

        make_result(
            **{field: value}
        )


def test_duplicate_role_coverage():

    with pytest.raises(ValidationError):

        make_result(
            role_coverage=[
                {
                    "role": "doctor",
                    "requested_shortage": 1,
                    "covered_shortage": 1,
                },
                {
                    "role": "DOCTOR",
                    "requested_shortage": 2,
                    "covered_shortage": 2,
                },
            ]
        )


def test_empty_role_coverage():

    with pytest.raises(ValidationError):

        make_result(
            role_coverage=[]
        )


@pytest.mark.parametrize(
    "constraints",
    [[], [""], ["   "]],
)
def test_invalid_constraints(constraints):

    with pytest.raises(ValidationError):

        make_result(
            constraints=constraints
        )


def test_blank_explanation_rejected():

    with pytest.raises(ValidationError):

        make_result(
            explanation="   "
        )


def test_backend_source_rejected():

    with pytest.raises(ValidationError):

        make_result(
            data_source="backend"
        )


def test_intelligence_source_allowed():

    result = make_result(
        data_source="intelligence"
    )

    assert result.data_source == "intelligence"


def test_timestamp_requires_timezone():

    with pytest.raises(ValidationError):

        make_result(
            generated_at=datetime(
                2026,
                1,
                1,
            )
        )


def test_timestamp_required():

    data = make_result().model_dump()

    del data["generated_at"]

    with pytest.raises(ValidationError):

        StaffOptimizationResult.model_validate(
            data
        )


# --------------------------------------------------
# Safety and serialization tests
# --------------------------------------------------

def test_default_safety_flags():

    result = make_result()

    assert result.synthetic_only is True

    assert result.hypothetical is True

    assert result.executable is False

    assert result.execution_performed is False

    assert result.resource_change_requires_approval is True

    assert result.backend_revalidation_required is True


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
def test_safety_flags_cannot_be_overridden(
    field,
    value,
):

    with pytest.raises(ValidationError):

        make_result(
            **{field: value}
        )


def test_result_json_roundtrip():

    original = make_result()

    restored = (
        StaffOptimizationResult.model_validate_json(
            original.model_dump_json()
        )
    )

    assert restored == original


def test_independent_optimization_ids():

    first = make_result()

    second = make_result()

    assert (
        first.optimization_id
        != second.optimization_id
    )
