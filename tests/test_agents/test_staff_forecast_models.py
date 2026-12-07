"""Tests for staff forecasting and assessment models."""

from datetime import datetime

import pytest

from pydantic import ValidationError

from agents.core.models import utc_now

from agents.core.staff_forecast_models import (
    StaffForecastRequest,
    StaffRoleRequirement,
    StaffForecastResult,
    StaffRoleAssessment,
    StaffDemandAssessment,
)


def make_request(**overrides):

    data = {
        "snapshot_id": "snapshot-001",
        "department_code": "ICU",
        "shift": "day",
        "forecast_hours": 6,
    }

    data.update(overrides)

    return StaffForecastRequest.model_validate(data)


def make_forecast(**overrides):

    data = {
        "snapshot_id": "snapshot-001",
        "department_code": "ICU",
        "shift": "day",
        "forecast_hours": 6,
        "role_requirements": [
            {
                "role": "doctor",
                "required_staff": 2,
            },
            {
                "role": "nurse",
                "required_staff": 3,
            },
        ],
        "data_source": "synthetic_mock",
        "generated_at": utc_now(),
        "assumptions": [
            "Synthetic requirements only."
        ],
    }

    data.update(overrides)

    return StaffForecastResult.model_validate(data)


def make_role(**overrides):

    data = {
        "role": "doctor",
        "required_staff": 2,
        "total_staff": 1,
        "available_staff": 1,
        "on_duty_staff": 0,
        "busy_staff": 0,
        "off_duty_staff": 0,
        "on_leave_staff": 0,
        "assumed_coverage": 1,
        "projected_shortage": 1,
        "average_workload_score": 52.0,
    }

    data.update(overrides)

    return StaffRoleAssessment.model_validate(data)


def make_nurse():

    return make_role(
        role="nurse",
        required_staff=3,
        available_staff=0,
        on_duty_staff=1,
        projected_shortage=2,
        average_workload_score=74.0,
    )


def make_assessment(**overrides):

    data = {
        "snapshot_id": "snapshot-001",
        "forecast_id": "forecast-001",
        "department_code": "ICU",
        "shift": "day",
        "forecast_hours": 6,
        "role_assessments": [
            make_role(),
            make_nurse(),
        ],
        "total_required_staff": 5,
        "total_assumed_coverage": 2,
        "total_projected_shortage": 3,
        "resource_data_source": "synthetic_mock",
        "forecast_data_source": "synthetic_mock",
        "assumptions": [
            "Synthetic staffing coverage only."
        ],
    }

    data.update(overrides)

    return StaffDemandAssessment.model_validate(data)


def test_valid_forecast_request():

    request = make_request()

    assert request.department_code == "ICU"
    assert request.forecast_hours == 6
    assert request.synthetic_only is True


@pytest.mark.parametrize(
    "hours",
    [0, -1, 25, "6", True, 6.5],
)
def test_invalid_forecast_hours(hours):

    with pytest.raises(ValidationError):

        make_request(forecast_hours=hours)


def test_invalid_request_shift():

    with pytest.raises(ValidationError):

        make_request(shift="midnight")


def test_request_requires_snapshot():

    with pytest.raises(ValidationError):

        make_request(snapshot_id="")


def test_request_rejects_real_data_flag():

    with pytest.raises(ValidationError):

        make_request(synthetic_only=False)


def test_role_requirement_normalization():

    requirement = StaffRoleRequirement(
        role=" Doctor ",
        required_staff=2,
    )

    assert requirement.role == "doctor"


@pytest.mark.parametrize(
    "count",
    [-1, "2", True, 1.5],
)
def test_invalid_required_staff(count):

    with pytest.raises(ValidationError):

        StaffRoleRequirement(
            role="doctor",
            required_staff=count,
        )


def test_zero_requirement_allowed():

    requirement = StaffRoleRequirement(
        role="support",
        required_staff=0,
    )

    assert requirement.required_staff == 0


def test_valid_forecast():

    forecast = make_forecast()

    assert forecast.total_required_staff == 5
    assert len(forecast.role_requirements) == 2


def test_forecast_rejects_duplicate_roles():

    with pytest.raises(ValidationError):

        make_forecast(
            role_requirements=[
                {
                    "role": "doctor",
                    "required_staff": 2,
                },
                {
                    "role": "DOCTOR",
                    "required_staff": 3,
                },
            ]
        )


def test_forecast_rejects_empty_requirements():

    with pytest.raises(ValidationError):

        make_forecast(role_requirements=[])


def test_forecast_rejects_backend_source():

    with pytest.raises(ValidationError):

        make_forecast(data_source="backend")


def test_forecast_accepts_intelligence_source():

    forecast = make_forecast(
        data_source="intelligence"
    )

    assert forecast.data_source == "intelligence"


@pytest.mark.parametrize(
    "assumptions",
    [[], [""], ["   "]],
)
def test_forecast_requires_assumptions(assumptions):

    with pytest.raises(ValidationError):

        make_forecast(assumptions=assumptions)


def test_forecast_requires_timezone():

    with pytest.raises(ValidationError):

        make_forecast(
            generated_at=datetime(2026, 1, 1)
        )


def test_forecast_requires_timestamp():

    data = make_forecast().model_dump()

    del data["generated_at"]

    with pytest.raises(ValidationError):

        StaffForecastResult.model_validate(data)


def test_valid_role_assessment():

    assessment = make_role()

    assert assessment.assumed_coverage == 1
    assert assessment.projected_shortage == 1


def test_invalid_status_total():

    with pytest.raises(ValidationError):

        make_role(total_staff=2)


def test_invalid_coverage():

    with pytest.raises(ValidationError):

        make_role(assumed_coverage=2)


def test_invalid_shortage():

    with pytest.raises(ValidationError):

        make_role(projected_shortage=0)


def test_busy_staff_count_as_assumed_coverage():

    assessment = make_role(
        available_staff=0,
        busy_staff=1,
    )

    assert assessment.assumed_coverage == 1


@pytest.mark.parametrize(
    "status",
    ["off_duty_staff", "on_leave_staff"],
)
def test_unavailable_staff_excluded(status):

    assessment = make_role(
        available_staff=0,
        assumed_coverage=0,
        projected_shortage=2,
        **{status: 1},
    )

    assert assessment.assumed_coverage == 0
    assert assessment.projected_shortage == 2


def test_empty_role_with_positive_requirement():

    assessment = make_role(
        total_staff=0,
        available_staff=0,
        assumed_coverage=0,
        projected_shortage=2,
        average_workload_score=None,
    )

    assert assessment.projected_shortage == 2


def test_empty_role_rejects_workload_score():

    with pytest.raises(ValidationError):

        make_role(
            total_staff=0,
            available_staff=0,
            assumed_coverage=0,
            projected_shortage=2,
            average_workload_score=0.0,
        )


def test_nonempty_role_requires_workload():

    with pytest.raises(ValidationError):

        make_role(
            average_workload_score=None
        )


def test_excess_coverage_does_not_create_negative_shortage():

    assessment = make_role(
        required_staff=0,
        projected_shortage=0,
    )

    assert assessment.projected_shortage == 0


def test_valid_demand_assessment():

    assessment = make_assessment()

    assert assessment.total_required_staff == 5
    assert assessment.total_assumed_coverage == 2
    assert assessment.total_projected_shortage == 3
    assert assessment.optimization_required is True


@pytest.mark.parametrize(
    "field,value",
    [
        ("total_required_staff", 6),
        ("total_assumed_coverage", 3),
        ("total_projected_shortage", 2),
    ],
)
def test_invalid_assessment_totals(field, value):

    with pytest.raises(ValidationError):

        make_assessment(**{field: value})


def test_duplicate_role_assessments():

    with pytest.raises(ValidationError):

        make_assessment(
            role_assessments=[
                make_role(),
                make_role(),
            ]
        )


def test_invalid_resource_source():

    with pytest.raises(ValidationError):

        make_assessment(
            resource_data_source="intelligence"
        )


def test_invalid_forecast_source():

    with pytest.raises(ValidationError):

        make_assessment(
            forecast_data_source="backend"
        )


def test_no_shortage_requires_no_optimization():

    role = make_role(
        required_staff=1,
        projected_shortage=0,
    )

    assessment = make_assessment(
        role_assessments=[role],
        total_required_staff=1,
        total_assumed_coverage=1,
        total_projected_shortage=0,
    )

    assert assessment.optimization_required is False


def test_role_surplus_cannot_offset_other_role_shortage():

    doctor = make_role(
        required_staff=0,
        projected_shortage=0,
    )

    nurse = make_nurse()

    assessment = make_assessment(
        role_assessments=[doctor, nurse],
        total_required_staff=3,
        total_assumed_coverage=2,
        total_projected_shortage=2,
    )

    assert assessment.total_projected_shortage == 2

    assert assessment.total_projected_shortage != max(
        0,
        assessment.total_required_staff
        - assessment.total_assumed_coverage,
    )


def test_invalid_coverage_policy():

    with pytest.raises(ValidationError):

        make_assessment(
            coverage_policy="unapproved_policy"
        )


def test_assessment_rejects_real_data_flag():

    with pytest.raises(ValidationError):

        make_assessment(
            synthetic_only=False
        )


def test_assessment_json_roundtrip():

    original = make_assessment()

    restored = StaffDemandAssessment.model_validate_json(
        original.model_dump_json()
    )

    assert restored == original


def test_assessment_ids_unique():

    first = make_assessment()

    second = make_assessment()

    assert first.assessment_id != second.assessment_id
