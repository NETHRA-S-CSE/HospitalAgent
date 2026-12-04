from unittest.mock import patch

import pytest
from pydantic import ValidationError

from agents.schemas import LLMResourceAnalysis
from agents.structured_analysis import (
    analyze_hospital_resources,
)


@pytest.fixture
def hospital_data():
    return {
        "department": "ICU",
        "total_beds": 20,
        "occupied_beds": 18,
        "additional_admissions": 5,
    }


@pytest.fixture
def valid_analysis():
    return LLMResourceAnalysis(
        department="ICU",
        projected_shortage=3,
        risks=[
            "capacity_shortage",
            "possible_admission_delays",
        ],
        investigations=[
            "verify_forecast",
            "check_bed_availability",
            "request_optimization",
        ],
    )


MOCK_TARGET = (
    "agents.structured_analysis."
    "request_structured_analysis"
)


@patch(MOCK_TARGET)
def test_valid_structured_response(
    mock_request, hospital_data, valid_analysis
):
    mock_request.return_value = valid_analysis

    result = analyze_hospital_resources(
        hospital_data
    )

    assert result.analysis_source == "groq"
    assert result.projected_shortage == 3
    assert result.available_beds == 2
    assert result.occupancy_rate == 90.0
    assert result.error_code is None


@patch(MOCK_TARGET)
def test_incorrect_shortage_rejected(
    mock_request, hospital_data, valid_analysis
):
    mock_request.return_value = (
        valid_analysis.model_copy(
            update={"projected_shortage": 10}
        )
    )

    result = analyze_hospital_resources(
        hospital_data
    )

    assert result.projected_shortage == 3
    assert result.analysis_source == (
        "deterministic_fallback"
    )
    assert result.error_code == (
        "inconsistent_response"
    )


@patch(MOCK_TARGET)
def test_incorrect_department_rejected(
    mock_request, hospital_data, valid_analysis
):
    mock_request.return_value = (
        valid_analysis.model_copy(
            update={"department": "Cardiology"}
        )
    )

    result = analyze_hospital_resources(
        hospital_data
    )

    assert result.department == "ICU"
    assert result.analysis_source == (
        "deterministic_fallback"
    )


@patch(MOCK_TARGET)
def test_api_failure_fallback(
    mock_request, hospital_data
):
    mock_request.side_effect = TimeoutError(
        "Simulated API timeout"
    )

    result = analyze_hospital_resources(
        hospital_data
    )

    assert result.analysis_source == (
        "deterministic_fallback"
    )
    assert result.projected_shortage == 3
    assert result.error_code == "llm_failure"


@patch(MOCK_TARGET)
def test_missing_required_investigation(
    mock_request, hospital_data, valid_analysis
):
    mock_request.return_value = (
        valid_analysis.model_copy(
            update={
                "investigations": [
                    "continue_monitoring"
                ]
            }
        )
    )

    result = analyze_hospital_resources(
        hospital_data
    )

    assert result.analysis_source == (
        "deterministic_fallback"
    )
    assert "request_optimization" in (
        result.investigations
    )


@patch(MOCK_TARGET)
def test_missing_shortage_risk(
    mock_request, hospital_data, valid_analysis
):
    mock_request.return_value = (
        valid_analysis.model_copy(
            update={"risks": []}
        )
    )

    result = analyze_hospital_resources(
        hospital_data
    )

    assert result.analysis_source == (
        "deterministic_fallback"
    )


def test_unsupported_investigation_rejected():
    with pytest.raises(ValidationError):
        LLMResourceAnalysis(
            department="ICU",
            projected_shortage=3,
            risks=["capacity_shortage"],
            investigations=[
                "automatically_discharge_patient"
            ],
        )


def test_unknown_schema_field_rejected():
    with pytest.raises(ValidationError):
        LLMResourceAnalysis(
            department="ICU",
            projected_shortage=3,
            risks=["capacity_shortage"],
            investigations=[
                "request_optimization"
            ],
            approval_authority="Invented approver",
        )


@patch(MOCK_TARGET)
def test_invalid_input_does_not_call_llm(
    mock_request, hospital_data
):
    hospital_data["occupied_beds"] = 25

    with pytest.raises(ValueError):
        analyze_hospital_resources(
            hospital_data
        )

    mock_request.assert_not_called()


@patch(MOCK_TARGET)
def test_approval_control(
    mock_request, hospital_data, valid_analysis
):
    mock_request.return_value = valid_analysis

    result = analyze_hospital_resources(
        hospital_data
    )

    assert result.requires_approval is False
    assert (
        result.resource_change_requires_approval
        is True
    )
    assert result.approval_authority == "unknown"


@patch(MOCK_TARGET)
def test_no_shortage(
    mock_request, hospital_data
):
    hospital_data["occupied_beds"] = 10

    mock_request.return_value = (
        LLMResourceAnalysis(
            department="ICU",
            projected_shortage=0,
            risks=[],
            investigations=[
                "continue_monitoring"
            ],
        )
    )

    result = analyze_hospital_resources(
        hospital_data
    )

    assert result.projected_shortage == 0
    assert result.status == (
        "no_projected_shortage"
    )
    assert result.analysis_source == "groq"


@patch(MOCK_TARGET)
def test_duplicate_investigations_rejected(
    mock_request, hospital_data, valid_analysis
):
    mock_request.return_value = (
        valid_analysis.model_copy(
            update={
                "investigations": [
                    "verify_forecast",
                    "verify_forecast",
                    "check_bed_availability",
                    "request_optimization",
                ]
            }
        )
    )

    result = analyze_hospital_resources(
        hospital_data
    )

    assert result.analysis_source == (
        "deterministic_fallback"
    )
