"""Tests for Staff Agent input, reasoning and result models."""

from copy import deepcopy

import pytest

from pydantic import ValidationError

from agents.core.models import HospitalEvent

from agents.core.staff_agent_models import (
    StaffAgentInput,
    StaffAgentResult,
    StaffReasoning,
    StaffAgentState,
    OUTCOME_RECOMMENDATIONS,
    OUTCOME_FINDING_STATUS,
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
)


# --------------------------------------------------
# Helpers and fixtures
# --------------------------------------------------

def make_event(**overrides):

    data = {
        "event_type": "staff_shortage",
        "department_code": "ICU",
        "description": "Synthetic staffing assessment.",
        "forecast_hours": 6,
    }

    data.update(overrides)

    return HospitalEvent.model_validate(data)


class ZeroRequirementProvider(
    MockStaffForecastProvider
):

    def predict_staff_demand(self, request):

        result = super().predict_staff_demand(request)

        for item in result["role_requirements"]:

            item["required_staff"] = 0

        return result


def make_result_data(
    outcome="synthetic_plan_review",
):

    event = make_event()

    snapshot = None

    assessment = None

    optimization = None

    errors = []

    if outcome != "failed":

        snapshot = StaffResourceAdapter(
            MockStaffProvider()
        ).get_staff_snapshot(
            "ICU",
            "day",
        )

        if outcome == "no_shortage":

            provider = ZeroRequirementProvider()

        else:

            provider = MockStaffForecastProvider()

        assessment = StaffForecastingAdapter(
            provider
        ).assess_staff_demand(
            snapshot,
            6,
        )

    optimization_scenarios = {
        "synthetic_plan_review": "feasible",
        "optimization_infeasible": "infeasible",
        "insufficient_data": "insufficient_data",
    }

    if outcome in optimization_scenarios:

        optimization = StaffOptimizationAdapter(
            MockStaffOptimizationProvider(
                optimization_scenarios[outcome]
            )
        ).optimize(assessment)

    if outcome == "failed":

        errors.append({
            "error_code": "provider_unavailable",
            "message": "Controlled provider failure.",
            "agent_name": "staff_agent",
            "retryable": True,
        })

    evidence_refs = []

    if snapshot is not None:

        evidence_refs.append(
            snapshot.snapshot_id
        )

    if assessment is not None:

        evidence_refs.extend([
            assessment.assessment_id,
            assessment.forecast_id,
        ])

    if optimization is not None:

        evidence_refs.append(
            optimization.optimization_id
        )

    shortage = (
        assessment.total_projected_shortage
        if assessment is not None
        else None
    )

    return {
        "event": event.model_dump(mode="json"),
        "shift": "day",
        "outcome": outcome,
        "snapshot": (
            snapshot.model_dump(mode="json")
            if snapshot is not None
            else None
        ),
        "assessment": (
            assessment.model_dump(mode="json")
            if assessment is not None
            else None
        ),
        "optimization": (
            optimization.model_dump(mode="json")
            if optimization is not None
            else None
        ),
        "reasoning": {
            "department_code": "ICU",
            "shift": "day",
            "outcome": outcome,
            "projected_shortage": shortage,
            "recommendation": OUTCOME_RECOMMENDATIONS[
                outcome
            ],
            "evidence_refs": evidence_refs.copy(),
        },
        "reasoning_source": "deterministic_fallback",
        "finding": {
            "agent_name": "staff_agent",
            "department_code": "ICU",
            "status": OUTCOME_FINDING_STATUS[outcome],
            "severity": "warning",
            "summary": "Synthetic staffing analysis.",
            "evidence_refs": evidence_refs.copy(),
            "constraints": [
                "Synthetic analysis only.",
                "Human approval required for changes.",
            ],
        },
        "errors": errors,
        "traces": [
            {
                "agent_name": "staff_agent",
                "activity": "analysis_completed",
                "message": "Synthetic analysis completed.",
            }
        ],
    }


@pytest.fixture
def result_data():

    return make_result_data()


# --------------------------------------------------
# Staff Agent input tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "event_type",
    [
        "resource_check",
        "staff_shortage",
        "emergency_surge",
        "patient_flow_alert",
    ],
)
def test_supported_events(event_type):

    result = StaffAgentInput(
        event=make_event(event_type=event_type),
        shift="day",
    )

    assert result.event.event_type == event_type


@pytest.mark.parametrize(
    "event_type",
    [
        "bed_shortage",
        "inventory_alert",
        "equipment_alert",
    ],
)
def test_unsupported_events(event_type):

    with pytest.raises(ValidationError):

        StaffAgentInput(
            event=make_event(event_type=event_type),
            shift="day",
        )


@pytest.mark.parametrize(
    "shift",
    ["day", "evening", "night"],
)
def test_valid_shifts(shift):

    result = StaffAgentInput(
        event=make_event(),
        shift=shift,
    )

    assert result.shift == shift


def test_shift_is_required():

    with pytest.raises(ValidationError):

        StaffAgentInput(
            event=make_event()
        )


def test_invalid_shift():

    with pytest.raises(ValidationError):

        StaffAgentInput(
            event=make_event(),
            shift="unknown",
        )


def test_shared_event_is_unchanged():

    event = make_event()

    original = event.model_dump()

    StaffAgentInput(
        event=event,
        shift="day",
    )

    assert event.model_dump() == original

    assert "shift" not in event.model_dump()


# --------------------------------------------------
# Reasoning tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "outcome",
    list(OUTCOME_RECOMMENDATIONS),
)
def test_valid_reasoning_outcomes(outcome):

    shortage = (
        0 if outcome == "no_shortage"
        else None if outcome == "failed"
        else 3
    )

    result = StaffReasoning(
        department_code="ICU",
        shift="day",
        outcome=outcome,
        projected_shortage=shortage,
        recommendation=OUTCOME_RECOMMENDATIONS[
            outcome
        ],
    )

    assert result.outcome == outcome


def test_incorrect_recommendation():

    with pytest.raises(ValidationError):

        StaffReasoning(
            department_code="ICU",
            shift="day",
            outcome="shortage_detected",
            projected_shortage=3,
            recommendation="continue_monitoring",
        )


@pytest.mark.parametrize(
    "references",
    [
        ["evidence-1", "evidence-1"],
        [""],
        ["   "],
    ],
)
def test_invalid_reasoning_references(references):

    with pytest.raises(ValidationError):

        StaffReasoning(
            department_code="ICU",
            shift="day",
            outcome="shortage_detected",
            projected_shortage=3,
            recommendation="request_optimization",
            evidence_refs=references,
        )


@pytest.mark.parametrize(
    "shortage",
    [-1, True, "3", 1.5, 0, None],
)
def test_invalid_positive_shortage(shortage):

    with pytest.raises(ValidationError):

        StaffReasoning(
            department_code="ICU",
            shift="day",
            outcome="shortage_detected",
            projected_shortage=shortage,
            recommendation="request_optimization",
        )


def test_no_shortage_requires_zero():

    with pytest.raises(ValidationError):

        StaffReasoning(
            department_code="ICU",
            shift="day",
            outcome="no_shortage",
            projected_shortage=3,
            recommendation="continue_monitoring",
        )


# --------------------------------------------------
# Complete result tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "outcome",
    list(OUTCOME_RECOMMENDATIONS),
)
def test_valid_agent_outcomes(outcome):

    result = StaffAgentResult.model_validate(
        make_result_data(outcome)
    )

    assert result.outcome == outcome

    assert result.agent_name == "staff_agent"

    assert result.executable is False

    assert result.execution_performed is False


def test_feasible_result_preserves_actual_shortage(
    result_data,
):

    result = StaffAgentResult.model_validate(
        result_data
    )

    assert result.assessment.total_projected_shortage == 3

    assert result.reasoning.projected_shortage == 3

    assert result.optimization.total_covered_shortage == 3

    assert result.optimization.total_remaining_shortage == 0


@pytest.mark.parametrize(
    "component",
    [
        "snapshot",
        "assessment",
        "optimization",
        "reasoning",
    ],
)
def test_department_mismatch(
    result_data,
    component,
):

    result_data[component]["department_code"] = "ER"

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(
            result_data
        )


@pytest.mark.parametrize(
    "component",
    [
        "snapshot",
        "assessment",
        "optimization",
        "reasoning",
    ],
)
def test_shift_mismatch(
    result_data,
    component,
):

    result_data[component]["shift"] = "night"

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(
            result_data
        )


@pytest.mark.parametrize(
    "component",
    ["assessment", "optimization"],
)
def test_forecast_horizon_mismatch(
    result_data,
    component,
):

    result_data[component]["forecast_hours"] = 12

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(
            result_data
        )


def test_assessment_requires_snapshot(result_data):

    result_data["snapshot"] = None

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(
            result_data
        )


def test_optimization_requires_assessment(result_data):

    result_data["assessment"] = None

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(
            result_data
        )


def test_assessment_snapshot_reference_mismatch(
    result_data,
):

    result_data["assessment"]["snapshot_id"] = (
        "wrong-snapshot"
    )

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(
            result_data
        )


def test_resource_source_mismatch(result_data):

    result_data["assessment"][
        "resource_data_source"
    ] = "backend"

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(
            result_data
        )


@pytest.mark.parametrize(
    "field",
    [
        "assessment_id",
        "snapshot_id",
        "forecast_id",
    ],
)
def test_optimization_reference_mismatch(
    result_data,
    field,
):

    result_data["optimization"][field] = "wrong-reference"

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(
            result_data
        )


def test_optimization_role_mismatch(result_data):

    for item in result_data["optimization"]["role_coverage"]:

        count = (
            2 if item["role"] == "doctor"
            else 1
        )

        item["requested_shortage"] = count

        item["covered_shortage"] = count

    with pytest.raises(
        ValidationError,
        match="role shortages mismatch",
    ):

        StaffAgentResult.model_validate(
            result_data
        )


def test_assessment_workload_mismatch(result_data):

    for item in result_data["assessment"]["role_assessments"]:

        if item["role"] == "doctor":

            item["average_workload_score"] = 99.0

    with pytest.raises(
        ValidationError,
        match="workload mismatch",
    ):

        StaffAgentResult.model_validate(
            result_data
        )


def test_assessment_staff_count_mismatch(result_data):

    for item in result_data["assessment"]["role_assessments"]:

        if item["role"] == "doctor":

            item["available_staff"] -= 1

            item["on_duty_staff"] += 1

    with pytest.raises(
        ValidationError,
        match="staff counts mismatch",
    ):

        StaffAgentResult.model_validate(
            result_data
        )


def test_reasoning_shortage_mismatch(result_data):

    result_data["reasoning"]["projected_shortage"] = 99

    with pytest.raises(
        ValidationError,
        match="Reasoning shortage mismatch",
    ):

        StaffAgentResult.model_validate(
            result_data
        )


def test_reasoning_outcome_mismatch(result_data):

    result_data["reasoning"]["outcome"] = "shortage_detected"

    result_data["reasoning"]["recommendation"] = (
        "request_optimization"
    )

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(
            result_data
        )


def test_feasible_outcome_requires_optimization(
    result_data,
):

    result_data["optimization"] = None

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(
            result_data
        )


def test_failed_outcome_requires_errors():

    data = make_result_data("failed")

    data["errors"] = []

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(data)


# --------------------------------------------------
# Finding and evidence tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "component",
    ["reasoning", "finding"],
)
@pytest.mark.parametrize(
    "operation",
    ["remove", "invent", "duplicate"],
)
def test_invalid_evidence_references(
    result_data,
    component,
    operation,
):

    references = result_data[component]["evidence_refs"]

    if operation == "remove":

        references.pop()

    elif operation == "invent":

        references.append("invented-evidence")

    else:

        references.append(references[0])

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(
            result_data
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("agent_name", "bed_agent"),
        ("department_code", "ER"),
        ("status", "failed"),
    ],
)
def test_finding_mismatch(
    result_data,
    field,
    value,
):

    result_data["finding"][field] = value

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(
            result_data
        )


def test_trace_agent_mismatch(result_data):

    result_data["traces"][0]["agent_name"] = "bed_agent"

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(
            result_data
        )


def test_error_agent_mismatch():

    data = make_result_data("failed")

    data["errors"][0]["agent_name"] = "bed_agent"

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(data)


# --------------------------------------------------
# Safety and serialization tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "field,value",
    [
        ("synthetic_only", False),
        ("executable", True),
        ("execution_performed", True),
        ("resource_change_requires_approval", False),
        ("backend_revalidation_required", False),
    ],
)
def test_unsafe_result_rejected(
    result_data,
    field,
    value,
):

    result_data[field] = value

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(
            result_data
        )


def test_invalid_reasoning_source(result_data):

    result_data["reasoning_source"] = "unknown"

    with pytest.raises(ValidationError):

        StaffAgentResult.model_validate(
            result_data
        )


def test_default_safety_flags(result_data):

    result = StaffAgentResult.model_validate(
        result_data
    )

    assert result.synthetic_only is True

    assert result.executable is False

    assert result.execution_performed is False

    assert result.resource_change_requires_approval is True

    assert result.backend_revalidation_required is True


def test_result_json_roundtrip(result_data):

    original = StaffAgentResult.model_validate(
        result_data
    )

    restored = StaffAgentResult.model_validate_json(
        original.model_dump_json()
    )

    assert restored == original


def test_unique_run_identifiers(result_data):

    first = StaffAgentResult.model_validate(
        deepcopy(result_data)
    )

    second = StaffAgentResult.model_validate(
        deepcopy(result_data)
    )

    assert first.run_id != second.run_id


def test_staff_agent_state_structure():

    state: StaffAgentState = {
        "run_id": "run-001",
        "event": make_event().model_dump(mode="json"),
        "shift": "day",
        "snapshot": None,
        "assessment": None,
        "optimization": None,
        "errors": [],
        "traces": [],
    }

    assert state["shift"] == "day"

    assert state["errors"] == []

    assert state["optimization"] is None
