"""Tests for provisional emergency coordination models."""

import pytest

from pydantic import ValidationError

from agents.core.models import HospitalEvent

from agents.core.staff_agent_models import StaffAgentInput

from agents.core.emergency_models import (
    EmergencyContext,
    EmergencyAgentInput,
    EmergencyEvidence,
)

from agents.demo_staff_node import (
    build_demo_bed_agent,
    build_demo_staff_agent,
)


def make_input(
    department="ICU",
    shift="day",
    scope="included_in_forecast",
    hours=6,
):

    return EmergencyAgentInput(
        event=HospitalEvent(
            event_type="emergency_surge",
            department_code=department,
            description="Synthetic emergency surge.",
            forecast_hours=hours,
        ),
        shift=shift,
        context=EmergencyContext(
            expected_arrivals=3,
            demand_scope=scope,
        ),
    )


@pytest.fixture
def emergency_input():

    return make_input()


@pytest.fixture
def bed_result(emergency_input):

    return build_demo_bed_agent().run(
        emergency_input.event
    )


@pytest.fixture
def staff_result(emergency_input):

    return build_demo_staff_agent().run(
        StaffAgentInput(
            event=emergency_input.event,
            shift=emergency_input.shift,
        )
    )


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
        "unknown",
    ],
)
def test_valid_demand_scope(scope):

    context = EmergencyContext(
        expected_arrivals=3,
        demand_scope=scope,
    )

    assert context.demand_scope == scope


@pytest.mark.parametrize(
    "arrivals",
    [-1, -10, 1.5, "3", True, None],
)
def test_invalid_arrival_count(arrivals):

    with pytest.raises(ValidationError):

        EmergencyContext(
            expected_arrivals=arrivals,
            demand_scope="unknown",
        )


@pytest.mark.parametrize("arrivals", [0, 1, 100])
def test_valid_arrival_count(arrivals):

    context = EmergencyContext(
        expected_arrivals=arrivals,
        demand_scope="unknown",
    )

    assert context.expected_arrivals == arrivals


def test_invalid_demand_scope():

    with pytest.raises(ValidationError):

        EmergencyContext(
            expected_arrivals=3,
            demand_scope="guessed",
        )


def test_missing_demand_scope():

    with pytest.raises(ValidationError):

        EmergencyContext(expected_arrivals=3)


@pytest.mark.parametrize(
    "references",
    [
        [""],
        ["   "],
        ["PRIORITY-1", "PRIORITY-1"],
    ],
)
def test_invalid_priority_references(references):

    with pytest.raises(ValidationError):

        EmergencyContext(
            expected_arrivals=3,
            demand_scope="unknown",
            supplied_priority_references=references,
        )


def test_valid_priority_references():

    context = EmergencyContext(
        expected_arrivals=3,
        demand_scope="unknown",
        supplied_priority_references=[
            "SYNTHETIC-PRIORITY-001",
            "SYNTHETIC-PRIORITY-002",
        ],
    )

    assert len(context.supplied_priority_references) == 2


@pytest.mark.parametrize(
    "shift",
    ["day", "evening", "night"],
)
def test_valid_shift(shift):

    assert make_input(shift=shift).shift.value == shift


@pytest.mark.parametrize(
    "shift",
    ["morning", "DAY", "", None],
)
def test_invalid_shift(shift):

    with pytest.raises(ValidationError):

        make_input(shift=shift)


def test_missing_shift(emergency_input):

    data = emergency_input.model_dump()

    del data["shift"]

    with pytest.raises(ValidationError):

        EmergencyAgentInput.model_validate(data)


@pytest.mark.parametrize(
    "event_type",
    [
        "resource_check",
        "bed_shortage",
        "staff_shortage",
        "inventory_alert",
        "equipment_alert",
        "patient_flow_alert",
    ],
)
def test_unsupported_event(
    emergency_input,
    event_type,
):

    data = emergency_input.model_dump()

    data["event"]["event_type"] = event_type

    with pytest.raises(ValidationError):

        EmergencyAgentInput.model_validate(data)


def test_missing_evidence(emergency_input):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
    )

    assert evidence.bed_projected_shortage is None

    assert evidence.staff_projected_shortage is None

    assert not evidence.has_bed_and_staff_assessments

    assert evidence.missing_evidence == [
        "bed_assessment",
        "staff_assessment",
    ]


def test_unknown_demand_scope():

    evidence = EmergencyEvidence(
        agent_input=make_input(scope="unknown"),
    )

    assert "emergency_demand_scope" in evidence.missing_evidence


def test_bed_evidence_only(
    emergency_input,
    bed_result,
):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
        bed_result=bed_result,
    )

    assert evidence.bed_projected_shortage == 2

    assert evidence.staff_projected_shortage is None

    assert evidence.missing_evidence == [
        "staff_assessment",
    ]


def test_staff_evidence_only(
    emergency_input,
    staff_result,
):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
        staff_result=staff_result,
    )

    assert evidence.staff_projected_shortage == 3

    assert evidence.bed_projected_shortage is None

    assert evidence.missing_evidence == [
        "bed_assessment",
    ]


def test_combined_evidence(
    emergency_input,
    bed_result,
    staff_result,
):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
        bed_result=bed_result,
        staff_result=staff_result,
    )

    assert evidence.bed_projected_shortage == 2

    assert evidence.staff_projected_shortage == 3

    assert evidence.has_bed_and_staff_assessments

    assert evidence.missing_evidence == []


def test_evidence_references(
    emergency_input,
    bed_result,
    staff_result,
):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
        bed_result=bed_result,
        staff_result=staff_result,
    )

    references = evidence.collect_evidence_refs()

    assert bed_result.run_id in references

    assert staff_result.run_id in references

    assert emergency_input.context.context_id in references

    assert len(references) == len(set(references))


def test_duplicate_evidence(
    emergency_input,
    bed_result,
):

    data = bed_result.model_dump()

    data["run_id"] = emergency_input.context.context_id

    with pytest.raises(ValidationError):

        EmergencyEvidence(
            agent_input=emergency_input,
            bed_result=data,
        )


def test_mismatched_bed_event(bed_result):

    with pytest.raises(ValidationError):

        EmergencyEvidence(
            agent_input=make_input(),
            bed_result=bed_result,
        )


def test_mismatched_staff_event(staff_result):

    with pytest.raises(ValidationError):

        EmergencyEvidence(
            agent_input=make_input(),
            staff_result=staff_result,
        )


def test_mismatched_staff_shift(
    emergency_input,
    staff_result,
):

    data = emergency_input.model_dump()

    data["shift"] = "night"

    with pytest.raises(ValidationError):

        EmergencyEvidence(
            agent_input=data,
            staff_result=staff_result,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("department_code", "ER"),
        ("forecast_hours", 12),
        ("event_type", "resource_check"),
    ],
)
def test_mismatched_bed_context(
    emergency_input,
    bed_result,
    field,
    value,
):

    data = emergency_input.model_dump()

    data["event"][field] = value

    with pytest.raises(ValidationError):

        EmergencyEvidence(
            agent_input=data,
            bed_result=bed_result,
        )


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
def test_safety_flags(
    emergency_input,
    field,
    value,
):

    data = {
        "agent_input": emergency_input,
        field: value,
    }

    with pytest.raises(ValidationError):

        EmergencyEvidence.model_validate(data)


def test_default_safety_flags(emergency_input):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
    )

    assert evidence.synthetic_only is True

    assert evidence.executable is False

    assert evidence.execution_performed is False

    assert evidence.resource_change_requires_approval is True

    assert evidence.backend_revalidation_required is True


def test_json_roundtrip(
    emergency_input,
    bed_result,
    staff_result,
):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
        bed_result=bed_result,
        staff_result=staff_result,
    )

    restored = EmergencyEvidence.model_validate_json(
        evidence.model_dump_json()
    )

    assert restored == evidence


def test_unique_context_ids():

    first = make_input()

    second = make_input()

    assert first.context.context_id != second.context.context_id
