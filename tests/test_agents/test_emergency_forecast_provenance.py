"""Regression tests for emergency forecast timestamp provenance."""

from datetime import timedelta

import pytest

from pydantic import ValidationError

from agents.core.models import (
    HospitalEvent,
    utc_now,
)

from agents.core.staff_agent_models import (
    StaffAgentInput,
)

from agents.core.emergency_models import (
    EmergencyAgentInput,
    EmergencyContext,
    EmergencyEvidence,
)

from agents.core.emergency_readiness_models import (
    EmergencyFreshnessPolicy,
)

from agents.demo_staff_node import (
    build_demo_bed_agent,
    build_demo_staff_agent,
)

from agents.tools.mock_equipment_provider import (
    MockEquipmentProvider,
)

from agents.tools.equipment_resource_adapter import (
    EquipmentResourceAdapter,
)

from agents.tools.emergency_readiness_validator import (
    EmergencyReadinessValidator,
)


@pytest.fixture
def complete_evidence():

    event = HospitalEvent(
        event_type="emergency_surge",
        department_code="ICU",
        description="Synthetic forecast provenance test.",
        forecast_hours=6,
    )

    agent_input = EmergencyAgentInput(
        event=event,
        shift="day",
        context=EmergencyContext(
            expected_arrivals=3,
            demand_scope="included_in_forecast",
        ),
    )

    bed = build_demo_bed_agent().run(event)

    staff = build_demo_staff_agent().run(
        StaffAgentInput(
            event=event,
            shift="day",
        )
    )

    equipment = EquipmentResourceAdapter(
        MockEquipmentProvider()
    ).get_equipment_snapshot("ICU")

    return EmergencyEvidence(
        agent_input=agent_input,
        bed_result=bed,
        staff_result=staff,
        equipment_snapshot=equipment,
    )


@pytest.fixture
def validator():

    return EmergencyReadinessValidator(
        EmergencyFreshnessPolicy(
            max_resource_age_seconds=3600,
            max_forecast_age_seconds=900,
            max_resource_skew_seconds=3600,
        )
    )


def get_agent_result(evidence, resource):

    return (
        evidence.bed_result
        if resource == "bed"
        else evidence.staff_result
    )


def has_issue(result, code, resource):

    return any(
        issue.code == code
        and issue.resource == resource
        for issue in result.issues
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_forecast_timestamp_preserved(
    complete_evidence,
    resource,
):

    agent = get_agent_result(
        complete_evidence,
        resource,
    )

    timestamp = agent.assessment.forecast_generated_at

    assert timestamp is not None

    assert timestamp.utcoffset() is not None

    assert (
        agent.snapshot.captured_at
        <= timestamp
        <= agent.assessment.created_at
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_timestamp_json_round_trip(
    complete_evidence,
    resource,
):

    restored = EmergencyEvidence.model_validate_json(
        complete_evidence.model_dump_json()
    )

    original = get_agent_result(
        complete_evidence,
        resource,
    )

    copied = get_agent_result(
        restored,
        resource,
    )

    assert (
        copied.assessment.forecast_generated_at
        == original.assessment.forecast_generated_at
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_missing_forecast_timestamp_blocks(
    complete_evidence,
    validator,
    resource,
):

    agent = get_agent_result(
        complete_evidence,
        resource,
    )

    agent.assessment.forecast_generated_at = None

    result = validator.evaluate(complete_evidence)

    assert result.ready is False

    assert has_issue(
        result,
        "missing_required_timestamp",
        resource,
    )

    assert result.requires_evidence_refresh is True


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
@pytest.mark.parametrize(
    "age_seconds,expected_stale",
    [
        (899.999999, False),
        (900, False),
        (900.000001, True),
        (901, True),
    ],
)
def test_original_forecast_age_boundary(
    complete_evidence,
    validator,
    resource,
    age_seconds,
    expected_stale,
):

    now = utc_now()

    agent = get_agent_result(
        complete_evidence,
        resource,
    )

    timestamp = now - timedelta(
        seconds=age_seconds
    )

    agent.snapshot.captured_at = (
        timestamp - timedelta(seconds=1)
    )

    agent.assessment.forecast_generated_at = timestamp

    agent.assessment.created_at = now

    result = validator.evaluate(
        complete_evidence,
        evaluated_at=now,
    )

    assert has_issue(
        result,
        "stale_forecast_evidence",
        resource,
    ) is expected_stale

    if expected_stale:
        assert result.ready is False


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_future_forecast_timestamp(
    complete_evidence,
    validator,
    resource,
):

    now = utc_now()

    agent = get_agent_result(
        complete_evidence,
        resource,
    )

    agent.assessment.forecast_generated_at = (
        now + timedelta(seconds=1)
    )

    result = validator.evaluate(
        complete_evidence,
        evaluated_at=now,
    )

    assert result.ready is False

    assert has_issue(
        result,
        "future_timestamp",
        resource,
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_forecast_predates_snapshot(
    complete_evidence,
    validator,
    resource,
):

    agent = get_agent_result(
        complete_evidence,
        resource,
    )

    agent.assessment.forecast_generated_at = (
        agent.snapshot.captured_at
        - timedelta(seconds=1)
    )

    result = validator.evaluate(complete_evidence)

    assert result.ready is False

    assert has_issue(
        result,
        "inconsistent_timestamp_order",
        resource,
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_assessment_predates_forecast(
    complete_evidence,
    validator,
    resource,
):

    agent = get_agent_result(
        complete_evidence,
        resource,
    )

    now = utc_now()

    agent.assessment.created_at = now

    agent.assessment.forecast_generated_at = (
        now + timedelta(seconds=1)
    )

    result = validator.evaluate(
        complete_evidence,
        evaluated_at=now + timedelta(seconds=2),
    )

    assert result.ready is False

    assert has_issue(
        result,
        "inconsistent_timestamp_order",
        resource,
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_new_assessment_cannot_hide_stale_forecast(
    complete_evidence,
    validator,
    resource,
):

    now = utc_now()

    agent = get_agent_result(
        complete_evidence,
        resource,
    )

    agent.snapshot.captured_at = (
        now - timedelta(seconds=1001)
    )

    agent.assessment.forecast_generated_at = (
        now - timedelta(seconds=1000)
    )

    agent.assessment.created_at = now

    result = validator.evaluate(
        complete_evidence,
        evaluated_at=now,
    )

    assert result.ready is False

    assert has_issue(
        result,
        "stale_forecast_evidence",
        resource,
    )

    forecast_issues = [
        issue
        for issue in result.issues
        if issue.code == "stale_forecast_evidence"
        and issue.resource == resource
    ]

    assert any(
        agent.assessment.forecast_id
        in issue.evidence_refs
        for issue in forecast_issues
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_naive_forecast_timestamp_rejected(
    complete_evidence,
    resource,
):

    agent = get_agent_result(
        complete_evidence,
        resource,
    )

    naive = (
        agent.assessment.forecast_generated_at
        .replace(tzinfo=None)
    )

    with pytest.raises(ValidationError):

        agent.assessment.forecast_generated_at = naive


def test_both_forecast_timestamps_missing(
    complete_evidence,
    validator,
):

    complete_evidence.bed_result.assessment.forecast_generated_at = None

    complete_evidence.staff_result.assessment.forecast_generated_at = None

    result = validator.evaluate(complete_evidence)

    assert result.ready is False

    for resource in ("bed", "staff"):

        assert has_issue(
            result,
            "missing_required_timestamp",
            resource,
        )


def test_complete_provenance_is_ready(
    complete_evidence,
):

    result = EmergencyReadinessValidator().evaluate(
        complete_evidence
    )

    assert result.ready is True

    assert result.issue_count == 0


@pytest.mark.parametrize(
    "missing_timestamp",
    [False, True],
)
def test_provenance_safety_flags(
    complete_evidence,
    validator,
    missing_timestamp,
):

    if missing_timestamp:

        complete_evidence.bed_result.assessment.forecast_generated_at = None

    result = validator.evaluate(complete_evidence)

    assert result.synthetic_only is True

    assert result.executable is False

    assert result.execution_performed is False

    assert result.resource_change_requires_approval is True

    assert result.backend_revalidation_required is True


def test_provenance_validation_preserves_input(
    complete_evidence,
    validator,
):

    before = complete_evidence.model_dump(
        mode="json"
    )

    validator.evaluate(complete_evidence)

    after = complete_evidence.model_dump(
        mode="json"
    )

    assert before == after
