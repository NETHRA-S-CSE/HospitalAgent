"""Exact freshness boundary tests for emergency readiness."""

from datetime import timedelta, timezone

import pytest

from agents.core.models import HospitalEvent, utc_now

from agents.core.emergency_models import (
    EmergencyAgentInput,
    EmergencyContext,
    EmergencyEvidence,
)

from agents.core.emergency_readiness_models import (
    EmergencyFreshnessPolicy,
)

from agents.core.staff_agent_models import StaffAgentInput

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
        description="Synthetic freshness boundary test.",
        forecast_hours=6,
    )

    agent_input = EmergencyAgentInput(
        event=event,
        shift="day",
        context=EmergencyContext(
            expected_arrivals=4,
            demand_scope="included_in_forecast",
        ),
    )

    bed = build_demo_bed_agent().run(event)

    staff = build_demo_staff_agent(
        scenario="feasible"
    ).run(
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


def has_issue(result, code, resource=None):

    return any(
        issue.code == code
        and (
            resource is None
            or issue.resource == resource
        )
        for issue in result.issues
    )


def latest_resource_timestamp(evidence):

    return max(
        evidence.bed_result.snapshot.captured_at,
        evidence.staff_result.snapshot.captured_at,
        evidence.equipment_snapshot.captured_at,
    )


@pytest.mark.parametrize(
    "age_seconds,expected_stale",
    [
        (299.999999, False),
        (300, False),
        (300.000001, True),
        (301, True),
    ],
)
def test_resource_age_boundary(
    complete_evidence,
    age_seconds,
    expected_stale,
):

    now = (
        complete_evidence.equipment_snapshot.captured_at
        + timedelta(seconds=age_seconds)
    )

    validator = EmergencyReadinessValidator()

    result = validator.evaluate(
        complete_evidence,
        evaluated_at=now,
    )

    assert has_issue(
        result,
        "stale_resource_snapshot",
        "equipment",
    ) is expected_stale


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
def test_assessment_age_boundary(
    complete_evidence,
    resource,
    age_seconds,
    expected_stale,
):

    agent_result = (
        complete_evidence.bed_result
        if resource == "bed"
        else complete_evidence.staff_result
    )

    # Isolate the assessment freshness boundary from
    # independent forecast generation timing.
    agent_result.assessment.forecast_generated_at = (
        agent_result.assessment.created_at
    )

    now = (
        agent_result.assessment.created_at
        + timedelta(seconds=age_seconds)
    )

    validator = EmergencyReadinessValidator(
        EmergencyFreshnessPolicy(
            max_resource_age_seconds=3600,
            max_forecast_age_seconds=900,
        )
    )

    result = validator.evaluate(
        complete_evidence,
        evaluated_at=now,
    )

    assert has_issue(
        result,
        "stale_forecast_evidence",
        resource,
    ) is expected_stale


@pytest.mark.parametrize(
    "skew_seconds,expected_block",
    [
        (59.999999, False),
        (60, False),
        (60.000001, True),
        (61, True),
    ],
)
def test_observation_skew_boundary(
    complete_evidence,
    skew_seconds,
    expected_block,
):

    payload = complete_evidence.model_dump(
        mode="python"
    )

    latest = max(
        complete_evidence.bed_result.snapshot.captured_at,
        complete_evidence.staff_result.snapshot.captured_at,
    )

    payload["equipment_snapshot"]["captured_at"] = (
        latest - timedelta(seconds=skew_seconds)
    )

    evidence = EmergencyEvidence.model_validate(
        payload
    )

    validator = EmergencyReadinessValidator()

    result = validator.evaluate(
        evidence,
        evaluated_at=utc_now(),
    )

    assert has_issue(
        result,
        "resource_observation_skew",
        "combined",
    ) is expected_block


@pytest.mark.parametrize(
    "offset_microseconds,expected_future",
    [
        (-1, False),
        (0, False),
        (1, True),
    ],
)
def test_future_timestamp_boundary(
    complete_evidence,
    offset_microseconds,
    expected_future,
):

    now = utc_now()

    payload = complete_evidence.model_dump(
        mode="python"
    )

    payload["equipment_snapshot"]["captured_at"] = (
        now
        + timedelta(
            microseconds=offset_microseconds
        )
    )

    evidence = EmergencyEvidence.model_validate(
        payload
    )

    result = EmergencyReadinessValidator().evaluate(
        evidence,
        evaluated_at=now,
    )

    assert has_issue(
        result,
        "future_timestamp",
        "equipment",
    ) is expected_future


def test_equivalent_timezone_evaluation(
    complete_evidence,
):

    now = utc_now()

    india_timezone = timezone(
        timedelta(hours=5, minutes=30)
    )

    local_time = now.astimezone(
        india_timezone
    )

    validator = EmergencyReadinessValidator()

    utc_result = validator.evaluate(
        complete_evidence,
        evaluated_at=now,
    )

    local_result = validator.evaluate(
        complete_evidence,
        evaluated_at=local_time,
    )

    assert utc_result.ready == local_result.ready

    assert utc_result.issues == local_result.issues


def test_custom_resource_age_boundary(
    complete_evidence,
):

    now = (
        complete_evidence.equipment_snapshot.captured_at
        + timedelta(seconds=120)
    )

    validator = EmergencyReadinessValidator(
        EmergencyFreshnessPolicy(
            max_resource_age_seconds=120,
        )
    )

    result = validator.evaluate(
        complete_evidence,
        evaluated_at=now,
    )

    assert not has_issue(
        result,
        "stale_resource_snapshot",
        "equipment",
    )


def test_multiple_blocking_issues_preserved(
    complete_evidence,
):

    payload = complete_evidence.model_dump(
        mode="python"
    )

    payload["agent_input"]["context"]["demand_scope"] = (
        "unknown"
    )

    payload["equipment_snapshot"] = None

    evidence = EmergencyEvidence.model_validate(
        payload
    )

    result = EmergencyReadinessValidator().evaluate(
        evidence,
        evaluated_at=utc_now() + timedelta(minutes=20),
    )

    assert result.ready is False

    assert has_issue(
        result,
        "unknown_demand_scope",
    )

    assert has_issue(
        result,
        "missing_equipment_snapshot",
    )

    assert has_issue(
        result,
        "stale_resource_snapshot",
        "bed",
    )

    assert has_issue(
        result,
        "stale_resource_snapshot",
        "staff",
    )

    assert has_issue(
        result,
        "stale_forecast_evidence",
        "bed",
    )

    assert has_issue(
        result,
        "stale_forecast_evidence",
        "staff",
    )

    assert result.requires_evidence_refresh is True

    assert result.executable is False

    assert result.execution_performed is False


def test_repeated_evaluation_is_consistent(
    complete_evidence,
):

    now = utc_now()

    validator = EmergencyReadinessValidator()

    first = validator.evaluate(
        complete_evidence,
        evaluated_at=now,
    )

    second = validator.evaluate(
        complete_evidence,
        evaluated_at=now,
    )

    assert first.ready == second.ready

    assert first.issues == second.issues

    assert first.evidence_refs == second.evidence_refs

    assert first.policy == second.policy

    assert first.evaluated_at == second.evaluated_at


def test_blocked_result_remains_non_executable(
    complete_evidence,
):

    result = EmergencyReadinessValidator().evaluate(
        complete_evidence,
        evaluated_at=utc_now() + timedelta(hours=1),
    )

    assert result.ready is False

    assert result.synthetic_only is True

    assert result.executable is False

    assert result.execution_performed is False

    assert result.resource_change_requires_approval is True

    assert result.backend_revalidation_required is True
