"""Tests for deterministic emergency evidence readiness."""

from datetime import datetime, timedelta

import pytest

from pydantic import ValidationError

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
def emergency_input():

    return EmergencyAgentInput(
        event=HospitalEvent(
            event_type="emergency_surge",
            department_code="ICU",
            description="Synthetic emergency readiness test.",
            forecast_hours=6,
        ),
        shift="day",
        context=EmergencyContext(
            expected_arrivals=4,
            demand_scope="included_in_forecast",
        ),
    )


@pytest.fixture
def complete_evidence(emergency_input):

    bed = build_demo_bed_agent().run(
        emergency_input.event
    )

    staff = build_demo_staff_agent(
        scenario="feasible"
    ).run(
        StaffAgentInput(
            event=emergency_input.event,
            shift=emergency_input.shift,
        )
    )

    equipment = EquipmentResourceAdapter(
        MockEquipmentProvider()
    ).get_equipment_snapshot("ICU")

    return EmergencyEvidence(
        agent_input=emergency_input,
        bed_result=bed,
        staff_result=staff,
        equipment_snapshot=equipment,
    )


@pytest.fixture
def validator():

    return EmergencyReadinessValidator()


def issue_codes(result):

    return {
        issue.code
        for issue in result.issues
    }


def test_complete_fresh_evidence_ready(
    validator,
    complete_evidence,
):

    result = validator.evaluate(complete_evidence)

    assert result.ready is True

    assert result.issues == []


def test_result_preserves_evidence_id(
    validator,
    complete_evidence,
):

    result = validator.evaluate(complete_evidence)

    assert result.evidence_id == complete_evidence.evidence_id


def test_result_preserves_department(
    validator,
    complete_evidence,
):

    result = validator.evaluate(complete_evidence)

    assert result.department_code == "ICU"


def test_result_preserves_references(
    validator,
    complete_evidence,
):

    result = validator.evaluate(complete_evidence)

    assert (
        result.evidence_refs
        == complete_evidence.collect_evidence_refs()
    )


@pytest.mark.parametrize(
    "field_name,expected_code",
    [
        ("bed_result", "missing_bed_assessment"),
        ("staff_result", "missing_staff_assessment"),
        ("equipment_snapshot", "missing_equipment_snapshot"),
    ],
)
def test_missing_resource_blocks_readiness(
    validator,
    complete_evidence,
    field_name,
    expected_code,
):

    payload = complete_evidence.model_dump()

    payload[field_name] = None

    evidence = EmergencyEvidence.model_validate(payload)

    result = validator.evaluate(evidence)

    assert result.ready is False

    assert expected_code in issue_codes(result)


def test_all_resources_missing(
    validator,
    emergency_input,
):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
    )

    result = validator.evaluate(evidence)

    assert result.ready is False

    assert issue_codes(result) == {
        "missing_bed_assessment",
        "missing_staff_assessment",
        "missing_equipment_snapshot",
    }


def test_unknown_scope_blocks_readiness(
    validator,
    complete_evidence,
):

    payload = complete_evidence.model_dump()

    payload["agent_input"]["context"]["demand_scope"] = (
        "unknown"
    )

    evidence = EmergencyEvidence.model_validate(payload)

    result = validator.evaluate(evidence)

    assert result.ready is False

    assert "unknown_demand_scope" in issue_codes(result)


def test_additional_scope_can_pass_readiness(
    validator,
    complete_evidence,
):

    payload = complete_evidence.model_dump()

    payload["agent_input"]["context"]["demand_scope"] = (
        "additional_to_forecast"
    )

    evidence = EmergencyEvidence.model_validate(payload)

    result = validator.evaluate(evidence)

    assert result.ready is True


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff", "equipment"],
)
def test_stale_resource_snapshot(
    validator,
    complete_evidence,
    resource,
):

    now = utc_now()

    payload = complete_evidence.model_dump()

    if resource == "equipment":

        snapshot = payload["equipment_snapshot"]

    else:

        snapshot = payload[f"{resource}_result"]["snapshot"]

    snapshot["captured_at"] = now - timedelta(seconds=301)

    evidence = EmergencyEvidence.model_validate(payload)

    result = validator.evaluate(
        evidence,
        evaluated_at=now,
    )

    assert result.ready is False

    assert any(
        issue.code == "stale_resource_snapshot"
        and issue.resource == resource
        for issue in result.issues
    )


def test_all_snapshots_become_stale(
    validator,
    complete_evidence,
):

    now = utc_now() + timedelta(minutes=6)

    result = validator.evaluate(
        complete_evidence,
        evaluated_at=now,
    )

    stale_resources = {
        issue.resource
        for issue in result.issues
        if issue.code == "stale_resource_snapshot"
    }

    assert stale_resources == {
        "bed",
        "staff",
        "equipment",
    }


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_stale_forecast_assessment(
    complete_evidence,
    resource,
):

    validator = EmergencyReadinessValidator(
        EmergencyFreshnessPolicy(
            max_resource_age_seconds=3600,
            max_forecast_age_seconds=900,
        )
    )

    now = utc_now() + timedelta(minutes=16)

    result = validator.evaluate(
        complete_evidence,
        evaluated_at=now,
    )

    assert any(
        issue.code == "stale_forecast_evidence"
        and issue.resource == resource
        for issue in result.issues
    )


def test_future_equipment_timestamp(
    validator,
    complete_evidence,
):

    now = utc_now()

    payload = complete_evidence.model_dump()

    payload["equipment_snapshot"]["captured_at"] = (
        now + timedelta(seconds=1)
    )

    evidence = EmergencyEvidence.model_validate(payload)

    result = validator.evaluate(
        evidence,
        evaluated_at=now,
    )

    assert result.ready is False

    assert "future_timestamp" in issue_codes(result)


def test_future_evaluation_relative_to_evidence(
    validator,
    complete_evidence,
):

    now = (
        complete_evidence.agent_input.event.created_at
        - timedelta(seconds=1)
    )

    result = validator.evaluate(
        complete_evidence,
        evaluated_at=now,
    )

    assert result.ready is False

    assert "future_timestamp" in issue_codes(result)


def test_resource_observation_skew(
    validator,
    complete_evidence,
):

    now = utc_now()

    payload = complete_evidence.model_dump()

    payload["equipment_snapshot"]["captured_at"] = (
        now - timedelta(seconds=120)
    )

    evidence = EmergencyEvidence.model_validate(payload)

    result = validator.evaluate(
        evidence,
        evaluated_at=now,
    )

    assert result.ready is False

    assert "resource_observation_skew" in issue_codes(result)


def test_custom_skew_policy(
    complete_evidence,
):

    now = utc_now()

    payload = complete_evidence.model_dump()

    payload["equipment_snapshot"]["captured_at"] = (
        now - timedelta(seconds=120)
    )

    evidence = EmergencyEvidence.model_validate(payload)

    validator = EmergencyReadinessValidator(
        EmergencyFreshnessPolicy(
            max_resource_skew_seconds=180
        )
    )

    result = validator.evaluate(
        evidence,
        evaluated_at=now,
    )

    assert result.ready is True


def test_confirmed_empty_equipment_is_valid(
    validator,
    complete_evidence,
):

    payload = complete_evidence.model_dump()

    payload["equipment_snapshot"]["total_equipment"] = 0

    payload["equipment_snapshot"]["category_summaries"] = []

    evidence = EmergencyEvidence.model_validate(payload)

    result = validator.evaluate(evidence)

    assert result.ready is True


def test_mutated_evidence_is_rejected(
    validator,
    complete_evidence,
):

    complete_evidence.equipment_snapshot.category_summaries.clear()

    with pytest.raises(ValidationError):

        validator.evaluate(complete_evidence)


def test_naive_evaluation_timestamp_rejected(
    validator,
    complete_evidence,
):

    with pytest.raises(ValueError):

        validator.evaluate(
            complete_evidence,
            evaluated_at=datetime(2026, 12, 8),
        )


def test_invalid_evidence_type_rejected(validator):

    with pytest.raises(TypeError):

        validator.evaluate({})


def test_evaluation_does_not_modify_input(
    validator,
    complete_evidence,
):

    original = complete_evidence.model_dump_json()

    validator.evaluate(complete_evidence)

    assert complete_evidence.model_dump_json() == original


def test_explicit_evaluation_timestamp(
    validator,
    complete_evidence,
):

    now = utc_now()

    result = validator.evaluate(
        complete_evidence,
        evaluated_at=now,
    )

    assert result.evaluated_at == now


def test_policy_is_copied():

    policy = EmergencyFreshnessPolicy()

    validator = EmergencyReadinessValidator(policy)

    policy.max_resource_age_seconds = 600

    assert validator.policy.max_resource_age_seconds == 300


def test_result_safety_flags(
    validator,
    complete_evidence,
):

    result = validator.evaluate(complete_evidence)

    assert result.synthetic_only is True

    assert result.executable is False

    assert result.execution_performed is False

    assert result.resource_change_requires_approval is True

    assert result.backend_revalidation_required is True


def test_stale_evidence_requires_refresh(
    validator,
    complete_evidence,
):

    result = validator.evaluate(
        complete_evidence,
        evaluated_at=utc_now() + timedelta(minutes=20),
    )

    assert result.ready is False

    assert result.requires_evidence_refresh is True
