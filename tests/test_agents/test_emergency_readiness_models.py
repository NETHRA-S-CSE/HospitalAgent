"""Tests for emergency readiness policy and result models."""

import pytest

from pydantic import ValidationError

from agents.core.emergency_readiness_models import (
    EmergencyFreshnessPolicy,
    EmergencyReadinessIssue,
    EmergencyReadinessResult,
)


@pytest.fixture
def policy():

    return EmergencyFreshnessPolicy()


@pytest.fixture
def stale_issue():

    return EmergencyReadinessIssue(
        code="stale_resource_snapshot",
        resource="equipment",
        message="Synthetic equipment snapshot is stale.",
        evidence_refs=["SNAPSHOT-001"],
    )


def build_result(**overrides):

    data = {
        "evidence_id": "EVIDENCE-001",
        "department_code": "ICU",
        "policy": EmergencyFreshnessPolicy(),
        "ready": True,
        "issues": [],
        "evidence_refs": ["SNAPSHOT-001"],
    }

    data.update(overrides)

    return EmergencyReadinessResult(**data)


def test_default_resource_age(policy):

    assert policy.max_resource_age_seconds == 300


def test_default_forecast_age(policy):

    assert policy.max_forecast_age_seconds == 900


def test_default_resource_skew(policy):

    assert policy.max_resource_skew_seconds == 60


def test_policy_version(policy):

    assert (
        policy.policy_version
        == "synthetic_emergency_freshness_v1"
    )


def test_policy_synthetic_only(policy):

    assert policy.synthetic_only is True


def test_custom_policy():

    policy = EmergencyFreshnessPolicy(
        max_resource_age_seconds=120,
        max_forecast_age_seconds=600,
        max_resource_skew_seconds=30,
    )

    assert policy.max_resource_age_seconds == 120

    assert policy.max_forecast_age_seconds == 600

    assert policy.max_resource_skew_seconds == 30


@pytest.mark.parametrize(
    "field_name",
    [
        "max_resource_age_seconds",
        "max_forecast_age_seconds",
    ],
)
@pytest.mark.parametrize(
    "value",
    [0, -1, True, 1.5, "300", None],
)
def test_invalid_age_limits(field_name, value):

    with pytest.raises(ValidationError):

        EmergencyFreshnessPolicy(
            **{field_name: value}
        )


@pytest.mark.parametrize(
    "value",
    [-1, True, 1.5, "60", None],
)
def test_invalid_skew_limit(value):

    with pytest.raises(ValidationError):

        EmergencyFreshnessPolicy(
            max_resource_skew_seconds=value
        )


def test_zero_skew_is_allowed():

    policy = EmergencyFreshnessPolicy(
        max_resource_skew_seconds=0
    )

    assert policy.max_resource_skew_seconds == 0


def test_invalid_policy_version():

    with pytest.raises(ValidationError):

        EmergencyFreshnessPolicy(
            policy_version="unapproved_policy"
        )


def test_policy_rejects_real_data_mode():

    with pytest.raises(ValidationError):

        EmergencyFreshnessPolicy(
            synthetic_only=False
        )


def test_valid_readiness_issue(stale_issue):

    assert stale_issue.resource == "equipment"

    assert stale_issue.code == "stale_resource_snapshot"


def test_unknown_issue_code():

    with pytest.raises(ValidationError):

        EmergencyReadinessIssue(
            code="unknown_code",
            resource="bed",
            message="Invalid code.",
        )


def test_unknown_resource():

    with pytest.raises(ValidationError):

        EmergencyReadinessIssue(
            code="invalid_evidence",
            resource="unknown_resource",
            message="Invalid resource.",
        )


@pytest.mark.parametrize(
    "message",
    ["", "   ", "x" * 501],
)
def test_invalid_issue_message(message):

    with pytest.raises(ValidationError):

        EmergencyReadinessIssue(
            code="invalid_evidence",
            resource="combined",
            message=message,
        )


@pytest.mark.parametrize(
    "references",
    [
        [""],
        ["   "],
        ["REF-001", "REF-001"],
    ],
)
def test_invalid_issue_references(references):

    with pytest.raises(ValidationError):

        EmergencyReadinessIssue(
            code="invalid_evidence",
            resource="combined",
            message="Invalid references.",
            evidence_refs=references,
        )


def test_issue_can_have_no_references():

    issue = EmergencyReadinessIssue(
        code="missing_equipment_snapshot",
        resource="equipment",
        message="Equipment evidence is missing.",
    )

    assert issue.evidence_refs == []


def test_ready_result():

    result = build_result()

    assert result.ready is True

    assert result.issue_count == 0


def test_not_ready_result(stale_issue):

    result = build_result(
        ready=False,
        issues=[stale_issue],
    )

    assert result.ready is False

    assert result.issue_count == 1


def test_ready_result_rejects_blocking_issues(stale_issue):

    with pytest.raises(ValidationError):

        build_result(
            ready=True,
            issues=[stale_issue],
        )


def test_not_ready_result_requires_issues():

    with pytest.raises(ValidationError):

        build_result(
            ready=False,
            issues=[],
        )


def test_ready_result_requires_references():

    with pytest.raises(ValidationError):

        build_result(
            evidence_refs=[]
        )


@pytest.mark.parametrize(
    "references",
    [
        [""],
        ["   "],
        ["REF-001", "REF-001"],
    ],
)
def test_invalid_result_references(references):

    with pytest.raises(ValidationError):

        build_result(
            evidence_refs=references
        )


def test_unknown_issue_reference_rejected(stale_issue):

    with pytest.raises(ValidationError):

        build_result(
            ready=False,
            issues=[stale_issue],
            evidence_refs=["OTHER-001"],
        )


def test_result_requires_boolean():

    with pytest.raises(ValidationError):

        build_result(
            ready="true"
        )


@pytest.mark.parametrize(
    "code",
    [
        "stale_resource_snapshot",
        "stale_forecast_evidence",
        "future_timestamp",
        "resource_observation_skew",
        "missing_required_timestamp",
        "inconsistent_timestamp_order",
    ],
)
def test_refresh_required(code):

    issue = EmergencyReadinessIssue(
        code=code,
        resource="combined",
        message="Evidence refresh required.",
    )

    result = build_result(
        ready=False,
        issues=[issue],
    )

    assert result.requires_evidence_refresh is True


def test_ready_result_does_not_require_refresh():

    assert build_result().requires_evidence_refresh is False


def test_unknown_scope_is_not_timestamp_refresh():

    issue = EmergencyReadinessIssue(
        code="unknown_demand_scope",
        resource="emergency",
        message="Demand scope is unknown.",
    )

    result = build_result(
        ready=False,
        issues=[issue],
    )

    assert result.requires_evidence_refresh is False


def test_result_timestamp_is_timezone_aware():

    result = build_result()

    assert result.evaluated_at.utcoffset() is not None


def test_naive_timestamp_rejected():

    with pytest.raises(ValidationError):

        build_result(
            evaluated_at="2026-12-08T10:00:00"
        )


def test_result_json_roundtrip():

    result = build_result()

    restored = EmergencyReadinessResult.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_result_safety_flags():

    result = build_result()

    assert result.synthetic_only is True

    assert result.executable is False

    assert result.execution_performed is False

    assert result.resource_change_requires_approval is True

    assert result.backend_revalidation_required is True


@pytest.mark.parametrize(
    "field_name,value",
    [
        ("synthetic_only", False),
        ("executable", True),
        ("execution_performed", True),
        ("resource_change_requires_approval", False),
        ("backend_revalidation_required", False),
    ],
)
def test_unsafe_flags_rejected(field_name, value):

    with pytest.raises(ValidationError):

        build_result(
            **{field_name: value}
        )
