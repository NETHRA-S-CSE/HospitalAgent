'''Integration tests for emergency forecast timestamp gating.'''

from datetime import timedelta
from pathlib import Path
import runpy

import pytest

from agents.core.models import utc_now

from agents.tools.emergency_evidence_gate import (
    EmergencyEvidenceGate,
    EmergencyEvidenceNotReadyError,
)

from agents.tools.emergency_capacity_assessor import (
    EmergencyCapacityAssessor,
)


make_evidence = runpy.run_path(
    str(
        Path(__file__).with_name(
            "test_emergency_demand_validator.py"
        )
    )
)["make_evidence"]


@pytest.fixture
def evidence():

    return make_evidence()


def get_result(evidence, resource):

    if resource == "bed":
        return evidence.bed_result

    return evidence.staff_result


def assert_issue(error, code, resource):

    readiness = error.value.readiness

    assert readiness.ready is False

    assert any(
        issue.code == code
        and issue.resource == resource
        for issue in readiness.issues
    )

    assert readiness.executable is False

    assert readiness.execution_performed is False


def test_valid_evidence_passes_gate(evidence):

    validated, readiness = (
        EmergencyEvidenceGate().require_ready(
            evidence
        )
    )

    assert readiness.ready is True

    assert readiness.issues == []

    assert validated is not evidence

    assert (
        validated.evidence_id
        == evidence.evidence_id
    )

    assert (
        validated.model_dump()
        == evidence.model_dump()
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
@pytest.mark.parametrize(
    "microseconds",
    [
        1,
        1_000_000,
        4_999_999,
        5_000_000,
    ],
)
def test_gate_rejects_future_forecast(
    evidence,
    resource,
    microseconds,
):

    now = utc_now()

    result = get_result(
        evidence,
        resource,
    )

    result.assessment.forecast_generated_at = (
        now + timedelta(
            microseconds=microseconds
        )
    )

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ) as error:

        EmergencyEvidenceGate().require_ready(
            evidence,
            evaluated_at=now,
        )

    assert_issue(
        error,
        "future_timestamp",
        resource,
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_gate_rejects_missing_timestamp(
    evidence,
    resource,
):

    result = get_result(
        evidence,
        resource,
    )

    result.assessment.forecast_generated_at = None

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ) as error:

        EmergencyEvidenceGate().require_ready(
            evidence
        )

    assert_issue(
        error,
        "missing_required_timestamp",
        resource,
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_gate_rejects_forecast_before_snapshot(
    evidence,
    resource,
):

    result = get_result(
        evidence,
        resource,
    )

    result.assessment.forecast_generated_at = (
        result.snapshot.captured_at
        - timedelta(microseconds=1)
    )

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ) as error:

        EmergencyEvidenceGate().require_ready(
            evidence
        )

    assert_issue(
        error,
        "inconsistent_timestamp_order",
        resource,
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_gate_rejects_assessment_before_forecast(
    evidence,
    resource,
):

    result = get_result(
        evidence,
        resource,
    )

    now = utc_now()

    result.assessment.created_at = now

    result.assessment.forecast_generated_at = (
        now + timedelta(microseconds=1)
    )

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ) as error:

        EmergencyEvidenceGate().require_ready(
            evidence,
            evaluated_at=(
                now + timedelta(seconds=1)
            ),
        )

    assert_issue(
        error,
        "inconsistent_timestamp_order",
        resource,
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_gate_rejects_stale_forecast(
    evidence,
    resource,
):

    result = get_result(
        evidence,
        resource,
    )

    now = utc_now()

    result.snapshot.captured_at = (
        now - timedelta(seconds=902)
    )

    result.assessment.forecast_generated_at = (
        now - timedelta(seconds=901)
    )

    result.assessment.created_at = now

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ) as error:

        EmergencyEvidenceGate().require_ready(
            evidence,
            evaluated_at=now,
        )

    assert_issue(
        error,
        "stale_forecast_evidence",
        resource,
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_capacity_assessor_blocks_missing_timestamp(
    evidence,
    resource,
):

    result = get_result(
        evidence,
        resource,
    )

    result.assessment.forecast_generated_at = None

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ) as error:

        EmergencyCapacityAssessor().assess(
            evidence
        )

    assert_issue(
        error,
        "missing_required_timestamp",
        resource,
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_capacity_assessor_blocks_future_timestamp(
    evidence,
    resource,
):

    result = get_result(
        evidence,
        resource,
    )

    result.assessment.forecast_generated_at = (
        utc_now() + timedelta(seconds=60)
    )

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ) as error:

        EmergencyCapacityAssessor().assess(
            evidence
        )

    assert_issue(
        error,
        "future_timestamp",
        resource,
    )


def test_valid_gate_preserves_input(evidence):

    original = evidence.model_dump(
        mode="json"
    )

    EmergencyEvidenceGate().require_ready(
        evidence
    )

    assert (
        evidence.model_dump(mode="json")
        == original
    )


def test_failed_gate_preserves_input(evidence):

    evidence.bed_result.assessment.forecast_generated_at = None

    original = evidence.model_dump(
        mode="json"
    )

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ):

        EmergencyEvidenceGate().require_ready(
            evidence
        )

    assert (
        evidence.model_dump(mode="json")
        == original
    )


def test_valid_capacity_assessment(evidence):

    assessment = (
        EmergencyCapacityAssessor().assess(
            evidence
        )
    )

    assert (
        assessment.evidence_id
        == evidence.evidence_id
    )

    assert assessment.synthetic_only is True

    assert assessment.executable is False

    assert assessment.execution_performed is False

    assert (
        assessment.resource_change_requires_approval
        is True
    )

    assert (
        assessment.backend_revalidation_required
        is True
    )
