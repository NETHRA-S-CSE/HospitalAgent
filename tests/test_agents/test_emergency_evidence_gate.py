"""Tests for the emergency evidence integration boundary."""

from datetime import timedelta

import pytest

from agents.core.models import (
    HospitalEvent,
    utc_now,
)

from agents.core.exceptions import (
    InvalidResourceDataError,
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

from agents.tools.emergency_evidence_gate import (
    EmergencyEvidenceGate,
    EmergencyEvidenceNotReadyError,
)


@pytest.fixture
def complete_evidence():

    event = HospitalEvent(
        event_type="emergency_surge",
        department_code="ICU",
        description="Synthetic evidence gate test.",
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
def gate():

    return EmergencyEvidenceGate()


def test_ready_evidence_passes(
    complete_evidence,
    gate,
):

    validated, readiness = gate.require_ready(
        complete_evidence
    )

    assert readiness.ready is True

    assert readiness.issue_count == 0

    assert validated.evidence_id == (
        complete_evidence.evidence_id
    )

    assert readiness.evidence_id == (
        validated.evidence_id
    )


def test_gate_preserves_baseline_shortages(
    complete_evidence,
    gate,
):

    validated, readiness = gate.require_ready(
        complete_evidence
    )

    assert readiness.ready is True

    assert validated.bed_projected_shortage == 2

    assert validated.staff_projected_shortage == 3


def test_gate_returns_independent_copy(
    complete_evidence,
    gate,
):

    validated, _ = gate.require_ready(
        complete_evidence
    )

    assert validated is not complete_evidence

    assert validated.bed_result is not (
        complete_evidence.bed_result
    )

    assert validated.staff_result is not (
        complete_evidence.staff_result
    )

    assert validated.equipment_snapshot is not (
        complete_evidence.equipment_snapshot
    )


def test_copy_mutation_does_not_modify_original(
    complete_evidence,
    gate,
):

    validated, _ = gate.require_ready(
        complete_evidence
    )

    validated.agent_input.context.expected_arrivals = 10

    assert (
        complete_evidence.agent_input.context.expected_arrivals
        == 3
    )


@pytest.mark.parametrize(
    "field,expected_code",
    [
        ("bed_result", "missing_bed_assessment"),
        ("staff_result", "missing_staff_assessment"),
        ("equipment_snapshot", "missing_equipment_snapshot"),
    ],
)
def test_missing_resource_blocks(
    complete_evidence,
    gate,
    field,
    expected_code,
):

    setattr(complete_evidence, field, None)

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ) as captured:

        gate.require_ready(complete_evidence)

    readiness = captured.value.readiness

    assert readiness.ready is False

    assert any(
        issue.code == expected_code
        for issue in readiness.issues
    )


def test_unknown_demand_scope_blocks(
    complete_evidence,
    gate,
):

    complete_evidence.agent_input.context.demand_scope = "unknown"

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ) as captured:

        gate.require_ready(complete_evidence)

    assert any(
        issue.code == "unknown_demand_scope"
        for issue in captured.value.readiness.issues
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_missing_forecast_provenance_blocks(
    complete_evidence,
    gate,
    resource,
):

    result = (
        complete_evidence.bed_result
        if resource == "bed"
        else complete_evidence.staff_result
    )

    result.assessment.forecast_generated_at = None

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ) as captured:

        gate.require_ready(complete_evidence)

    assert any(
        issue.code == "missing_required_timestamp"
        and issue.resource == resource
        for issue in captured.value.readiness.issues
    )


def test_stale_evidence_blocks(
    complete_evidence,
    gate,
):

    now = utc_now() + timedelta(seconds=301)

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ) as captured:

        gate.require_ready(
            complete_evidence,
            evaluated_at=now,
        )

    assert captured.value.readiness.ready is False

    assert any(
        issue.code == "stale_resource_snapshot"
        for issue in captured.value.readiness.issues
    )


def test_previous_readiness_does_not_bypass_gate(
    complete_evidence,
    gate,
):

    _, initial = gate.require_ready(
        complete_evidence
    )

    assert initial.ready is True

    later = (
        initial.evaluated_at
        + timedelta(seconds=301)
    )

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ):

        gate.require_ready(
            complete_evidence,
            evaluated_at=later,
        )


def test_mutated_evidence_is_revalidated(
    complete_evidence,
    gate,
):

    complete_evidence.agent_input.context.supplied_priority_references.extend(
        ["PRIORITY-001", "PRIORITY-001"]
    )

    with pytest.raises(
        InvalidResourceDataError
    ) as captured:

        gate.require_ready(complete_evidence)

    assert not isinstance(
        captured.value,
        EmergencyEvidenceNotReadyError,
    )


@pytest.mark.parametrize(
    "invalid_input",
    [None, {}, [], "invalid", 123],
)
def test_invalid_input_type_rejected(
    gate,
    invalid_input,
):

    with pytest.raises(
        InvalidResourceDataError
    ):

        gate.require_ready(invalid_input)


def test_custom_policy_respected(
    complete_evidence,
):

    gate = EmergencyEvidenceGate(
        policy=EmergencyFreshnessPolicy(
            max_resource_age_seconds=1,
        )
    )

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ):

        gate.require_ready(
            complete_evidence,
            evaluated_at=(
                utc_now() + timedelta(seconds=2)
            ),
        )


def test_naive_evaluation_timestamp_rejected(
    complete_evidence,
    gate,
):

    with pytest.raises(ValueError):

        gate.require_ready(
            complete_evidence,
            evaluated_at=utc_now().replace(
                tzinfo=None
            ),
        )


@pytest.mark.parametrize(
    "blocked",
    [False, True],
)
def test_gate_safety_flags(
    complete_evidence,
    gate,
    blocked,
):

    if blocked:

        complete_evidence.equipment_snapshot = None

        with pytest.raises(
            EmergencyEvidenceNotReadyError
        ) as captured:

            gate.require_ready(complete_evidence)

        readiness = captured.value.readiness

    else:

        _, readiness = gate.require_ready(
            complete_evidence
        )

    assert readiness.synthetic_only is True

    assert readiness.executable is False

    assert readiness.execution_performed is False

    assert readiness.resource_change_requires_approval is True

    assert readiness.backend_revalidation_required is True


def test_gate_preserves_original_evidence(
    complete_evidence,
    gate,
):

    before = complete_evidence.model_dump(
        mode="json"
    )

    gate.require_ready(complete_evidence)

    assert complete_evidence.model_dump(
        mode="json"
    ) == before


def test_blocked_error_code(
    complete_evidence,
    gate,
):

    complete_evidence.equipment_snapshot = None

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ) as captured:

        gate.require_ready(complete_evidence)

    assert captured.value.error_code == (
        "emergency_evidence_not_ready"
    )
