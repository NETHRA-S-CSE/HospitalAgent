"""Regression tests for assignment-safe emergency evidence."""

import pytest

from pydantic import ValidationError

from agents.core.models import HospitalEvent

from agents.core.emergency_models import (
    EmergencyAgentInput,
    EmergencyContext,
    EmergencyEvidence,
)

from agents.core.bed_agent_models import (
    BedAgentResult,
)

from agents.core.staff_agent_models import (
    StaffAgentInput,
    StaffAgentResult,
)

from agents.core.equipment_models import (
    EquipmentCapacitySnapshot,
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


RESOURCE_FIELDS = [
    "bed_result",
    "staff_result",
    "equipment_snapshot",
]


@pytest.fixture
def evidence():

    event = HospitalEvent(
        event_type="emergency_surge",
        department_code="ICU",
        description="Synthetic assignment regression test.",
        forecast_hours=6,
    )

    return EmergencyEvidence(
        agent_input=EmergencyAgentInput(
            event=event,
            shift="day",
            context=EmergencyContext(
                expected_arrivals=3,
                demand_scope="included_in_forecast",
            ),
        ),
        bed_result=build_demo_bed_agent().run(
            event
        ),
        staff_result=build_demo_staff_agent().run(
            StaffAgentInput(
                event=event,
                shift="day",
            )
        ),
        equipment_snapshot=EquipmentResourceAdapter(
            MockEquipmentProvider()
        ).get_equipment_snapshot("ICU"),
    )


def assert_nested_types(evidence):

    assert isinstance(
        evidence.agent_input,
        EmergencyAgentInput,
    )

    assert isinstance(
        evidence.agent_input.event,
        HospitalEvent,
    )

    assert isinstance(
        evidence.agent_input.context,
        EmergencyContext,
    )

    expected_types = {
        "bed_result": BedAgentResult,
        "staff_result": StaffAgentResult,
        "equipment_snapshot": EquipmentCapacitySnapshot,
    }

    for field, expected_type in expected_types.items():

        value = getattr(evidence, field)

        if value is not None:

            assert isinstance(
                value,
                expected_type,
            )


@pytest.mark.parametrize("field", RESOURCE_FIELDS)
def test_optional_resource_removal_preserves_types(
    evidence,
    field,
):

    setattr(evidence, field, None)

    assert getattr(evidence, field) is None

    assert_nested_types(evidence)


@pytest.mark.parametrize("field", RESOURCE_FIELDS)
def test_optional_resource_restoration(
    evidence,
    field,
):

    original = getattr(evidence, field)

    setattr(evidence, field, None)

    setattr(evidence, field, original)

    assert_nested_types(evidence)

    _, readiness = EmergencyEvidenceGate().require_ready(
        evidence
    )

    assert readiness.ready is True


@pytest.mark.parametrize("field", RESOURCE_FIELDS)
def test_unrelated_evidence_values_preserved(
    evidence,
    field,
):

    before = evidence.model_dump(mode="json")

    setattr(evidence, field, None)

    after = evidence.model_dump(mode="json")

    before[field] = None

    assert after == before


@pytest.mark.parametrize("field", RESOURCE_FIELDS)
def test_assignment_remains_serializable(
    evidence,
    field,
):

    setattr(evidence, field, None)

    restored = EmergencyEvidence.model_validate_json(
        evidence.model_dump_json()
    )

    assert_nested_types(restored)

    assert restored.model_dump(mode="json") == (
        evidence.model_dump(mode="json")
    )


@pytest.mark.parametrize("field", RESOURCE_FIELDS)
def test_missing_resource_still_blocks_gate(
    evidence,
    field,
):

    setattr(evidence, field, None)

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ):

        EmergencyEvidenceGate().require_ready(
            evidence
        )


def test_sequential_resource_assignments(evidence):

    for field in RESOURCE_FIELDS:

        setattr(evidence, field, None)

        assert_nested_types(evidence)

    assert evidence.has_all_resource_evidence is False

    assert evidence.bed_result is None

    assert evidence.staff_result is None

    assert evidence.equipment_snapshot is None


def test_invalid_resource_assignment_rejected(evidence):

    with pytest.raises(ValidationError):

        evidence.equipment_snapshot = {
            "invalid_field": True,
        }


def test_corrupted_nested_model_rejected(evidence):

    evidence.agent_input.context.supplied_priority_references.extend(
        ["PRIORITY-001", "PRIORITY-001"]
    )

    with pytest.raises(ValidationError):

        evidence.validated_copy()


def test_construction_revalidates_nested_model(evidence):

    evidence.agent_input.context.supplied_priority_references.extend(
        ["PRIORITY-001", "PRIORITY-001"]
    )

    with pytest.raises(ValidationError):

        EmergencyEvidence(
            agent_input=evidence.agent_input,
            bed_result=evidence.bed_result,
            staff_result=evidence.staff_result,
            equipment_snapshot=evidence.equipment_snapshot,
        )


def test_validated_copy_preserves_nested_types(evidence):

    copied = evidence.validated_copy()

    assert_nested_types(copied)

    assert copied is not evidence

    assert copied.agent_input is not evidence.agent_input

    assert copied.model_dump(mode="json") == (
        evidence.model_dump(mode="json")
    )
