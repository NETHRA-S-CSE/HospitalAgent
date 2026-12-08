"""Tests for emergency nested evidence revalidation."""

import pytest

from pydantic import ValidationError

from agents.core.enums import EventType, StaffShift

from agents.core.models import HospitalEvent

from agents.core.emergency_models import (
    EmergencyContext,
    EmergencyAgentInput,
    EmergencyEvidence,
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


@pytest.fixture
def emergency_input():

    return EmergencyAgentInput(
        event=HospitalEvent(
            event_type=EventType.EMERGENCY_SURGE,
            department_code="ICU",
            description="Synthetic emergency surge.",
            forecast_hours=6,
        ),
        shift=StaffShift.DAY,
        context=EmergencyContext(
            expected_arrivals=4,
            demand_scope="included_in_forecast",
        ),
    )


@pytest.fixture
def equipment_snapshot():

    adapter = EquipmentResourceAdapter(
        MockEquipmentProvider()
    )

    return adapter.get_equipment_snapshot("ICU")


@pytest.fixture
def bed_result(emergency_input):

    agent = build_demo_bed_agent()

    return agent.run(emergency_input.event)


@pytest.fixture
def staff_result(emergency_input):

    agent = build_demo_staff_agent(
        scenario="feasible"
    )

    return agent.run(
        StaffAgentInput(
            event=emergency_input.event,
            shift=emergency_input.shift,
        )
    )


@pytest.fixture
def complete_evidence(
    emergency_input,
    bed_result,
    staff_result,
    equipment_snapshot,
):

    return EmergencyEvidence(
        agent_input=emergency_input,
        bed_result=bed_result,
        staff_result=staff_result,
        equipment_snapshot=equipment_snapshot,
    )


def test_complete_resource_evidence(complete_evidence):

    assert complete_evidence.has_all_resource_evidence is True

    assert complete_evidence.missing_resource_evidence == []


def test_complete_bed_shortage(complete_evidence):

    assert complete_evidence.bed_projected_shortage == 2


def test_complete_staff_shortage(complete_evidence):

    assert complete_evidence.staff_projected_shortage == 3


def test_complete_equipment_capacity(complete_evidence):

    snapshot = complete_evidence.equipment_snapshot

    assert snapshot.total_equipment == 3

    assert snapshot.available_equipment == 1


def test_complete_evidence_references(complete_evidence):

    references = complete_evidence.collect_evidence_refs()

    assert complete_evidence.bed_result.run_id in references

    assert complete_evidence.staff_result.run_id in references

    assert (
        complete_evidence.equipment_snapshot.snapshot_id
        in references
    )

    assert len(references) == len(set(references))


def test_complete_evidence_roundtrip(complete_evidence):

    restored = EmergencyEvidence.model_validate_json(
        complete_evidence.model_dump_json()
    )

    assert restored == complete_evidence


def test_validated_copy_preserves_values(complete_evidence):

    restored = complete_evidence.validated_copy()

    assert restored == complete_evidence

    assert restored is not complete_evidence


@pytest.mark.parametrize(
    "field_name",
    [
        "agent_input",
        "bed_result",
        "staff_result",
        "equipment_snapshot",
    ],
)
def test_validated_copy_reconstructs_nested_objects(
    complete_evidence,
    field_name,
):

    restored = complete_evidence.validated_copy()

    assert (
        getattr(restored, field_name)
        is not getattr(complete_evidence, field_name)
    )


def test_equipment_source_object_is_independent(
    emergency_input,
    equipment_snapshot,
):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
        equipment_snapshot=equipment_snapshot,
    )

    assert evidence.equipment_snapshot is not equipment_snapshot

    equipment_snapshot.category_summaries.clear()

    assert evidence.equipment_snapshot.total_equipment == 3

    assert len(
        evidence.equipment_snapshot.category_summaries
    ) == 2


def test_invalid_equipment_category_totals_rejected(
    emergency_input,
    equipment_snapshot,
):

    equipment_snapshot.category_summaries.clear()

    with pytest.raises(ValidationError):

        EmergencyEvidence(
            agent_input=emergency_input,
            equipment_snapshot=equipment_snapshot,
        )


def test_duplicate_equipment_categories_rejected(
    emergency_input,
    equipment_snapshot,
):

    equipment_snapshot.category_summaries.append(
        equipment_snapshot.category_summaries[0]
    )

    with pytest.raises(ValidationError):

        EmergencyEvidence(
            agent_input=emergency_input,
            equipment_snapshot=equipment_snapshot,
        )


@pytest.mark.parametrize(
    "invalid_reference",
    ["", "   "],
)
def test_blank_nested_priority_reference_rejected(
    emergency_input,
    invalid_reference,
):

    emergency_input.context.supplied_priority_references.append(
        invalid_reference
    )

    with pytest.raises(ValidationError):

        EmergencyEvidence(
            agent_input=emergency_input,
        )


def test_duplicate_nested_priority_references_rejected(
    emergency_input,
):

    emergency_input.context.supplied_priority_references.extend(
        ["PRIORITY-001", "PRIORITY-001"]
    )

    with pytest.raises(ValidationError):

        EmergencyEvidence(
            agent_input=emergency_input,
        )


def test_bed_reasoning_mutation_rejected(
    emergency_input,
    bed_result,
):

    bed_result.reasoning.evidence_refs.clear()

    with pytest.raises(ValidationError):

        EmergencyEvidence(
            agent_input=emergency_input,
            bed_result=bed_result,
        )


def test_staff_reasoning_mutation_rejected(
    emergency_input,
    staff_result,
):

    staff_result.reasoning.evidence_refs.clear()

    with pytest.raises(ValidationError):

        EmergencyEvidence(
            agent_input=emergency_input,
            staff_result=staff_result,
        )


def test_staff_role_mutation_rejected(
    emergency_input,
    staff_result,
):

    staff_result.assessment.role_assessments.clear()

    with pytest.raises(ValidationError):

        EmergencyEvidence(
            agent_input=emergency_input,
            staff_result=staff_result,
        )


def test_post_construction_mutation_rejected(
    complete_evidence,
):

    complete_evidence.equipment_snapshot.category_summaries.clear()

    with pytest.raises(ValidationError):

        complete_evidence.validated_copy()


def test_validated_copy_preserves_safety_flags(
    complete_evidence,
):

    restored = complete_evidence.validated_copy()

    assert restored.synthetic_only is True

    assert restored.executable is False

    assert restored.execution_performed is False

    assert restored.resource_change_requires_approval is True

    assert restored.backend_revalidation_required is True


def test_missing_resources_remain_optional(emergency_input):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
    )

    restored = evidence.validated_copy()

    assert restored.bed_result is None

    assert restored.staff_result is None

    assert restored.equipment_snapshot is None

    assert restored.has_all_resource_evidence is False
