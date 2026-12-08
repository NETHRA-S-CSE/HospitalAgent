"""Tests for combined emergency equipment evidence."""

import pytest

from pydantic import ValidationError

from agents.core.enums import (
    DataSource,
    EventType,
    StaffShift,
)

from agents.core.models import HospitalEvent

from agents.core.emergency_models import (
    EmergencyContext,
    EmergencyAgentInput,
    EmergencyEvidence,
)

from agents.core.equipment_models import (
    EquipmentCapacitySnapshot,
)

from agents.tools.mock_equipment_provider import (
    MockEquipmentProvider,
)

from agents.tools.equipment_resource_adapter import (
    EquipmentResourceAdapter,
)


@pytest.fixture
def emergency_input():

    event = HospitalEvent(
        event_type=EventType.EMERGENCY_SURGE,
        department_code="ICU",
        description="Synthetic emergency surge.",
        forecast_hours=6,
    )

    context = EmergencyContext(
        expected_arrivals=4,
        demand_scope="included_in_forecast",
    )

    return EmergencyAgentInput(
        event=event,
        shift=StaffShift.DAY,
        context=context,
    )


@pytest.fixture
def equipment_adapter():

    return EquipmentResourceAdapter(
        MockEquipmentProvider()
    )


@pytest.fixture
def equipment_snapshot(equipment_adapter):

    return equipment_adapter.get_equipment_snapshot(
        "ICU"
    )


@pytest.fixture
def combined_evidence(
    emergency_input,
    equipment_snapshot,
):

    return EmergencyEvidence(
        agent_input=emergency_input,
        equipment_snapshot=equipment_snapshot,
    )


def test_equipment_snapshot_optional(emergency_input):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
    )

    assert evidence.equipment_snapshot is None


def test_missing_equipment_evidence(emergency_input):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
    )

    assert evidence.has_equipment_evidence is False


def test_equipment_evidence_present(combined_evidence):

    assert combined_evidence.has_equipment_evidence is True


def test_equipment_snapshot_type(combined_evidence):

    assert isinstance(
        combined_evidence.equipment_snapshot,
        EquipmentCapacitySnapshot,
    )


def test_equipment_snapshot_department(combined_evidence):

    assert (
        combined_evidence.equipment_snapshot.department_code
        == "ICU"
    )


def test_equipment_snapshot_total(combined_evidence):

    assert (
        combined_evidence.equipment_snapshot.total_equipment
        == 3
    )


def test_equipment_snapshot_available(combined_evidence):

    assert (
        combined_evidence.equipment_snapshot.available_equipment
        == 1
    )


def test_equipment_snapshot_in_use(combined_evidence):

    assert (
        combined_evidence.equipment_snapshot.in_use_equipment
        == 2
    )


def test_equipment_reference_included(combined_evidence):

    references = combined_evidence.collect_evidence_refs()

    assert (
        combined_evidence.equipment_snapshot.snapshot_id
        in references
    )


def test_equipment_reference_included_once(combined_evidence):

    references = combined_evidence.collect_evidence_refs()

    snapshot_id = (
        combined_evidence.equipment_snapshot.snapshot_id
    )

    assert references.count(snapshot_id) == 1


def test_context_reference_preserved(combined_evidence):

    references = combined_evidence.collect_evidence_refs()

    assert (
        combined_evidence.agent_input.context.context_id
        in references
    )


def test_reference_order(combined_evidence):

    references = combined_evidence.collect_evidence_refs()

    assert references[0] == (
        combined_evidence.agent_input.context.context_id
    )

    assert references[-1] == (
        combined_evidence.equipment_snapshot.snapshot_id
    )


def test_references_are_unique(combined_evidence):

    references = combined_evidence.collect_evidence_refs()

    assert len(references) == len(set(references))


@pytest.mark.parametrize(
    "department",
    ["ER", "MED", "SURG", "PED"],
)
def test_equipment_department_mismatch(
    emergency_input,
    equipment_adapter,
    department,
):

    snapshot = equipment_adapter.get_equipment_snapshot(
        department
    )

    with pytest.raises(ValidationError):

        EmergencyEvidence(
            agent_input=emergency_input,
            equipment_snapshot=snapshot,
        )


def test_duplicate_context_and_equipment_reference(
    emergency_input,
    equipment_snapshot,
):

    snapshot_data = equipment_snapshot.model_dump()

    snapshot_data["snapshot_id"] = (
        emergency_input.context.context_id
    )

    duplicate_snapshot = (
        EquipmentCapacitySnapshot.model_validate(
            snapshot_data
        )
    )

    with pytest.raises(ValidationError):

        EmergencyEvidence(
            agent_input=emergency_input,
            equipment_snapshot=duplicate_snapshot,
        )


def test_confirmed_empty_equipment(emergency_input):

    snapshot = EquipmentCapacitySnapshot(
        department_code="ICU",
        total_equipment=0,
        category_summaries=[],
        data_source=DataSource.SYNTHETIC_MOCK,
    )

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
        equipment_snapshot=snapshot,
    )

    assert evidence.has_equipment_evidence is True

    assert evidence.equipment_snapshot.total_equipment == 0

    assert (
        evidence.equipment_snapshot.availability_rate
        is None
    )


def test_missing_equipment_not_treated_as_zero(
    emergency_input,
):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
    )

    assert evidence.equipment_snapshot is None

    assert evidence.has_equipment_evidence is False


def test_missing_resource_evidence_includes_equipment(
    emergency_input,
):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
    )

    assert (
        "equipment_snapshot"
        in evidence.missing_resource_evidence
    )


def test_present_equipment_not_marked_missing(
    combined_evidence,
):

    assert (
        "equipment_snapshot"
        not in combined_evidence.missing_resource_evidence
    )


def test_missing_bed_evidence_preserved(
    combined_evidence,
):

    assert (
        "bed_assessment"
        in combined_evidence.missing_resource_evidence
    )


def test_missing_staff_evidence_preserved(
    combined_evidence,
):

    assert (
        "staff_assessment"
        in combined_evidence.missing_resource_evidence
    )


def test_legacy_missing_evidence_unchanged(
    emergency_input,
):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
    )

    assert "equipment_snapshot" not in evidence.missing_evidence


def test_missing_resource_list_independent(
    combined_evidence,
):

    missing = combined_evidence.missing_resource_evidence

    missing.clear()

    assert (
        "bed_assessment"
        in combined_evidence.missing_resource_evidence
    )


def test_equipment_alone_is_not_complete_evidence(
    combined_evidence,
):

    assert combined_evidence.has_all_resource_evidence is False


def test_no_resources_is_not_complete_evidence(
    emergency_input,
):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
    )

    assert evidence.has_all_resource_evidence is False


def test_equipment_json_serialization(combined_evidence):

    data = combined_evidence.model_dump(mode="json")

    assert data["equipment_snapshot"]["department_code"] == "ICU"

    assert data["equipment_snapshot"]["total_equipment"] == 3


def test_equipment_json_roundtrip(combined_evidence):

    restored = EmergencyEvidence.model_validate_json(
        combined_evidence.model_dump_json()
    )

    assert restored == combined_evidence

    assert restored.has_equipment_evidence is True


def test_missing_equipment_json_roundtrip(emergency_input):

    evidence = EmergencyEvidence(
        agent_input=emergency_input,
    )

    restored = EmergencyEvidence.model_validate_json(
        evidence.model_dump_json()
    )

    assert restored.equipment_snapshot is None


def test_combined_evidence_safety_flags(combined_evidence):

    assert combined_evidence.synthetic_only is True

    assert combined_evidence.executable is False

    assert combined_evidence.execution_performed is False

    assert (
        combined_evidence.resource_change_requires_approval
        is True
    )

    assert (
        combined_evidence.backend_revalidation_required
        is True
    )


def test_equipment_safety_flags(combined_evidence):

    snapshot = combined_evidence.equipment_snapshot

    assert snapshot.synthetic_only is True

    assert snapshot.executable is False

    assert snapshot.execution_performed is False

    assert snapshot.resource_change_requires_approval is True

    assert snapshot.backend_revalidation_required is True


def test_invalid_equipment_payload(emergency_input):

    with pytest.raises(ValidationError):

        EmergencyEvidence(
            agent_input=emergency_input,
            equipment_snapshot={
                "department_code": "ICU",
                "total_equipment": -1,
            },
        )


def test_unknown_demand_scope_remains_missing(
    emergency_input,
    equipment_snapshot,
):

    data = emergency_input.model_dump()

    data["context"]["demand_scope"] = "unknown"

    updated_input = EmergencyAgentInput.model_validate(
        data
    )

    evidence = EmergencyEvidence(
        agent_input=updated_input,
        equipment_snapshot=equipment_snapshot,
    )

    assert (
        "emergency_demand_scope"
        in evidence.missing_resource_evidence
    )


def test_equipment_does_not_invent_bed_shortage(
    combined_evidence,
):

    assert combined_evidence.bed_projected_shortage is None


def test_equipment_does_not_invent_staff_shortage(
    combined_evidence,
):

    assert combined_evidence.staff_projected_shortage is None
