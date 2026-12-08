"""Integration tests for explicit emergency context requirements."""

import pytest

from pydantic import ValidationError

from agents.core.models import HospitalEvent

from agents.core.emergency_models import (
    EmergencyContext,
    EmergencyAgentInput,
    EmergencyEvidence,
)

from agents.core.emergency_requirement_models import (
    EmergencyResourceRequirements,
    EmergencyStaffRequirement,
    EmergencyEquipmentRequirement,
)

from agents.core.staff_agent_models import StaffAgentInput

from agents.core.exceptions import InvalidResourceDataError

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
)


@pytest.fixture
def requirements():

    return EmergencyResourceRequirements(
        source_reference="SCENARIO-ICU-001",
        required_beds=3,
        staff_requirements=[
            {
                "role": "doctor",
                "required_staff": 1,
            },
            {
                "role": "nurse",
                "required_staff": 2,
            },
        ],
        equipment_requirements=[
            {
                "category": "ventilator",
                "required_equipment": 1,
            },
        ],
    )


def make_context(requirements=None, **overrides):

    payload = {
        "expected_arrivals": 4,
        "demand_scope": "additional_to_forecast",
        "resource_requirements": requirements,
    }

    payload.update(overrides)

    return EmergencyContext(**payload)


def make_evidence(context, complete=False):

    event = HospitalEvent(
        event_type="emergency_surge",
        department_code="ICU",
        description="Synthetic requirements integration test.",
        forecast_hours=6,
    )

    payload = {
        "agent_input": EmergencyAgentInput(
            event=event,
            shift="day",
            context=context,
        ),
    }

    if complete:

        payload["bed_result"] = (
            build_demo_bed_agent().run(event)
        )

        payload["staff_result"] = (
            build_demo_staff_agent().run(
                StaffAgentInput(
                    event=event,
                    shift="day",
                )
            )
        )

        payload["equipment_snapshot"] = (
            EquipmentResourceAdapter(
                MockEquipmentProvider()
            ).get_equipment_snapshot("ICU")
        )

    return EmergencyEvidence(**payload)


def test_legacy_context_remains_valid():

    context = EmergencyContext(
        expected_arrivals=3,
        demand_scope="included_in_forecast",
    )

    assert context.resource_requirements is None

    assert context.has_resource_requirements is False

    assert context.has_complete_resource_requirements is False

    assert context.missing_requirement_dimensions == [
        "beds", "staff", "equipment"
    ]


def test_complete_requirements(requirements):

    context = make_context(requirements)

    assert context.has_resource_requirements is True

    assert context.has_complete_resource_requirements is True

    assert context.missing_requirement_dimensions == []


def test_dictionary_requirements(requirements):

    context = make_context(
        requirements.model_dump(mode="python")
    )

    assert isinstance(
        context.resource_requirements,
        EmergencyResourceRequirements,
    )

    assert context.resource_requirements.required_beds == 3


@pytest.mark.parametrize(
    "field,dimension",
    [
        ("required_beds", "beds"),
        ("staff_requirements", "staff"),
        ("equipment_requirements", "equipment"),
    ],
)
def test_partial_requirements(
    requirements,
    field,
    dimension,
):

    setattr(requirements, field, None)

    context = make_context(requirements)

    assert context.has_resource_requirements is True

    assert context.has_complete_resource_requirements is False

    assert context.missing_requirement_dimensions == [
        dimension
    ]


def test_explicit_zero_requirements():

    context = make_context(
        EmergencyResourceRequirements(
            source_reference="SCENARIO-ZERO",
            required_beds=0,
            staff_requirements=[],
            equipment_requirements=[],
        )
    )

    assert context.has_complete_resource_requirements is True

    assert context.resource_requirements.required_beds == 0

    assert context.resource_requirements.total_required_staff == 0

    assert context.resource_requirements.total_required_equipment == 0


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
        "unknown",
    ],
)
def test_scope_preserved(requirements, scope):

    context = make_context(
        requirements,
        demand_scope=scope,
    )

    assert context.demand_scope == scope

    assert context.has_complete_resource_requirements is True


@pytest.mark.parametrize("arrivals", [0, 1, 4, 100])
def test_requirements_not_inferred_from_arrivals(
    requirements,
    arrivals,
):

    context = make_context(
        requirements,
        expected_arrivals=arrivals,
    )

    assert context.resource_requirements.required_beds == 3

    assert context.resource_requirements.total_required_staff == 3


def test_context_copies_supplied_requirements(requirements):

    context = make_context(requirements)

    assert context.resource_requirements is not requirements

    requirements.required_beds = 10

    assert context.resource_requirements.required_beds == 3


def test_context_assignment_preserves_nested_types(requirements):

    context = make_context(requirements)

    context.expected_arrivals = 10

    assert isinstance(
        context.resource_requirements,
        EmergencyResourceRequirements,
    )

    assert isinstance(
        context.resource_requirements.staff_requirements[0],
        EmergencyStaffRequirement,
    )

    assert isinstance(
        context.resource_requirements.equipment_requirements[0],
        EmergencyEquipmentRequirement,
    )


def test_requirements_removal_and_restoration(requirements):

    context = make_context(requirements)

    context.resource_requirements = None

    assert context.has_resource_requirements is False

    context.resource_requirements = requirements

    assert context.has_complete_resource_requirements is True


def test_invalid_requirements_rejected():

    with pytest.raises(ValidationError):

        make_context(
            {
                "source_reference": "SCENARIO-INVALID",
                "required_beds": -1,
            }
        )


def test_corrupted_requirements_rejected(requirements):

    requirements.staff_requirements.append(
        EmergencyStaffRequirement(
            role="doctor",
            required_staff=3,
        )
    )

    with pytest.raises(ValidationError):

        make_context(requirements)


def test_context_json_round_trip(requirements):

    context = make_context(requirements)

    restored = EmergencyContext.model_validate_json(
        context.model_dump_json()
    )

    assert restored.model_dump(mode="json") == (
        context.model_dump(mode="json")
    )


def test_evidence_includes_requirements_reference(requirements):

    evidence = make_evidence(
        make_context(requirements)
    )

    references = evidence.collect_evidence_refs()

    assert requirements.requirements_id in references

    assert references.count(
        requirements.requirements_id
    ) == 1


def test_legacy_evidence_references_unchanged():

    context = make_context()

    evidence = make_evidence(context)

    assert evidence.collect_evidence_refs() == [
        context.context_id
    ]


def test_duplicate_context_and_requirements_ids(requirements):

    context = make_context(
        requirements,
        context_id=requirements.requirements_id,
    )

    with pytest.raises(ValidationError):

        make_evidence(context)


def test_evidence_json_round_trip(requirements):

    evidence = make_evidence(
        make_context(requirements)
    )

    restored = EmergencyEvidence.model_validate_json(
        evidence.model_dump_json()
    )

    assert restored.model_dump(mode="json") == (
        evidence.model_dump(mode="json")
    )


def test_evidence_validated_copy_is_independent(requirements):

    evidence = make_evidence(
        make_context(requirements)
    )

    copied = evidence.validated_copy()

    copied.agent_input.context.resource_requirements.required_beds = 20

    assert (
        evidence.agent_input.context.resource_requirements.required_beds
        == 3
    )


def test_evidence_copy_rejects_mutated_requirements(requirements):

    evidence = make_evidence(
        make_context(requirements)
    )

    evidence.agent_input.context.resource_requirements.staff_requirements.append(
        EmergencyStaffRequirement(
            role="doctor",
            required_staff=5,
        )
    )

    with pytest.raises(ValidationError):

        evidence.validated_copy()


def test_gate_preserves_requirements(requirements):

    evidence = make_evidence(
        make_context(requirements),
        complete=True,
    )

    validated, readiness = (
        EmergencyEvidenceGate().require_ready(evidence)
    )

    assert readiness.ready is True

    assert requirements.requirements_id in readiness.evidence_refs

    assert validated.agent_input.context.resource_requirements.required_beds == 3

    assert validated.bed_projected_shortage == 2

    assert validated.staff_projected_shortage == 3


def test_gate_rejects_corrupted_requirements(requirements):

    evidence = make_evidence(
        make_context(requirements),
        complete=True,
    )

    evidence.agent_input.context.resource_requirements.equipment_requirements.append(
        EmergencyEquipmentRequirement(
            category="ventilator",
            required_equipment=4,
        )
    )

    with pytest.raises(InvalidResourceDataError):

        EmergencyEvidenceGate().require_ready(evidence)


def test_gate_does_not_mutate_original(requirements):

    evidence = make_evidence(
        make_context(requirements),
        complete=True,
    )

    before = evidence.model_dump(mode="json")

    EmergencyEvidenceGate().require_ready(evidence)

    assert evidence.model_dump(mode="json") == before


def test_evidence_safety_flags(requirements):

    evidence = make_evidence(
        make_context(requirements)
    )

    assert evidence.synthetic_only is True

    assert evidence.executable is False

    assert evidence.execution_performed is False

    assert evidence.resource_change_requires_approval is True

    assert evidence.backend_revalidation_required is True
