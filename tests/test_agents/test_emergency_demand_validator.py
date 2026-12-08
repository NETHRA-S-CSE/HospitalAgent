"""Tests for cross-evidence emergency demand validation."""

import pytest

from agents.core.models import HospitalEvent

from agents.core.emergency_models import (
    EmergencyContext,
    EmergencyAgentInput,
    EmergencyEvidence,
)

from agents.core.emergency_requirement_models import (
    EmergencyResourceRequirements,
    EmergencyStaffRequirement,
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
    EmergencyEvidenceNotReadyError,
)

from agents.tools.emergency_demand_validator import (
    EmergencyDemandValidator,
)


def make_evidence(
    scope="included_in_forecast",
    beds=3,
    staff=None,
    equipment=None,
):

    event = HospitalEvent(
        event_type="emergency_surge",
        department_code="ICU",
        description="Synthetic cross-evidence validation.",
        forecast_hours=6,
    )

    if staff is None:

        staff = [
            {"role": "doctor", "required_staff": 1},
            {"role": "nurse", "required_staff": 2},
        ]

    if equipment is None:

        equipment = [
            {
                "category": "ventilator",
                "required_equipment": 1,
            },
            {
                "category": "patient_monitor",
                "required_equipment": 2,
            },
        ]

    requirements = EmergencyResourceRequirements(
        source_reference="SCENARIO-CROSS-EVIDENCE",
        required_beds=beds,
        staff_requirements=staff,
        equipment_requirements=equipment,
    )

    context = EmergencyContext(
        expected_arrivals=4,
        demand_scope=scope,
        resource_requirements=requirements,
    )

    return EmergencyEvidence(
        agent_input=EmergencyAgentInput(
            event=event,
            shift="day",
            context=context,
        ),
        bed_result=build_demo_bed_agent().run(event),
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


def test_included_demand_valid():

    evidence = make_evidence()

    validated, readiness, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    assert readiness.ready is True

    assert resolved.incremental_bed_demand == 0

    assert resolved.total_incremental_staff_demand == 0

    assert validated.bed_projected_shortage == 2

    assert validated.staff_projected_shortage == 3


def test_additional_demand_valid():

    evidence = make_evidence(
        scope="additional_to_forecast",
    )

    _, readiness, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    assert readiness.ready is True

    assert resolved.incremental_bed_demand == 3

    assert resolved.total_incremental_staff_demand == 3


@pytest.mark.parametrize("beds", [4, 5, 100])
def test_included_bed_demand_exceeds_forecast(beds):

    evidence = make_evidence(beds=beds)

    with pytest.raises(
        InvalidResourceDataError,
        match="bed requirements exceed",
    ):

        EmergencyDemandValidator().validate(evidence)


@pytest.mark.parametrize("beds", [0, 1, 2, 3])
def test_included_bed_demand_within_forecast(beds):

    evidence = make_evidence(beds=beds)

    _, _, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    assert resolved.incremental_bed_demand == 0


@pytest.mark.parametrize(
    "role,quantity",
    [
        ("doctor", 3),
        ("nurse", 4),
        ("support", 1),
    ],
)
def test_included_staff_exceeds_forecast(role, quantity):

    evidence = make_evidence(
        staff=[
            {
                "role": role,
                "required_staff": quantity,
            },
        ],
    )

    with pytest.raises(
        InvalidResourceDataError,
        match="staff requirements exceed",
    ):

        EmergencyDemandValidator().validate(evidence)


@pytest.mark.parametrize(
    "role,quantity",
    [
        ("doctor", 2),
        ("nurse", 3),
        ("support", 0),
    ],
)
def test_included_staff_at_forecast_boundary(
    role,
    quantity,
):

    evidence = make_evidence(
        staff=[
            {
                "role": role,
                "required_staff": quantity,
            },
        ],
    )

    _, _, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    assert resolved.total_incremental_staff_demand == 0


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_missing_baseline_role_blocked(scope):

    evidence = make_evidence(
        scope=scope,
        staff=[
            {
                "role": "specialist_unknown",
                "required_staff": 1,
            },
        ],
    )

    with pytest.raises(
        InvalidResourceDataError,
        match="Missing baseline staff forecast",
    ):

        EmergencyDemandValidator().validate(evidence)


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_unknown_role_with_zero_requirement(scope):

    evidence = make_evidence(
        scope=scope,
        staff=[
            {
                "role": "specialist_unknown",
                "required_staff": 0,
            },
        ],
    )

    _, readiness, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    assert readiness.ready is True

    assert resolved.total_incremental_staff_demand == 0


def test_additional_beds_can_exceed_baseline():

    evidence = make_evidence(
        scope="additional_to_forecast",
        beds=100,
    )

    _, _, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    assert resolved.incremental_bed_demand == 100


def test_additional_staff_can_exceed_baseline():

    evidence = make_evidence(
        scope="additional_to_forecast",
        staff=[
            {
                "role": "nurse",
                "required_staff": 100,
            },
        ],
    )

    _, _, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    assert resolved.total_incremental_staff_demand == 100


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_equipment_shortage_does_not_block_validation(scope):

    evidence = make_evidence(
        scope=scope,
        equipment=[
            {
                "category": "ventilator",
                "required_equipment": 100,
            },
        ],
    )

    _, readiness, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    assert readiness.ready is True

    assert (
        resolved.explicit_equipment_demand[0].required_equipment
        == 100
    )


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_zero_requirements(scope):

    evidence = make_evidence(
        scope=scope,
        beds=0,
        staff=[],
        equipment=[],
    )

    _, readiness, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    assert readiness.ready is True

    assert resolved.incremental_bed_demand == 0

    assert resolved.total_incremental_staff_demand == 0

    assert resolved.explicit_equipment_demand == []


def test_unknown_scope_blocked():

    evidence = make_evidence(scope="unknown")

    with pytest.raises(EmergencyEvidenceNotReadyError):

        EmergencyDemandValidator().validate(evidence)


def test_missing_requirements_blocked():

    evidence = make_evidence()

    evidence.agent_input.context.resource_requirements = None

    with pytest.raises(InvalidResourceDataError):

        EmergencyDemandValidator().validate(evidence)


@pytest.mark.parametrize(
    "field",
    [
        "required_beds",
        "staff_requirements",
        "equipment_requirements",
    ],
)
def test_partial_requirements_blocked(field):

    evidence = make_evidence()

    setattr(
        evidence.agent_input.context.resource_requirements,
        field,
        None,
    )

    with pytest.raises(InvalidResourceDataError):

        EmergencyDemandValidator().validate(evidence)


@pytest.mark.parametrize(
    "field",
    [
        "bed_result",
        "staff_result",
        "equipment_snapshot",
    ],
)
def test_missing_resource_evidence_blocked(field):

    evidence = make_evidence()

    setattr(evidence, field, None)

    with pytest.raises(EmergencyEvidenceNotReadyError):

        EmergencyDemandValidator().validate(evidence)


def test_corrupted_requirements_blocked():

    evidence = make_evidence()

    evidence.agent_input.context.resource_requirements.staff_requirements.append(
        EmergencyStaffRequirement(
            role="doctor",
            required_staff=1,
        )
    )

    with pytest.raises(InvalidResourceDataError):

        EmergencyDemandValidator().validate(evidence)


def test_provenance_consistent():

    evidence = make_evidence()

    validated, readiness, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    context = validated.agent_input.context

    assert readiness.evidence_id == validated.evidence_id

    assert resolved.context_id == context.context_id

    assert (
        resolved.requirements_id
        == context.resource_requirements.requirements_id
    )

    assert resolved.requirements_id in readiness.evidence_refs


def test_input_not_mutated():

    evidence = make_evidence()

    before = evidence.model_dump(mode="json")

    EmergencyDemandValidator().validate(evidence)

    assert evidence.model_dump(mode="json") == before


def test_validated_evidence_is_independent():

    evidence = make_evidence()

    validated, _, _ = (
        EmergencyDemandValidator().validate(evidence)
    )

    validated.agent_input.context.expected_arrivals = 100

    assert evidence.agent_input.context.expected_arrivals == 4


def test_resolution_is_independent():

    evidence = make_evidence(
        scope="additional_to_forecast",
    )

    validated, _, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    resolved.incremental_staff_demand[0].required_staff = 20

    assert (
        validated.agent_input.context.resource_requirements
        .staff_requirements[0].required_staff
        == 1
    )


def test_safety_flags():

    evidence = make_evidence()

    validated, readiness, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    for result in (validated, readiness, resolved):

        assert result.synthetic_only is True

        assert result.executable is False

        assert result.execution_performed is False

        assert result.resource_change_requires_approval is True

        assert result.backend_revalidation_required is True
