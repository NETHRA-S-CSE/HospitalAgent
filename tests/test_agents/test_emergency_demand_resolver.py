"""Tests for deterministic emergency demand resolution."""

import pytest

from pydantic import ValidationError

from agents.core.emergency_models import EmergencyContext

from agents.core.emergency_requirement_models import (
    EmergencyResourceRequirements,
    EmergencyStaffRequirement,
)

from agents.core.emergency_demand_models import (
    ResolvedEmergencyDemand,
)

from agents.core.exceptions import InvalidResourceDataError

from agents.tools.emergency_demand_resolver import (
    EmergencyDemandResolver,
)


@pytest.fixture
def requirements():

    return EmergencyResourceRequirements(
        source_reference="SCENARIO-ICU-001",
        required_beds=3,
        staff_requirements=[
            {"role": "doctor", "required_staff": 1},
            {"role": "nurse", "required_staff": 2},
        ],
        equipment_requirements=[
            {
                "category": "ventilator",
                "required_equipment": 1,
            },
            {
                "category": "patient_monitor",
                "required_equipment": 2,
            },
        ],
    )


def make_context(requirements=None, scope="additional_to_forecast"):

    return EmergencyContext(
        expected_arrivals=4,
        demand_scope=scope,
        resource_requirements=requirements,
    )


def test_additional_bed_demand(requirements):

    result = EmergencyDemandResolver().resolve(
        make_context(requirements)
    )

    assert result.incremental_bed_demand == 3


def test_additional_staff_demand(requirements):

    result = EmergencyDemandResolver().resolve(
        make_context(requirements)
    )

    assert result.total_incremental_staff_demand == 3

    assert {
        item.role: item.required_staff
        for item in result.incremental_staff_demand
    } == {"doctor": 1, "nurse": 2}


def test_included_bed_demand_not_added(requirements):

    result = EmergencyDemandResolver().resolve(
        make_context(
            requirements,
            "included_in_forecast",
        )
    )

    assert result.incremental_bed_demand == 0


def test_included_staff_demand_not_added(requirements):

    result = EmergencyDemandResolver().resolve(
        make_context(
            requirements,
            "included_in_forecast",
        )
    )

    assert result.total_incremental_staff_demand == 0

    assert {
        item.role: item.required_staff
        for item in result.incremental_staff_demand
    } == {"doctor": 0, "nurse": 0}


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_equipment_demand_preserved(requirements, scope):

    result = EmergencyDemandResolver().resolve(
        make_context(requirements, scope)
    )

    assert {
        item.category: item.required_equipment
        for item in result.explicit_equipment_demand
    } == {
        "ventilator": 1,
        "patient_monitor": 2,
    }


def test_unknown_scope_blocked(requirements):

    with pytest.raises(InvalidResourceDataError):

        EmergencyDemandResolver().resolve(
            make_context(requirements, "unknown")
        )


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_missing_requirements_blocked(scope):

    with pytest.raises(InvalidResourceDataError):

        EmergencyDemandResolver().resolve(
            make_context(None, scope)
        )


@pytest.mark.parametrize(
    "field",
    [
        "required_beds",
        "staff_requirements",
        "equipment_requirements",
    ],
)
@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_partial_requirements_blocked(
    requirements,
    field,
    scope,
):

    setattr(requirements, field, None)

    with pytest.raises(InvalidResourceDataError):

        EmergencyDemandResolver().resolve(
            make_context(requirements, scope)
        )


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_explicit_zero_requirements(scope):

    requirements = EmergencyResourceRequirements(
        source_reference="SCENARIO-ZERO",
        required_beds=0,
        staff_requirements=[],
        equipment_requirements=[],
    )

    result = EmergencyDemandResolver().resolve(
        make_context(requirements, scope)
    )

    assert result.incremental_bed_demand == 0

    assert result.total_incremental_staff_demand == 0

    assert result.explicit_equipment_demand == []


@pytest.mark.parametrize("arrivals", [0, 1, 4, 100])
def test_arrivals_do_not_generate_demand(
    requirements,
    arrivals,
):

    context = make_context(requirements)

    context.expected_arrivals = arrivals

    result = EmergencyDemandResolver().resolve(context)

    assert result.incremental_bed_demand == 3

    assert result.total_incremental_staff_demand == 3


def test_provenance_preserved(requirements):

    context = make_context(requirements)

    result = EmergencyDemandResolver().resolve(context)

    assert result.context_id == context.context_id

    assert result.requirements_id == requirements.requirements_id

    assert result.source_reference == requirements.source_reference


def test_input_not_mutated(requirements):

    context = make_context(
        requirements,
        "included_in_forecast",
    )

    before = context.model_dump(mode="json")

    EmergencyDemandResolver().resolve(context)

    assert context.model_dump(mode="json") == before


def test_result_independent_of_input(requirements):

    context = make_context(requirements)

    result = EmergencyDemandResolver().resolve(context)

    result.incremental_staff_demand[0].required_staff = 10

    assert (
        context.resource_requirements
        .staff_requirements[0].required_staff
        == 1
    )


def test_corrupted_requirements_blocked(requirements):

    context = make_context(requirements)

    context.resource_requirements.staff_requirements.append(
        EmergencyStaffRequirement(
            role="doctor",
            required_staff=4,
        )
    )

    with pytest.raises(InvalidResourceDataError):

        EmergencyDemandResolver().resolve(context)


@pytest.mark.parametrize("value", [None, {}, "invalid", 123])
def test_invalid_context_type(value):

    with pytest.raises(InvalidResourceDataError):

        EmergencyDemandResolver().resolve(value)


def test_json_round_trip(requirements):

    result = EmergencyDemandResolver().resolve(
        make_context(requirements)
    )

    restored = ResolvedEmergencyDemand.model_validate_json(
        result.model_dump_json()
    )

    assert restored.model_dump(mode="json") == (
        result.model_dump(mode="json")
    )


def test_included_bed_increment_rejected(requirements):

    result = EmergencyDemandResolver().resolve(
        make_context(requirements, "included_in_forecast")
    )

    payload = result.model_dump(mode="python")

    payload["incremental_bed_demand"] = 1

    with pytest.raises(ValidationError):

        ResolvedEmergencyDemand.model_validate(payload)


def test_included_staff_increment_rejected(requirements):

    result = EmergencyDemandResolver().resolve(
        make_context(requirements, "included_in_forecast")
    )

    payload = result.model_dump(mode="python")

    payload["incremental_staff_demand"][0]["required_staff"] = 1

    with pytest.raises(ValidationError):

        ResolvedEmergencyDemand.model_validate(payload)


def test_duplicate_roles_rejected(requirements):

    result = EmergencyDemandResolver().resolve(
        make_context(requirements)
    )

    payload = result.model_dump(mode="python")

    payload["incremental_staff_demand"].append(
        {"role": "doctor", "required_staff": 1}
    )

    with pytest.raises(ValidationError):

        ResolvedEmergencyDemand.model_validate(payload)


def test_duplicate_equipment_rejected(requirements):

    result = EmergencyDemandResolver().resolve(
        make_context(requirements)
    )

    payload = result.model_dump(mode="python")

    payload["explicit_equipment_demand"].append(
        {
            "category": "ventilator",
            "required_equipment": 1,
        }
    )

    with pytest.raises(ValidationError):

        ResolvedEmergencyDemand.model_validate(payload)


def test_safety_flags(requirements):

    result = EmergencyDemandResolver().resolve(
        make_context(requirements)
    )

    assert result.synthetic_only is True

    assert result.executable is False

    assert result.execution_performed is False

    assert result.resource_change_requires_approval is True

    assert result.backend_revalidation_required is True


@pytest.mark.parametrize(
    "field,value",
    [
        ("synthetic_only", False),
        ("executable", True),
        ("execution_performed", True),
        ("resource_change_requires_approval", False),
        ("backend_revalidation_required", False),
    ],
)
def test_unsafe_flags_rejected(requirements, field, value):

    result = EmergencyDemandResolver().resolve(
        make_context(requirements)
    )

    payload = result.model_dump(mode="python")

    payload[field] = value

    with pytest.raises(ValidationError):

        ResolvedEmergencyDemand.model_validate(payload)


def test_mutated_result_revalidation(requirements):

    result = EmergencyDemandResolver().resolve(
        make_context(requirements, "included_in_forecast")
    )

    result.incremental_staff_demand[0].required_staff = 5

    with pytest.raises(ValidationError):

        result.validated_copy()
