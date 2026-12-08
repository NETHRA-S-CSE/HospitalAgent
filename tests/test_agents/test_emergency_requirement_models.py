"""Tests for explicit emergency resource requirements."""

import pytest

from pydantic import ValidationError

from agents.core.emergency_requirement_models import (
    EmergencyStaffRequirement,
    EmergencyEquipmentRequirement,
    EmergencyResourceRequirements,
)


INVALID_QUANTITIES = [
    -1,
    -10,
    1.5,
    2.0,
    "3",
    True,
    False,
]


@pytest.fixture
def requirements():

    return EmergencyResourceRequirements(
        source_reference="SCENARIO-ICU-001",
        required_beds=3,
        staff_requirements=[
            EmergencyStaffRequirement(
                role="doctor",
                required_staff=1,
            ),
            EmergencyStaffRequirement(
                role="nurse",
                required_staff=2,
            ),
        ],
        equipment_requirements=[
            EmergencyEquipmentRequirement(
                category="ventilator",
                required_equipment=1,
            ),
            EmergencyEquipmentRequirement(
                category="patient_monitor",
                required_equipment=2,
            ),
        ],
    )


def test_complete_requirements(requirements):

    assert requirements.is_complete is True

    assert requirements.required_beds == 3

    assert requirements.total_required_staff == 3

    assert requirements.total_required_equipment == 3

    assert requirements.missing_requirement_dimensions == []


def test_missing_requirements():

    result = EmergencyResourceRequirements(
        source_reference="SCENARIO-001",
    )

    assert result.is_complete is False

    assert result.required_beds is None

    assert result.total_required_staff is None

    assert result.total_required_equipment is None

    assert result.missing_requirement_dimensions == [
        "beds",
        "staff",
        "equipment",
    ]


def test_explicit_zero_requirements():

    result = EmergencyResourceRequirements(
        source_reference="SCENARIO-001",
        required_beds=0,
        staff_requirements=[],
        equipment_requirements=[],
    )

    assert result.is_complete is True

    assert result.required_beds == 0

    assert result.total_required_staff == 0

    assert result.total_required_equipment == 0


@pytest.mark.parametrize(
    "field,dimension",
    [
        ("required_beds", "beds"),
        ("staff_requirements", "staff"),
        ("equipment_requirements", "equipment"),
    ],
)
def test_missing_individual_dimension(
    requirements,
    field,
    dimension,
):

    setattr(requirements, field, None)

    assert requirements.is_complete is False

    assert requirements.missing_requirement_dimensions == [
        dimension
    ]


@pytest.mark.parametrize("quantity", INVALID_QUANTITIES)
def test_invalid_bed_quantity(quantity):

    with pytest.raises(ValidationError):

        EmergencyResourceRequirements(
            source_reference="SCENARIO-001",
            required_beds=quantity,
        )


@pytest.mark.parametrize("quantity", INVALID_QUANTITIES)
def test_invalid_staff_quantity(quantity):

    with pytest.raises(ValidationError):

        EmergencyStaffRequirement(
            role="doctor",
            required_staff=quantity,
        )


@pytest.mark.parametrize("quantity", INVALID_QUANTITIES)
def test_invalid_equipment_quantity(quantity):

    with pytest.raises(ValidationError):

        EmergencyEquipmentRequirement(
            category="ventilator",
            required_equipment=quantity,
        )


@pytest.mark.parametrize("quantity", [0, 1, 100])
def test_valid_quantities(quantity):

    bed = EmergencyResourceRequirements(
        source_reference="SCENARIO-001",
        required_beds=quantity,
    )

    staff = EmergencyStaffRequirement(
        role="doctor",
        required_staff=quantity,
    )

    equipment = EmergencyEquipmentRequirement(
        category="ventilator",
        required_equipment=quantity,
    )

    assert bed.required_beds == quantity

    assert staff.required_staff == quantity

    assert equipment.required_equipment == quantity


@pytest.mark.parametrize(
    "role,expected",
    [
        ("Doctor", "doctor"),
        (" NURSE ", "nurse"),
        ("SUPPORT", "support"),
    ],
)
def test_role_normalization(role, expected):

    result = EmergencyStaffRequirement(
        role=role,
        required_staff=1,
    )

    assert result.role == expected


@pytest.mark.parametrize("role", ["", " ", "\t"])
def test_blank_staff_role(role):

    with pytest.raises(ValidationError):

        EmergencyStaffRequirement(
            role=role,
            required_staff=1,
        )


@pytest.mark.parametrize(
    "category",
    [
        "ventilator",
        "wheelchair",
        "patient_monitor",
        "infusion_pump",
    ],
)
def test_known_equipment_categories(category):

    result = EmergencyEquipmentRequirement(
        category=category,
        required_equipment=1,
    )

    assert result.category == category


@pytest.mark.parametrize(
    "category",
    [
        "unknown",
        "invalid",
        "",
        "VENTILATOR",
    ],
)
def test_invalid_equipment_category(category):

    with pytest.raises(ValidationError):

        EmergencyEquipmentRequirement(
            category=category,
            required_equipment=1,
        )


def test_duplicate_staff_roles():

    with pytest.raises(ValidationError):

        EmergencyResourceRequirements(
            source_reference="SCENARIO-001",
            staff_requirements=[
                {
                    "role": "Doctor",
                    "required_staff": 1,
                },
                {
                    "role": " doctor ",
                    "required_staff": 2,
                },
            ],
        )


def test_duplicate_equipment_categories():

    with pytest.raises(ValidationError):

        EmergencyResourceRequirements(
            source_reference="SCENARIO-001",
            equipment_requirements=[
                {
                    "category": "ventilator",
                    "required_equipment": 1,
                },
                {
                    "category": "ventilator",
                    "required_equipment": 2,
                },
            ],
        )


@pytest.mark.parametrize(
    "reference",
    ["", " ", "\t", "X" * 129],
)
def test_invalid_source_reference(reference):

    with pytest.raises(ValidationError):

        EmergencyResourceRequirements(
            source_reference=reference,
        )


def test_source_reference_required():

    with pytest.raises(ValidationError):

        EmergencyResourceRequirements()


@pytest.mark.parametrize(
    "source_type",
    ["groq", "llm", "unknown", "clinical"],
)
def test_invalid_source_type(source_type):

    with pytest.raises(ValidationError):

        EmergencyResourceRequirements(
            source_reference="SCENARIO-001",
            source_type=source_type,
        )


def test_staff_lookup(requirements):

    result = requirements.get_staff_requirement(" NURSE ")

    assert result is not None

    assert result.required_staff == 2

    assert requirements.get_staff_requirement(
        "support"
    ) is None


def test_equipment_lookup(requirements):

    result = requirements.get_equipment_requirement(
        "ventilator"
    )

    assert result is not None

    assert result.required_equipment == 1

    assert requirements.get_equipment_requirement(
        "wheelchair"
    ) is None


def test_missing_requirement_lookup():

    result = EmergencyResourceRequirements(
        source_reference="SCENARIO-001",
    )

    assert result.get_staff_requirement("doctor") is None

    assert result.get_equipment_requirement(
        "ventilator"
    ) is None


def test_assignment_preserves_nested_models(requirements):

    requirements.required_beds = 5

    assert isinstance(
        requirements.staff_requirements[0],
        EmergencyStaffRequirement,
    )

    assert isinstance(
        requirements.equipment_requirements[0],
        EmergencyEquipmentRequirement,
    )

    assert requirements.total_required_staff == 3

    assert requirements.total_required_equipment == 3


def test_staff_assignment_preserves_equipment(requirements):

    requirements.staff_requirements = []

    assert requirements.total_required_staff == 0

    assert isinstance(
        requirements.equipment_requirements[0],
        EmergencyEquipmentRequirement,
    )


def test_equipment_assignment_preserves_staff(requirements):

    requirements.equipment_requirements = []

    assert requirements.total_required_equipment == 0

    assert isinstance(
        requirements.staff_requirements[0],
        EmergencyStaffRequirement,
    )


def test_invalid_quantity_assignment(requirements):

    with pytest.raises(ValidationError):

        requirements.required_beds = -1


def test_json_round_trip(requirements):

    restored = EmergencyResourceRequirements.model_validate_json(
        requirements.model_dump_json()
    )

    assert restored.model_dump(mode="json") == (
        requirements.model_dump(mode="json")
    )


def test_validated_copy_is_independent(requirements):

    copied = requirements.validated_copy()

    assert copied is not requirements

    assert copied.staff_requirements[0] is not (
        requirements.staff_requirements[0]
    )

    copied.staff_requirements[0].required_staff = 10

    assert requirements.staff_requirements[0].required_staff == 1


def test_mutated_staff_list_rejected(requirements):

    requirements.staff_requirements.append(
        EmergencyStaffRequirement(
            role="doctor",
            required_staff=4,
        )
    )

    with pytest.raises(ValidationError):

        requirements.validated_copy()


def test_mutated_equipment_list_rejected(requirements):

    requirements.equipment_requirements.append(
        EmergencyEquipmentRequirement(
            category="ventilator",
            required_equipment=4,
        )
    )

    with pytest.raises(ValidationError):

        requirements.validated_copy()


def test_corrupted_nested_quantity_rejected(requirements):

    invalid = EmergencyStaffRequirement.model_construct(
        role="doctor",
        required_staff=-5,
    )

    with pytest.raises(ValidationError):

        EmergencyResourceRequirements(
            source_reference="SCENARIO-001",
            staff_requirements=[invalid],
        )


def test_safety_flags(requirements):

    assert requirements.synthetic_only is True

    assert requirements.executable is False

    assert requirements.execution_performed is False

    assert requirements.resource_change_requires_approval is True

    assert requirements.backend_revalidation_required is True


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
def test_unsafe_flags_rejected(field, value):

    with pytest.raises(ValidationError):

        EmergencyResourceRequirements(
            source_reference="SCENARIO-001",
            **{field: value},
        )


def test_extra_fields_rejected():

    with pytest.raises(ValidationError):

        EmergencyResourceRequirements(
            source_reference="SCENARIO-001",
            unexpected_field=True,
        )
