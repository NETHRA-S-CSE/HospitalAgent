"""Tests for deterministic emergency capacity models."""

from copy import deepcopy

import pytest

from pydantic import ValidationError

from agents.core.emergency_capacity_models import (
    EmergencyBedAssessment,
    EmergencyStaffRoleAssessment,
    EmergencyEquipmentAssessment,
    EmergencyCapacityAssessment,
)


def bed_payload():

    return {
        "snapshot_id": "BED-SNAPSHOT",
        "forecast_id": "BED-FORECAST",
        "baseline_assessment_id": "BED-BASELINE",
        "baseline_demand": 3,
        "incremental_demand": 3,
        "available_beds": 1,
        "adjusted_demand": 6,
        "baseline_shortage": 2,
        "adjusted_shortage": 5,
    }


def staff_payload():

    return {
        "role": "doctor",
        "baseline_required_staff": 2,
        "incremental_required_staff": 1,
        "assumed_coverage": 1,
        "adjusted_required_staff": 3,
        "baseline_shortage": 1,
        "adjusted_shortage": 2,
    }


def equipment_payload():

    return {
        "category": "patient_monitor",
        "required_equipment": 2,
        "observed_total_equipment": 1,
        "available_equipment": 0,
        "projected_shortage": 2,
    }


def capacity_payload():

    nurse = {
        "role": "nurse",
        "baseline_required_staff": 3,
        "incremental_required_staff": 2,
        "assumed_coverage": 1,
        "adjusted_required_staff": 5,
        "baseline_shortage": 2,
        "adjusted_shortage": 4,
    }

    support = {
        "role": "support",
        "baseline_required_staff": 0,
        "incremental_required_staff": 0,
        "assumed_coverage": 0,
        "adjusted_required_staff": 0,
        "baseline_shortage": 0,
        "adjusted_shortage": 0,
    }

    ventilator = {
        "category": "ventilator",
        "required_equipment": 1,
        "observed_total_equipment": 2,
        "available_equipment": 1,
        "projected_shortage": 0,
    }

    return {
        "evidence_id": "EVIDENCE",
        "readiness_id": "READINESS",
        "resolution_id": "RESOLUTION",
        "event_id": "EVENT",
        "context_id": "CONTEXT",
        "requirements_id": "REQUIREMENTS",
        "source_reference": "SYNTHETIC-SCENARIO",
        "department_code": "ICU",
        "shift": "day",
        "forecast_hours": 6,
        "demand_scope": "additional_to_forecast",
        "bed_assessment": bed_payload(),
        "staff_snapshot_id": "STAFF-SNAPSHOT",
        "staff_forecast_id": "STAFF-FORECAST",
        "staff_baseline_assessment_id": "STAFF-BASELINE",
        "staff_assessments": [
            staff_payload(),
            nurse,
            support,
        ],
        "equipment_snapshot_id": "EQUIPMENT-SNAPSHOT",
        "equipment_assessments": [
            equipment_payload(),
            ventilator,
        ],
        "evidence_refs": [
            "CONTEXT",
            "REQUIREMENTS",
            "BED-SNAPSHOT",
            "BED-FORECAST",
            "BED-BASELINE",
            "STAFF-SNAPSHOT",
            "STAFF-FORECAST",
            "STAFF-BASELINE",
            "EQUIPMENT-SNAPSHOT",
        ],
        "assumptions": [
            "Synthetic operational assessment only.",
            "Assigned staff coverage is not spare capacity.",
            "Equipment availability is not clinical suitability.",
        ],
    }


def test_valid_bed_assessment():

    result = EmergencyBedAssessment(**bed_payload())

    assert result.adjusted_demand == 6
    assert result.baseline_shortage == 2
    assert result.adjusted_shortage == 5
    assert result.shortage_increase == 3
    assert result.optimization_required is True


@pytest.mark.parametrize(
    "field",
    [
        "adjusted_demand",
        "baseline_shortage",
        "adjusted_shortage",
    ],
)
def test_invalid_bed_calculation(field):

    payload = bed_payload()

    payload[field] += 1

    with pytest.raises(ValidationError):

        EmergencyBedAssessment(**payload)


@pytest.mark.parametrize(
    "field",
    [
        "baseline_demand",
        "incremental_demand",
        "available_beds",
        "adjusted_demand",
        "baseline_shortage",
        "adjusted_shortage",
    ],
)
@pytest.mark.parametrize(
    "value",
    [-1, True, 1.5, "3"],
)
def test_invalid_bed_quantity(field, value):

    payload = bed_payload()

    payload[field] = value

    with pytest.raises(ValidationError):

        EmergencyBedAssessment(**payload)


def test_bed_surplus():

    payload = bed_payload()

    payload.update(
        available_beds=10,
        baseline_shortage=0,
        adjusted_shortage=0,
    )

    result = EmergencyBedAssessment(**payload)

    assert result.optimization_required is False
    assert result.shortage_increase == 0


def test_bed_exact_capacity():

    payload = bed_payload()

    payload.update(
        available_beds=6,
        baseline_shortage=0,
        adjusted_shortage=0,
    )

    result = EmergencyBedAssessment(**payload)

    assert result.adjusted_shortage == 0


def test_valid_staff_assessment():

    result = EmergencyStaffRoleAssessment(
        **staff_payload()
    )

    assert result.adjusted_required_staff == 3
    assert result.baseline_shortage == 1
    assert result.adjusted_shortage == 2
    assert result.shortage_increase == 1
    assert result.optimization_required is True


def test_staff_role_normalization():

    payload = staff_payload()

    payload["role"] = "  DOCTOR  "

    result = EmergencyStaffRoleAssessment(**payload)

    assert result.role == "doctor"


@pytest.mark.parametrize(
    "field",
    [
        "adjusted_required_staff",
        "baseline_shortage",
        "adjusted_shortage",
    ],
)
def test_invalid_staff_calculation(field):

    payload = staff_payload()

    payload[field] += 1

    with pytest.raises(ValidationError):

        EmergencyStaffRoleAssessment(**payload)


@pytest.mark.parametrize(
    "field",
    [
        "baseline_required_staff",
        "incremental_required_staff",
        "assumed_coverage",
        "adjusted_required_staff",
        "baseline_shortage",
        "adjusted_shortage",
    ],
)
@pytest.mark.parametrize(
    "value",
    [-1, False, 2.5, "2"],
)
def test_invalid_staff_quantity(field, value):

    payload = staff_payload()

    payload[field] = value

    with pytest.raises(ValidationError):

        EmergencyStaffRoleAssessment(**payload)


def test_staff_surplus():

    payload = staff_payload()

    payload.update(
        assumed_coverage=10,
        baseline_shortage=0,
        adjusted_shortage=0,
    )

    result = EmergencyStaffRoleAssessment(**payload)

    assert result.optimization_required is False


def test_valid_equipment_assessment():

    result = EmergencyEquipmentAssessment(
        **equipment_payload()
    )

    assert result.projected_shortage == 2
    assert result.optimization_required is True


def test_equipment_unknown_category_rejected():

    payload = equipment_payload()

    payload["category"] = "unknown"

    with pytest.raises(ValidationError):

        EmergencyEquipmentAssessment(**payload)


def test_equipment_availability_exceeds_total():

    payload = equipment_payload()

    payload.update(
        available_equipment=2,
        projected_shortage=0,
    )

    with pytest.raises(ValidationError):

        EmergencyEquipmentAssessment(**payload)


def test_equipment_inconsistent_shortage():

    payload = equipment_payload()

    payload["projected_shortage"] = 1

    with pytest.raises(ValidationError):

        EmergencyEquipmentAssessment(**payload)


@pytest.mark.parametrize(
    "field",
    [
        "required_equipment",
        "observed_total_equipment",
        "available_equipment",
        "projected_shortage",
    ],
)
@pytest.mark.parametrize(
    "value",
    [-1, True, 1.5, "1"],
)
def test_invalid_equipment_quantity(field, value):

    payload = equipment_payload()

    payload[field] = value

    with pytest.raises(ValidationError):

        EmergencyEquipmentAssessment(**payload)


def test_confirmed_empty_equipment():

    payload = equipment_payload()

    payload["observed_total_equipment"] = 0

    result = EmergencyEquipmentAssessment(**payload)

    assert result.projected_shortage == 2


def test_zero_equipment_requirement():

    payload = equipment_payload()

    payload.update(
        required_equipment=0,
        projected_shortage=0,
    )

    result = EmergencyEquipmentAssessment(**payload)

    assert result.optimization_required is False


def test_combined_capacity_assessment():

    result = EmergencyCapacityAssessment(
        **capacity_payload()
    )

    assert result.baseline_bed_shortage == 2
    assert result.adjusted_bed_shortage == 5
    assert result.total_baseline_staff_shortage == 3
    assert result.total_adjusted_staff_shortage == 6
    assert result.total_equipment_shortage == 2
    assert result.total_adjusted_staff_requirement == 8
    assert result.total_assumed_staff_coverage == 2
    assert result.optimization_required is True

    assert result.shortage_dimensions == [
        "beds",
        "staff",
        "equipment",
    ]


def test_department_normalization():

    payload = capacity_payload()

    payload["department_code"] = "  icu  "

    result = EmergencyCapacityAssessment(**payload)

    assert result.department_code == "ICU"


def test_duplicate_staff_roles():

    payload = capacity_payload()

    duplicate = staff_payload()

    duplicate["role"] = " DOCTOR "

    payload["staff_assessments"].append(duplicate)

    with pytest.raises(ValidationError):

        EmergencyCapacityAssessment(**payload)


def test_duplicate_equipment_categories():

    payload = capacity_payload()

    payload["equipment_assessments"].append(
        equipment_payload()
    )

    with pytest.raises(ValidationError):

        EmergencyCapacityAssessment(**payload)


def test_included_bed_double_counting():

    payload = capacity_payload()

    payload["demand_scope"] = "included_in_forecast"

    with pytest.raises(
        ValidationError,
        match="Included bed demand",
    ):

        EmergencyCapacityAssessment(**payload)


def test_included_staff_double_counting():

    payload = capacity_payload()

    payload["demand_scope"] = "included_in_forecast"

    payload["bed_assessment"].update(
        incremental_demand=0,
        adjusted_demand=3,
        adjusted_shortage=2,
    )

    with pytest.raises(
        ValidationError,
        match="Included staff demand",
    ):

        EmergencyCapacityAssessment(**payload)


def test_valid_included_demand():

    payload = capacity_payload()

    payload["demand_scope"] = "included_in_forecast"

    bed = payload["bed_assessment"]

    bed.update(
        incremental_demand=0,
        adjusted_demand=bed["baseline_demand"],
        adjusted_shortage=bed["baseline_shortage"],
    )

    for item in payload["staff_assessments"]:

        item.update(
            incremental_required_staff=0,
            adjusted_required_staff=(
                item["baseline_required_staff"]
            ),
            adjusted_shortage=item["baseline_shortage"],
        )

    result = EmergencyCapacityAssessment(**payload)

    assert result.adjusted_bed_shortage == 2
    assert result.total_adjusted_staff_shortage == 3

    # Equipment remains independent of forecast inclusion.
    assert result.total_equipment_shortage == 2


def test_unknown_demand_scope_rejected():

    payload = capacity_payload()

    payload["demand_scope"] = "unknown"

    with pytest.raises(ValidationError):

        EmergencyCapacityAssessment(**payload)


def test_empty_staff_assessments_rejected():

    payload = capacity_payload()

    payload["staff_assessments"] = []

    with pytest.raises(ValidationError):

        EmergencyCapacityAssessment(**payload)


def test_explicit_empty_equipment_assessments():

    payload = capacity_payload()

    payload["equipment_assessments"] = []

    result = EmergencyCapacityAssessment(**payload)

    assert result.total_equipment_shortage == 0
    assert "equipment" not in result.shortage_dimensions


@pytest.mark.parametrize(
    "reference",
    [
        "CONTEXT",
        "REQUIREMENTS",
        "BED-SNAPSHOT",
        "BED-FORECAST",
        "BED-BASELINE",
        "STAFF-SNAPSHOT",
        "STAFF-FORECAST",
        "STAFF-BASELINE",
        "EQUIPMENT-SNAPSHOT",
    ],
)
def test_missing_required_reference(reference):

    payload = capacity_payload()

    payload["evidence_refs"].remove(reference)

    with pytest.raises(ValidationError):

        EmergencyCapacityAssessment(**payload)


def test_duplicate_evidence_reference():

    payload = capacity_payload()

    payload["evidence_refs"].append("CONTEXT")

    with pytest.raises(ValidationError):

        EmergencyCapacityAssessment(**payload)


def test_blank_evidence_reference():

    payload = capacity_payload()

    payload["evidence_refs"].append("  ")

    with pytest.raises(ValidationError):

        EmergencyCapacityAssessment(**payload)


def test_blank_assumption():

    payload = capacity_payload()

    payload["assumptions"].append("  ")

    with pytest.raises(ValidationError):

        EmergencyCapacityAssessment(**payload)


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

    payload = capacity_payload()

    payload[field] = value

    with pytest.raises(ValidationError):

        EmergencyCapacityAssessment(**payload)


def test_default_safety_flags():

    result = EmergencyCapacityAssessment(
        **capacity_payload()
    )

    assert result.synthetic_only is True
    assert result.executable is False
    assert result.execution_performed is False
    assert result.resource_change_requires_approval is True
    assert result.backend_revalidation_required is True


def test_no_cross_role_shortage_cancellation():

    payload = capacity_payload()

    doctor = payload["staff_assessments"][0]

    doctor.update(
        assumed_coverage=100,
        baseline_shortage=0,
        adjusted_shortage=0,
    )

    result = EmergencyCapacityAssessment(**payload)

    assert result.total_adjusted_staff_shortage == 4

    assert result.total_assumed_staff_coverage == 101


def test_no_cross_category_shortage_cancellation():

    payload = capacity_payload()

    ventilator = payload["equipment_assessments"][1]

    ventilator.update(
        observed_total_equipment=100,
        available_equipment=100,
    )

    result = EmergencyCapacityAssessment(**payload)

    assert result.total_equipment_shortage == 2


def test_no_shortage():

    payload = capacity_payload()

    payload["bed_assessment"].update(
        available_beds=10,
        baseline_shortage=0,
        adjusted_shortage=0,
    )

    for item in payload["staff_assessments"]:

        item.update(
            assumed_coverage=10,
            baseline_shortage=0,
            adjusted_shortage=0,
        )

    for item in payload["equipment_assessments"]:

        item.update(
            observed_total_equipment=10,
            available_equipment=10,
            projected_shortage=0,
        )

    result = EmergencyCapacityAssessment(**payload)

    assert result.shortage_dimensions == []
    assert result.optimization_required is False


def test_json_roundtrip():

    result = EmergencyCapacityAssessment(
        **capacity_payload()
    )

    restored = EmergencyCapacityAssessment.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result

    assert restored.total_adjusted_staff_shortage == 6


def test_validated_copy_independent():

    original = EmergencyCapacityAssessment(
        **capacity_payload()
    )

    copied = original.validated_copy()

    copied.assumptions.append("Additional assumption.")

    assert copied is not original

    assert copied.assumptions != original.assumptions


def test_mutated_nested_model_rejected():

    payload = capacity_payload()

    bed = EmergencyBedAssessment(**bed_payload())

    object.__setattr__(
        bed,
        "adjusted_shortage",
        999,
    )

    payload["bed_assessment"] = bed

    with pytest.raises(ValidationError):

        EmergencyCapacityAssessment(**payload)


def test_mutated_staff_list_rejected():

    result = EmergencyCapacityAssessment(
        **capacity_payload()
    )

    result.staff_assessments.append(
        result.staff_assessments[0]
    )

    with pytest.raises(ValidationError):

        result.validated_copy()


def test_mutated_equipment_list_rejected():

    result = EmergencyCapacityAssessment(
        **capacity_payload()
    )

    result.equipment_assessments.append(
        result.equipment_assessments[0]
    )

    with pytest.raises(ValidationError):

        result.validated_copy()


def test_input_not_mutated():

    payload = capacity_payload()

    before = deepcopy(payload)

    EmergencyCapacityAssessment(**payload)

    assert payload == before


def test_unknown_fields_rejected():

    payload = capacity_payload()

    payload["execute_now"] = True

    with pytest.raises(ValidationError):

        EmergencyCapacityAssessment(**payload)
