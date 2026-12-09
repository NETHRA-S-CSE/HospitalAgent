"""Tests for deterministic emergency equipment assessment."""

import runpy

from datetime import timedelta
from pathlib import Path

import pytest

from agents.core.models import utc_now

from agents.core.exceptions import (
    InvalidResourceDataError,
)

from agents.core.emergency_capacity_models import (
    EmergencyEquipmentAssessment,
)

from agents.tools.emergency_equipment_assessor import (
    EmergencyEquipmentAssessor,
)

from agents.tools.emergency_demand_validator import (
    EmergencyDemandValidator,
)

from agents.tools.emergency_evidence_gate import (
    EmergencyEvidenceNotReadyError,
)


fixtures = runpy.run_path(
    str(
        Path(__file__).with_name(
            "test_emergency_demand_validator.py"
        )
    )
)

make_evidence = fixtures["make_evidence"]


@pytest.fixture
def assessor():

    return EmergencyEquipmentAssessor()


def by_category(results):

    return {
        item.category: item
        for item in results
    }


def total_shortage(results):

    return sum(
        item.projected_shortage
        for item in results
    )


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_default_equipment_assessment(
    assessor,
    scope,
):

    results = assessor.assess(
        make_evidence(scope=scope)
    )

    categories = by_category(results)

    ventilator = categories["ventilator"]

    monitor = categories["patient_monitor"]

    assert ventilator.required_equipment == 1
    assert ventilator.available_equipment == 1
    assert ventilator.projected_shortage == 0

    assert monitor.required_equipment == 2
    assert monitor.available_equipment == 0
    assert monitor.projected_shortage == 2

    assert total_shortage(results) == 2


def test_equipment_independent_of_scope(assessor):

    included = assessor.assess(
        make_evidence(
            scope="included_in_forecast",
        )
    )

    additional = assessor.assess(
        make_evidence(
            scope="additional_to_forecast",
        )
    )

    assert included == additional


@pytest.mark.parametrize(
    "quantity",
    [0, 1, 2, 3, 10, 100],
)
def test_ventilator_requirements(
    assessor,
    quantity,
):

    evidence = make_evidence(
        equipment=[
            {
                "category": "ventilator",
                "required_equipment": quantity,
            },
        ],
    )

    result = assessor.assess(evidence)[0]

    assert result.required_equipment == quantity
    assert result.available_equipment == 1

    assert result.projected_shortage == max(
        0,
        quantity - 1,
    )


@pytest.mark.parametrize(
    "quantity",
    [0, 1, 2, 10, 100],
)
def test_monitor_requirements(
    assessor,
    quantity,
):

    evidence = make_evidence(
        equipment=[
            {
                "category": "patient_monitor",
                "required_equipment": quantity,
            },
        ],
    )

    result = assessor.assess(evidence)[0]

    assert result.available_equipment == 0
    assert result.projected_shortage == quantity


@pytest.mark.parametrize(
    "category",
    [
        "wheelchair",
        "infusion_pump",
    ],
)
def test_missing_observed_category(
    assessor,
    category,
):

    evidence = make_evidence(
        equipment=[
            {
                "category": category,
                "required_equipment": 3,
            },
        ],
    )

    result = assessor.assess(evidence)[0]

    assert result.category == category
    assert result.available_equipment == 0
    assert result.projected_shortage == 3


def test_no_cross_category_substitution(assessor):

    evidence = make_evidence(
        equipment=[
            {
                "category": "ventilator",
                "required_equipment": 0,
            },
            {
                "category": "patient_monitor",
                "required_equipment": 2,
            },
        ],
    )

    results = by_category(
        assessor.assess(evidence)
    )

    assert results["ventilator"].available_equipment == 1

    assert results["ventilator"].projected_shortage == 0

    assert results["patient_monitor"].projected_shortage == 2


@pytest.mark.parametrize(
    "status_field",
    [
        "in_use_equipment",
        "maintenance_equipment",
        "reserved_equipment",
    ],
)
def test_unavailable_equipment_not_counted(
    assessor,
    status_field,
):

    evidence = make_evidence(
        equipment=[
            {
                "category": "patient_monitor",
                "required_equipment": 2,
            },
        ],
    )

    summary = next(
        item
        for item in evidence.equipment_snapshot.category_summaries
        if item.category == "patient_monitor"
    )

    payload = summary.model_dump(mode="python")

    for field in (
        "available_equipment",
        "in_use_equipment",
        "maintenance_equipment",
        "reserved_equipment",
    ):

        payload[field] = 0

    payload[status_field] = summary.total_equipment

    replacement = type(summary).model_validate(payload)

    evidence.equipment_snapshot.category_summaries = [
        replacement
        if item.category == "patient_monitor"
        else item
        for item in evidence.equipment_snapshot.category_summaries
    ]

    result = assessor.assess(evidence)[0]

    assert result.available_equipment == 0
    assert result.projected_shortage == 2


def test_explicit_empty_equipment_requirements(
    assessor,
):

    evidence = make_evidence()

    evidence.agent_input.context.resource_requirements.equipment_requirements = []

    assert assessor.assess(evidence) == []


def test_zero_requirements_preserved(assessor):

    evidence = make_evidence(
        equipment=[
            {
                "category": "ventilator",
                "required_equipment": 0,
            },
        ],
    )

    results = assessor.assess(evidence)

    assert len(results) == 1

    assert results[0].required_equipment == 0
    assert results[0].projected_shortage == 0


def test_confirmed_empty_snapshot(assessor):

    evidence = make_evidence()

    snapshot = evidence.equipment_snapshot

    payload = snapshot.model_dump(mode="python")

    payload["total_equipment"] = 0

    payload["category_summaries"] = []

    evidence.equipment_snapshot = (
        type(snapshot).model_validate(payload)
    )

    results = assessor.assess(evidence)

    assert all(
        item.available_equipment == 0
        for item in results
    )

    assert total_shortage(results) == 3


def test_categories_sorted(assessor):

    results = assessor.assess(make_evidence())

    categories = [
        item.category
        for item in results
    ]

    assert categories == sorted(categories)


def test_output_models(assessor):

    results = assessor.assess(make_evidence())

    assert all(
        isinstance(
            item,
            EmergencyEquipmentAssessment,
        )
        for item in results
    )


@pytest.mark.parametrize(
    "arrivals",
    [0, 1, 4, 100, 1000],
)
def test_arrivals_do_not_infer_equipment_demand(
    assessor,
    arrivals,
):

    evidence = make_evidence()

    evidence.agent_input.context.expected_arrivals = (
        arrivals
    )

    results = assessor.assess(evidence)

    assert total_shortage(results) == 2


def test_unknown_scope_rejected(assessor):

    evidence = make_evidence(
        scope="unknown",
    )

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ):

        assessor.assess(evidence)


@pytest.mark.parametrize(
    "field",
    [
        "bed_result",
        "staff_result",
        "equipment_snapshot",
    ],
)
def test_missing_evidence_rejected(
    assessor,
    field,
):

    evidence = make_evidence()

    setattr(evidence, field, None)

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ):

        assessor.assess(evidence)


def test_missing_requirements_rejected(assessor):

    evidence = make_evidence()

    evidence.agent_input.context.resource_requirements = None

    with pytest.raises(InvalidResourceDataError):

        assessor.assess(evidence)


@pytest.mark.parametrize(
    "field",
    [
        "required_beds",
        "staff_requirements",
        "equipment_requirements",
    ],
)
def test_incomplete_requirements_rejected(
    assessor,
    field,
):

    evidence = make_evidence()

    setattr(
        evidence.agent_input.context.resource_requirements,
        field,
        None,
    )

    with pytest.raises(InvalidResourceDataError):

        assessor.assess(evidence)


@pytest.mark.parametrize(
    "value",
    [None, {}, [], "invalid"],
)
def test_invalid_input_rejected(
    assessor,
    value,
):

    with pytest.raises(InvalidResourceDataError):

        assessor.assess(value)


@pytest.mark.parametrize(
    "seconds",
    [-1000, 1000],
)
def test_invalid_snapshot_freshness(
    assessor,
    seconds,
):

    evidence = make_evidence()

    evidence.equipment_snapshot.captured_at = (
        utc_now() + timedelta(seconds=seconds)
    )

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ):

        assessor.assess(evidence)


def test_corrupted_snapshot_rejected(assessor):

    evidence = make_evidence()

    object.__setattr__(
        evidence.equipment_snapshot,
        "total_equipment",
        999,
    )

    with pytest.raises(InvalidResourceDataError):

        assessor.assess(evidence)


def test_corrupted_category_rejected(assessor):

    evidence = make_evidence()

    object.__setattr__(
        evidence.equipment_snapshot.category_summaries[0],
        "available_equipment",
        999,
    )

    with pytest.raises(InvalidResourceDataError):

        assessor.assess(evidence)


@pytest.mark.parametrize(
    "field",
    [
        "context_id",
        "requirements_id",
        "source_reference",
    ],
)
def test_internal_provenance_mismatch(
    assessor,
    field,
):

    validated, _, resolved = (
        EmergencyDemandValidator().validate(
            make_evidence()
        )
    )

    setattr(
        resolved,
        field,
        "MISMATCHED-REFERENCE",
    )

    with pytest.raises(
        InvalidResourceDataError,
        match="provenance mismatch",
    ):

        assessor._calculate(
            validated,
            resolved,
        )


def test_internal_equipment_demand_mismatch(
    assessor,
):

    validated, _, resolved = (
        EmergencyDemandValidator().validate(
            make_evidence()
        )
    )

    resolved.explicit_equipment_demand[0].required_equipment = 100

    with pytest.raises(
        InvalidResourceDataError,
        match="equipment demand mismatch",
    ):

        assessor._calculate(
            validated,
            resolved,
        )


def test_internal_department_mismatch(
    assessor,
):

    validated, _, resolved = (
        EmergencyDemandValidator().validate(
            make_evidence()
        )
    )

    object.__setattr__(
        validated.equipment_snapshot,
        "department_code",
        "MED",
    )

    with pytest.raises(
        InvalidResourceDataError,
        match="department mismatch",
    ):

        assessor._calculate(
            validated,
            resolved,
        )


def test_internal_snapshot_total_mismatch(
    assessor,
):

    validated, _, resolved = (
        EmergencyDemandValidator().validate(
            make_evidence()
        )
    )

    object.__setattr__(
        validated.equipment_snapshot,
        "total_equipment",
        999,
    )

    with pytest.raises(
        InvalidResourceDataError,
        match="snapshot total mismatch",
    ):

        assessor._calculate(
            validated,
            resolved,
        )


def test_internal_status_count_mismatch(
    assessor,
):

    validated, _, resolved = (
        EmergencyDemandValidator().validate(
            make_evidence()
        )
    )

    object.__setattr__(
        validated.equipment_snapshot.category_summaries[0],
        "available_equipment",
        999,
    )

    with pytest.raises(
        InvalidResourceDataError,
        match="status count mismatch",
    ):

        assessor._calculate(
            validated,
            resolved,
        )


def test_input_not_mutated(assessor):

    evidence = make_evidence()

    before = evidence.model_dump(mode="json")

    assessor.assess(evidence)

    assert evidence.model_dump(mode="json") == before


def test_repeatable_calculation(assessor):

    evidence = make_evidence()

    assert assessor.assess(evidence) == assessor.assess(evidence)


def test_json_roundtrip(assessor):

    results = assessor.assess(make_evidence())

    for item in results:

        restored = (
            EmergencyEquipmentAssessment.model_validate_json(
                item.model_dump_json()
            )
        )

        assert restored == item


def test_result_independent_of_evidence(assessor):

    evidence = make_evidence()

    results = assessor.assess(evidence)

    evidence.agent_input.context.resource_requirements.equipment_requirements[0].required_equipment = 100

    assert total_shortage(results) == 2


@pytest.mark.parametrize(
    "category,expected_total,expected_available",
    [
        ("ventilator", 2, 1),
        ("patient_monitor", 1, 0),
        ("wheelchair", 0, 0),
        ("infusion_pump", 0, 0),
    ],
)
def test_observed_equipment_total(
    assessor,
    category,
    expected_total,
    expected_available,
):

    evidence = make_evidence(
        equipment=[
            {
                "category": category,
                "required_equipment": 3,
            },
        ],
    )

    result = assessor.assess(evidence)[0]

    assert result.observed_total_equipment == expected_total

    assert result.available_equipment == expected_available

    assert result.projected_shortage == (
        3 - expected_available
    )


def test_empty_snapshot_observed_totals(assessor):

    evidence = make_evidence()

    snapshot = evidence.equipment_snapshot

    payload = snapshot.model_dump(mode="python")

    payload["total_equipment"] = 0
    payload["category_summaries"] = []

    evidence.equipment_snapshot = (
        type(snapshot).model_validate(payload)
    )

    results = assessor.assess(evidence)

    assert results

    assert all(
        item.observed_total_equipment == 0
        for item in results
    )

    assert all(
        item.available_equipment == 0
        for item in results
    )
