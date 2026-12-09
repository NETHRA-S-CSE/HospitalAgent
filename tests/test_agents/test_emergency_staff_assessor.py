"""Tests for deterministic emergency staffing assessment."""

import runpy

from datetime import timedelta
from pathlib import Path

import pytest

from agents.core.models import utc_now

from agents.core.exceptions import (
    InvalidResourceDataError,
)

from agents.core.emergency_capacity_models import (
    EmergencyStaffRoleAssessment,
)

from agents.tools.emergency_staff_assessor import (
    EmergencyStaffAssessor,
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

    return EmergencyStaffAssessor()


def by_role(results):

    return {
        item.role: item
        for item in results
    }


def total_shortage(results):

    return sum(
        item.adjusted_shortage
        for item in results
    )


def test_additional_emergency_staff(assessor):

    evidence = make_evidence(
        scope="additional_to_forecast",
    )

    results = assessor.assess(evidence)

    roles = by_role(results)

    doctor = roles["doctor"]

    nurse = roles["nurse"]

    assert doctor.baseline_required_staff == 2
    assert doctor.incremental_required_staff == 1
    assert doctor.assumed_coverage == 1
    assert doctor.adjusted_required_staff == 3
    assert doctor.baseline_shortage == 1
    assert doctor.adjusted_shortage == 2

    assert nurse.baseline_required_staff == 3
    assert nurse.incremental_required_staff == 2
    assert nurse.assumed_coverage == 1
    assert nurse.adjusted_required_staff == 5
    assert nurse.baseline_shortage == 2
    assert nurse.adjusted_shortage == 4

    assert total_shortage(results) == 6


def test_included_emergency_staff(assessor):

    evidence = make_evidence(
        scope="included_in_forecast",
    )

    results = assessor.assess(evidence)

    roles = by_role(results)

    assert roles["doctor"].incremental_required_staff == 0

    assert roles["nurse"].incremental_required_staff == 0

    assert roles["doctor"].adjusted_shortage == 1

    assert roles["nurse"].adjusted_shortage == 2

    assert total_shortage(results) == 3


@pytest.mark.parametrize(
    "role",
    ["doctor", "nurse", "support"],
)
def test_all_baseline_roles_preserved(
    assessor,
    role,
):

    results = assessor.assess(make_evidence())

    assert role in by_role(results)


def test_support_role_zero_requirement(assessor):

    results = assessor.assess(make_evidence())

    support = by_role(results)["support"]

    assert support.baseline_required_staff == 0
    assert support.incremental_required_staff == 0
    assert support.assumed_coverage == 0
    assert support.adjusted_shortage == 0


def test_output_models(assessor):

    results = assessor.assess(make_evidence())

    assert all(
        isinstance(item, EmergencyStaffRoleAssessment)
        for item in results
    )


def test_roles_sorted(assessor):

    results = assessor.assess(make_evidence())

    roles = [item.role for item in results]

    assert roles == sorted(roles)


@pytest.mark.parametrize(
    "quantity",
    [0, 1, 2, 5, 10, 100],
)
def test_additional_doctor_quantities(
    assessor,
    quantity,
):

    evidence = make_evidence(
        scope="additional_to_forecast",
        staff=[
            {
                "role": "doctor",
                "required_staff": quantity,
            },
        ],
    )

    results = assessor.assess(evidence)

    doctor = by_role(results)["doctor"]

    assert doctor.incremental_required_staff == quantity

    assert doctor.adjusted_required_staff == (
        2 + quantity
    )

    assert doctor.adjusted_shortage == (
        1 + quantity
    )


@pytest.mark.parametrize(
    "quantity",
    [0, 1, 2],
)
def test_included_doctor_quantities(
    assessor,
    quantity,
):

    evidence = make_evidence(
        scope="included_in_forecast",
        staff=[
            {
                "role": "doctor",
                "required_staff": quantity,
            },
        ],
    )

    results = assessor.assess(evidence)

    doctor = by_role(results)["doctor"]

    assert doctor.incremental_required_staff == 0
    assert doctor.adjusted_shortage == 1


@pytest.mark.parametrize(
    "quantity",
    [3, 10, 100],
)
def test_included_requirement_exceeds_forecast(
    assessor,
    quantity,
):

    evidence = make_evidence(
        scope="included_in_forecast",
        staff=[
            {
                "role": "doctor",
                "required_staff": quantity,
            },
        ],
    )

    with pytest.raises(InvalidResourceDataError):

        assessor.assess(evidence)


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_unknown_positive_role_rejected(
    assessor,
    scope,
):

    evidence = make_evidence(
        scope=scope,
        staff=[
            {
                "role": "unrecognized_role",
                "required_staff": 1,
            },
        ],
    )

    with pytest.raises(InvalidResourceDataError):

        assessor.assess(evidence)


def test_unknown_zero_role_not_added(assessor):

    evidence = make_evidence(
        scope="additional_to_forecast",
        staff=[
            {
                "role": "unrecognized_role",
                "required_staff": 0,
            },
        ],
    )

    results = assessor.assess(evidence)

    assert "unrecognized_role" not in by_role(results)

    assert total_shortage(results) == 3


def test_explicit_empty_staff_requirements(assessor):

    evidence = make_evidence(
        scope="additional_to_forecast",
    )

    evidence.agent_input.context.resource_requirements.staff_requirements = []

    results = assessor.assess(evidence)

    assert total_shortage(results) == 3

    assert all(
        item.incremental_required_staff == 0
        for item in results
    )


def test_additional_support_requirement(assessor):

    evidence = make_evidence(
        scope="additional_to_forecast",
        staff=[
            {
                "role": "support",
                "required_staff": 2,
            },
        ],
    )

    results = assessor.assess(evidence)

    support = by_role(results)["support"]

    assert support.assumed_coverage == 0
    assert support.adjusted_shortage == 2

    assert total_shortage(results) == 5


@pytest.mark.parametrize(
    "arrivals",
    [0, 1, 4, 100, 1000],
)
def test_arrivals_do_not_infer_staff_demand(
    assessor,
    arrivals,
):

    evidence = make_evidence(
        scope="additional_to_forecast",
    )

    evidence.agent_input.context.expected_arrivals = (
        arrivals
    )

    results = assessor.assess(evidence)

    assert total_shortage(results) == 6


def test_preserve_assigned_coverage(assessor):

    evidence = make_evidence()

    results = by_role(
        assessor.assess(evidence)
    )

    baseline = evidence.staff_result.assessment

    for item in baseline.role_assessments:

        assert (
            results[item.role].assumed_coverage
            == item.assumed_coverage
        )


def test_busy_staff_contributes_only_to_coverage(
    assessor,
):

    evidence = make_evidence()

    baseline = {
        item.role: item
        for item in evidence.staff_result.assessment.role_assessments
    }

    results = by_role(
        assessor.assess(evidence)
    )

    for role, item in baseline.items():

        assert results[role].assumed_coverage == (
            item.available_staff
            + item.on_duty_staff
            + item.busy_staff
        )


def test_hypothetical_optimization_not_counted(
    assessor,
):

    evidence = make_evidence(
        scope="additional_to_forecast",
    )

    results = assessor.assess(evidence)

    assert sum(
        item.assumed_coverage
        for item in results
    ) == 2

    assert total_shortage(results) == 6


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


def test_stale_evidence_rejected(assessor):

    evidence = make_evidence()

    evidence.equipment_snapshot.captured_at = (
        utc_now() - timedelta(seconds=1000)
    )

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ):

        assessor.assess(evidence)


def test_future_evidence_rejected(assessor):

    evidence = make_evidence()

    evidence.equipment_snapshot.captured_at = (
        utc_now() + timedelta(seconds=1000)
    )

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ):

        assessor.assess(evidence)


def test_corrupted_staff_assessment_rejected(
    assessor,
):

    evidence = make_evidence()

    object.__setattr__(
        evidence.staff_result.assessment,
        "total_projected_shortage",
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

    evidence = make_evidence(
        scope="additional_to_forecast",
    )

    validated, _, resolved = (
        EmergencyDemandValidator().validate(evidence)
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


def test_internal_incremental_mismatch(assessor):

    evidence = make_evidence(
        scope="additional_to_forecast",
    )

    validated, _, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    resolved.incremental_staff_demand[0].required_staff = 100

    with pytest.raises(
        InvalidResourceDataError,
        match="incremental staff demand mismatch",
    ):

        assessor._calculate(
            validated,
            resolved,
        )


def test_internal_snapshot_reference_mismatch(
    assessor,
):

    validated, _, resolved = (
        EmergencyDemandValidator().validate(
            make_evidence()
        )
    )

    object.__setattr__(
        validated.staff_result.assessment,
        "snapshot_id",
        "MISMATCHED-SNAPSHOT",
    )

    with pytest.raises(
        InvalidResourceDataError,
        match="snapshot reference mismatch",
    ):

        assessor._calculate(
            validated,
            resolved,
        )


def test_internal_coverage_mismatch(assessor):

    validated, _, resolved = (
        EmergencyDemandValidator().validate(
            make_evidence()
        )
    )

    object.__setattr__(
        validated.staff_result.assessment.role_assessments[0],
        "assumed_coverage",
        999,
    )

    with pytest.raises(
        InvalidResourceDataError,
        match="coverage mismatch",
    ):

        assessor._calculate(
            validated,
            resolved,
        )


def test_internal_observed_count_mismatch(
    assessor,
):

    validated, _, resolved = (
        EmergencyDemandValidator().validate(
            make_evidence()
        )
    )

    object.__setattr__(
        validated.staff_result.assessment.role_assessments[0],
        "available_staff",
        999,
    )

    with pytest.raises(
        InvalidResourceDataError,
        match="Staff evidence mismatch",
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

    evidence = make_evidence(
        scope="additional_to_forecast",
    )

    first = assessor.assess(evidence)

    second = assessor.assess(evidence)

    assert first == second


def test_json_roundtrip(assessor):

    results = assessor.assess(make_evidence())

    for item in results:

        restored = (
            EmergencyStaffRoleAssessment.model_validate_json(
                item.model_dump_json()
            )
        )

        assert restored == item


def test_result_independent_of_evidence(assessor):

    evidence = make_evidence(
        scope="additional_to_forecast",
    )

    results = assessor.assess(evidence)

    evidence.agent_input.context.resource_requirements.staff_requirements[0].required_staff = 100

    assert total_shortage(results) == 6
