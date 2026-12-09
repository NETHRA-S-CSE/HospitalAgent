'''Formal tests for combined emergency capacity assessment.'''

import runpy

from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from agents.core.models import utc_now

from agents.core.emergency_capacity_models import (
    EmergencyCapacityAssessment,
)

from agents.core.exceptions import InvalidResourceDataError

from agents.tools.emergency_capacity_assessor import (
    EmergencyCapacityAssessor,
)

from agents.tools.emergency_bed_assessor import (
    EmergencyBedAssessor,
)

from agents.tools.emergency_staff_assessor import (
    EmergencyStaffAssessor,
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


make_evidence = runpy.run_path(
    str(
        Path(__file__).with_name(
            "test_emergency_demand_validator.py"
        )
    )
)["make_evidence"]


@pytest.fixture
def assessor():
    return EmergencyCapacityAssessor()


def shortages(result):
    return (
        result.adjusted_bed_shortage,
        result.total_adjusted_staff_shortage,
        result.total_equipment_shortage,
    )


# ---------------------------------------------------------
# 1. Combined shortage calculations
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "scope,expected",
    [
        ("included_in_forecast", (2, 3, 2)),
        ("additional_to_forecast", (5, 6, 2)),
    ],
)
def test_combined_shortages(assessor, scope, expected):

    result = assessor.assess(
        make_evidence(scope=scope)
    )

    assert isinstance(
        result,
        EmergencyCapacityAssessment,
    )

    assert shortages(result) == expected

    assert result.shortage_dimensions == [
        "beds",
        "staff",
        "equipment",
    ]

    assert result.optimization_required is True


@pytest.mark.parametrize(
    "quantity",
    [0, 1, 2, 3, 10, 100],
)
def test_additional_bed_requirements(assessor, quantity):

    result = assessor.assess(
        make_evidence(
            scope="additional_to_forecast",
            beds=quantity,
        )
    )

    assert result.baseline_bed_shortage == 2

    assert result.adjusted_bed_shortage == 2 + quantity

    assert result.total_adjusted_staff_shortage == 6

    assert result.total_equipment_shortage == 2


@pytest.mark.parametrize(
    "quantity",
    [0, 1, 2, 3],
)
def test_included_bed_requirements(assessor, quantity):

    result = assessor.assess(
        make_evidence(
            scope="included_in_forecast",
            beds=quantity,
        )
    )

    assert result.bed_assessment.incremental_demand == 0

    assert shortages(result) == (2, 3, 2)


@pytest.mark.parametrize(
    "scope,expected_doctor,expected_nurse",
    [
        ("included_in_forecast", 1, 2),
        ("additional_to_forecast", 2, 4),
    ],
)
def test_staff_role_shortages(
    assessor,
    scope,
    expected_doctor,
    expected_nurse,
):

    result = assessor.assess(
        make_evidence(scope=scope)
    )

    roles = {
        item.role: item
        for item in result.staff_assessments
    }

    assert roles["doctor"].adjusted_shortage == expected_doctor

    assert roles["nurse"].adjusted_shortage == expected_nurse

    assert roles["support"].adjusted_shortage == 0

    assert result.total_adjusted_staff_shortage == (
        expected_doctor + expected_nurse
    )


def test_equipment_independent_of_scope(assessor):

    included = assessor.assess(
        make_evidence(scope="included_in_forecast")
    )

    additional = assessor.assess(
        make_evidence(scope="additional_to_forecast")
    )

    assert (
        included.equipment_assessments
        == additional.equipment_assessments
    )


def test_empty_equipment_requirements(assessor):

    evidence = make_evidence()

    evidence.agent_input.context.resource_requirements.equipment_requirements = []

    result = assessor.assess(evidence)

    assert result.equipment_assessments == []

    assert result.total_equipment_shortage == 0

    assert result.shortage_dimensions == [
        "beds",
        "staff",
    ]


def test_confirmed_empty_equipment_snapshot(assessor):

    evidence = make_evidence()

    snapshot = evidence.equipment_snapshot

    payload = snapshot.model_dump(mode="python")

    payload["total_equipment"] = 0
    payload["category_summaries"] = []

    evidence.equipment_snapshot = (
        type(snapshot).model_validate(payload)
    )

    result = assessor.assess(evidence)

    assert result.total_equipment_shortage == 3

    assert all(
        item.observed_total_equipment == 0
        for item in result.equipment_assessments
    )


@pytest.mark.parametrize(
    "arrivals",
    [0, 1, 4, 100, 1000],
)
def test_no_inference_from_arrivals(assessor, arrivals):

    evidence = make_evidence(
        scope="additional_to_forecast",
    )

    evidence.agent_input.context.expected_arrivals = arrivals

    result = assessor.assess(evidence)

    assert shortages(result) == (5, 6, 2)


# ---------------------------------------------------------
# 2. Single validation and calculation reuse
# ---------------------------------------------------------


def test_validator_called_exactly_once(assessor):

    evidence = make_evidence()

    with patch.object(
        assessor._validator,
        "validate",
        wraps=assessor._validator.validate,
    ) as validator:

        result = assessor.assess(evidence)

    validator.assert_called_once_with(evidence)

    assert result.optimization_required is True


def test_same_validated_inputs_used_by_all_assessors(assessor):

    evidence = make_evidence()

    with (
        patch.object(
            EmergencyBedAssessor,
            "_calculate",
            wraps=EmergencyBedAssessor._calculate,
        ) as bed,
        patch.object(
            EmergencyStaffAssessor,
            "_calculate",
            wraps=EmergencyStaffAssessor._calculate,
        ) as staff,
        patch.object(
            EmergencyEquipmentAssessor,
            "_calculate",
            wraps=EmergencyEquipmentAssessor._calculate,
        ) as equipment,
    ):

        assessor.assess(evidence)

    bed.assert_called_once()
    staff.assert_called_once()
    equipment.assert_called_once()

    bed_evidence, bed_demand = bed.call_args.args

    staff_evidence, staff_demand = staff.call_args.args

    equipment_evidence, equipment_demand = (
        equipment.call_args.args
    )

    assert bed_evidence is staff_evidence
    assert bed_evidence is equipment_evidence

    assert bed_demand is staff_demand
    assert bed_demand is equipment_demand

    assert bed_evidence is not evidence


def test_public_assess_methods_not_repeated(assessor):

    evidence = make_evidence()

    with (
        patch.object(
            EmergencyBedAssessor,
            "assess",
            side_effect=AssertionError(
                "Repeated bed validation."
            ),
        ),
        patch.object(
            EmergencyStaffAssessor,
            "assess",
            side_effect=AssertionError(
                "Repeated staff validation."
            ),
        ),
        patch.object(
            EmergencyEquipmentAssessor,
            "assess",
            side_effect=AssertionError(
                "Repeated equipment validation."
            ),
        ),
    ):

        result = assessor.assess(evidence)

    assert result.optimization_required is True


def test_combined_matches_individual_assessors(assessor):

    evidence = make_evidence(
        scope="additional_to_forecast",
    )

    combined = assessor.assess(evidence)

    assert combined.bed_assessment == (
        EmergencyBedAssessor().assess(evidence)
    )

    assert combined.staff_assessments == (
        EmergencyStaffAssessor().assess(evidence)
    )

    assert combined.equipment_assessments == (
        EmergencyEquipmentAssessor().assess(evidence)
    )


# ---------------------------------------------------------
# 3. Provenance and assumptions
# ---------------------------------------------------------


def test_event_context_and_requirement_provenance(assessor):

    evidence = make_evidence()

    result = assessor.assess(evidence)

    agent_input = evidence.agent_input

    context = agent_input.context

    requirements = context.resource_requirements

    assert result.evidence_id == evidence.evidence_id

    assert result.event_id == agent_input.event.event_id

    assert result.context_id == context.context_id

    assert result.requirements_id == requirements.requirements_id

    assert result.source_reference == requirements.source_reference

    assert result.department_code == "ICU"

    assert result.shift == agent_input.shift

    assert result.forecast_hours == agent_input.event.forecast_hours

    assert result.demand_scope == context.demand_scope


def test_resource_provenance(assessor):

    evidence = make_evidence()

    result = assessor.assess(evidence)

    assert result.bed_assessment.snapshot_id == (
        evidence.bed_result.snapshot.snapshot_id
    )

    assert result.bed_assessment.forecast_id == (
        evidence.bed_result.assessment.forecast_id
    )

    assert result.bed_assessment.baseline_assessment_id == (
        evidence.bed_result.assessment.assessment_id
    )

    assert result.staff_snapshot_id == (
        evidence.staff_result.snapshot.snapshot_id
    )

    assert result.staff_forecast_id == (
        evidence.staff_result.assessment.forecast_id
    )

    assert result.staff_baseline_assessment_id == (
        evidence.staff_result.assessment.assessment_id
    )

    assert result.equipment_snapshot_id == (
        evidence.equipment_snapshot.snapshot_id
    )


def test_evidence_references_preserved(assessor):

    evidence = make_evidence()

    result = assessor.assess(evidence)

    assert result.evidence_refs == (
        evidence.collect_evidence_refs()
    )

    assert len(result.evidence_refs) == len(
        set(result.evidence_refs)
    )


def test_readiness_and_resolution_ids_preserved(assessor):

    evidence = make_evidence()

    validated, readiness, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    with patch.object(
        assessor._validator,
        "validate",
        return_value=(validated, readiness, resolved),
    ):

        result = assessor.assess(evidence)

    assert result.readiness_id == readiness.readiness_id

    assert result.resolution_id == resolved.resolution_id


def test_forecast_assumptions_preserved(assessor):

    evidence = make_evidence()

    result = assessor.assess(evidence)

    original_assumptions = [
        *evidence.bed_result.assessment.assumptions,
        *evidence.staff_result.assessment.assumptions,
    ]

    assert set(original_assumptions).issubset(
        set(result.assumptions)
    )


def test_assumptions_are_unique(assessor):

    result = assessor.assess(make_evidence())

    assert len(result.assumptions) == len(
        set(result.assumptions)
    )


def test_policy_versions_preserved(assessor):

    evidence = make_evidence()

    result = assessor.assess(evidence)

    assert result.coverage_policy == (
        evidence.staff_result.assessment.coverage_policy
    )

    assert result.policy_version == (
        "synthetic_emergency_capacity_v1"
    )


# ---------------------------------------------------------
# 4. Failure handling
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    [
        "bed_result",
        "staff_result",
        "equipment_snapshot",
    ],
)
def test_missing_resource_evidence(assessor, field):

    evidence = make_evidence()

    setattr(evidence, field, None)

    with pytest.raises(EmergencyEvidenceNotReadyError):

        assessor.assess(evidence)


def test_unknown_demand_scope(assessor):

    with pytest.raises(EmergencyEvidenceNotReadyError):

        assessor.assess(
            make_evidence(scope="unknown")
        )


def test_missing_requirements(assessor):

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
def test_incomplete_requirements(assessor, field):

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
def test_invalid_input(assessor, value):

    with pytest.raises(InvalidResourceDataError):

        assessor.assess(value)


@pytest.mark.parametrize(
    "seconds",
    [-1000, 1000],
)
def test_stale_or_future_equipment_snapshot(
    assessor,
    seconds,
):

    evidence = make_evidence()

    evidence.equipment_snapshot.captured_at = (
        utc_now() + timedelta(seconds=seconds)
    )

    with pytest.raises(EmergencyEvidenceNotReadyError):

        assessor.assess(evidence)


@pytest.mark.parametrize(
    "quantity",
    [4, 10, 100],
)
def test_contradictory_included_bed_demand(
    assessor,
    quantity,
):

    with pytest.raises(InvalidResourceDataError):

        assessor.assess(
            make_evidence(
                scope="included_in_forecast",
                beds=quantity,
            )
        )


def test_corrupted_equipment_snapshot(assessor):

    evidence = make_evidence()

    object.__setattr__(
        evidence.equipment_snapshot,
        "total_equipment",
        999,
    )

    with pytest.raises(InvalidResourceDataError):

        assessor.assess(evidence)


def test_validation_failure_blocks_all_calculations(assessor):

    evidence = make_evidence()

    evidence.equipment_snapshot = None

    with (
        patch.object(
            EmergencyBedAssessor,
            "_calculate",
        ) as bed,
        patch.object(
            EmergencyStaffAssessor,
            "_calculate",
        ) as staff,
        patch.object(
            EmergencyEquipmentAssessor,
            "_calculate",
        ) as equipment,
    ):

        with pytest.raises(EmergencyEvidenceNotReadyError):

            assessor.assess(evidence)

    bed.assert_not_called()
    staff.assert_not_called()
    equipment.assert_not_called()


@pytest.mark.parametrize(
    "component",
    [
        EmergencyBedAssessor,
        EmergencyStaffAssessor,
        EmergencyEquipmentAssessor,
    ],
)
def test_calculation_failure_propagates(
    assessor,
    component,
):

    evidence = make_evidence()

    with patch.object(
        component,
        "_calculate",
        side_effect=InvalidResourceDataError(
            "Synthetic calculation failure."
        ),
    ):

        with pytest.raises(
            InvalidResourceDataError,
            match="Synthetic calculation failure",
        ):

            assessor.assess(evidence)


# ---------------------------------------------------------
# 5. Defensive provenance checks
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "field,value,message",
    [
        (
            "evidence_id",
            "WRONG-EVIDENCE",
            "Readiness evidence reference mismatch",
        ),
        (
            "department_code",
            "MED",
            "Readiness department mismatch",
        ),
        (
            "evidence_refs",
            ["WRONG-REFERENCE"],
            "Readiness evidence references mismatch",
        ),
        (
            "ready",
            False,
            "Emergency evidence is not ready",
        ),
    ],
)
def test_invalid_readiness_provenance(
    assessor,
    field,
    value,
    message,
):

    evidence = make_evidence()

    validated, readiness, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    object.__setattr__(readiness, field, value)

    with patch.object(
        assessor._validator,
        "validate",
        return_value=(validated, readiness, resolved),
    ):

        with pytest.raises(
            InvalidResourceDataError,
            match=message,
        ):

            assessor.assess(evidence)


@pytest.mark.parametrize(
    "field,value",
    [
        ("context_id", "WRONG-CONTEXT"),
        ("requirements_id", "WRONG-REQUIREMENTS"),
        ("source_reference", "WRONG-SOURCE"),
        ("demand_scope", "additional_to_forecast"),
    ],
)
def test_invalid_resolved_demand_provenance(
    assessor,
    field,
    value,
):

    evidence = make_evidence(
        scope="included_in_forecast",
    )

    validated, readiness, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    object.__setattr__(resolved, field, value)

    with patch.object(
        assessor._validator,
        "validate",
        return_value=(validated, readiness, resolved),
    ):

        with pytest.raises(
            InvalidResourceDataError,
            match="Resolved emergency demand provenance mismatch",
        ):

            assessor.assess(evidence)


# ---------------------------------------------------------
# 6. Safety, immutability and serialization
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_safety_flags(assessor, scope):

    result = assessor.assess(
        make_evidence(scope=scope)
    )

    assert result.synthetic_only is True

    assert result.executable is False

    assert result.execution_performed is False

    assert result.resource_change_requires_approval is True

    assert result.backend_revalidation_required is True


def test_input_not_mutated(assessor):

    evidence = make_evidence()

    before = evidence.model_dump(mode="json")

    assessor.assess(evidence)

    assert evidence.model_dump(mode="json") == before


def test_result_independent_of_input(assessor):

    evidence = make_evidence()

    result = assessor.assess(evidence)

    before = result.model_dump(mode="json")

    evidence.agent_input.context.expected_arrivals = 1000

    evidence.equipment_snapshot = None

    assert result.model_dump(mode="json") == before


def test_repeatable_shortage_calculations(assessor):

    evidence = make_evidence()

    first = assessor.assess(evidence)

    second = assessor.assess(evidence)

    assert shortages(first) == shortages(second)

    assert first.bed_assessment == second.bed_assessment

    assert first.staff_assessments == second.staff_assessments

    assert first.equipment_assessments == (
        second.equipment_assessments
    )

    assert first.evidence_refs == second.evidence_refs

    assert first.assessment_id != second.assessment_id


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_json_roundtrip(assessor, scope):

    result = assessor.assess(
        make_evidence(scope=scope)
    )

    restored = EmergencyCapacityAssessment.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result

    assert shortages(restored) == shortages(result)


def test_no_joint_feasibility_claim(assessor):

    result = assessor.assess(make_evidence())

    assert (
        "Independent resource assessments do not establish joint feasibility."
        in result.assumptions
    )

    assert result.executable is False


def test_hypothetical_capacity_not_counted(assessor):

    evidence = make_evidence(
        scope="included_in_forecast",
    )

    result = assessor.assess(evidence)

    assert shortages(result) == (2, 3, 2)

    assert (
        "Hypothetical optimization results are not counted as current capacity."
        in result.assumptions
    )
