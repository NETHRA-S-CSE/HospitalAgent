"""Tests for deterministic emergency bed assessment."""

import runpy

from datetime import timedelta
from pathlib import Path

import pytest

from agents.core.models import utc_now

from agents.core.exceptions import (
    InvalidResourceDataError,
)

from agents.core.emergency_capacity_models import (
    EmergencyBedAssessment,
)

from agents.tools.emergency_bed_assessor import (
    EmergencyBedAssessor,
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

    return EmergencyBedAssessor()


def test_additional_emergency_demand(assessor):

    evidence = make_evidence(
        scope="additional_to_forecast",
        beds=3,
    )

    result = assessor.assess(evidence)

    assert isinstance(
        result,
        EmergencyBedAssessment,
    )

    assert result.baseline_demand == 3
    assert result.incremental_demand == 3
    assert result.available_beds == 1
    assert result.adjusted_demand == 6
    assert result.baseline_shortage == 2
    assert result.adjusted_shortage == 5
    assert result.shortage_increase == 3
    assert result.optimization_required is True


def test_included_emergency_demand(assessor):

    evidence = make_evidence(
        scope="included_in_forecast",
        beds=3,
    )

    result = assessor.assess(evidence)

    assert result.baseline_demand == 3
    assert result.incremental_demand == 0
    assert result.adjusted_demand == 3
    assert result.baseline_shortage == 2
    assert result.adjusted_shortage == 2
    assert result.shortage_increase == 0


@pytest.mark.parametrize(
    "quantity",
    [0, 1, 2, 3, 10, 100],
)
def test_additional_demand_quantities(
    assessor,
    quantity,
):

    evidence = make_evidence(
        scope="additional_to_forecast",
        beds=quantity,
    )

    result = assessor.assess(evidence)

    assert result.incremental_demand == quantity

    assert result.adjusted_demand == (
        3 + quantity
    )

    assert result.adjusted_shortage == (
        2 + quantity
    )


@pytest.mark.parametrize(
    "quantity",
    [0, 1, 2, 3],
)
def test_included_demand_quantities(
    assessor,
    quantity,
):

    evidence = make_evidence(
        scope="included_in_forecast",
        beds=quantity,
    )

    result = assessor.assess(evidence)

    assert result.incremental_demand == 0
    assert result.adjusted_demand == 3
    assert result.adjusted_shortage == 2


@pytest.mark.parametrize(
    "quantity",
    [4, 10, 100],
)
def test_included_demand_exceeds_forecast(
    assessor,
    quantity,
):

    evidence = make_evidence(
        scope="included_in_forecast",
        beds=quantity,
    )

    with pytest.raises(InvalidResourceDataError):

        assessor.assess(evidence)


@pytest.mark.parametrize(
    "arrivals",
    [0, 1, 4, 100, 1000],
)
def test_arrivals_do_not_infer_bed_demand(
    assessor,
    arrivals,
):

    evidence = make_evidence(
        scope="additional_to_forecast",
        beds=3,
    )

    evidence.agent_input.context.expected_arrivals = (
        arrivals
    )

    result = assessor.assess(evidence)

    assert result.incremental_demand == 3
    assert result.adjusted_shortage == 5


def test_preserve_snapshot_reference(assessor):

    evidence = make_evidence()

    result = assessor.assess(evidence)

    assert (
        result.snapshot_id
        == evidence.bed_result.snapshot.snapshot_id
    )


def test_preserve_forecast_reference(assessor):

    evidence = make_evidence()

    result = assessor.assess(evidence)

    assert (
        result.forecast_id
        == evidence.bed_result.assessment.forecast_id
    )


def test_preserve_assessment_reference(assessor):

    evidence = make_evidence()

    result = assessor.assess(evidence)

    assert (
        result.baseline_assessment_id
        == evidence.bed_result.assessment.assessment_id
    )


def test_preserve_observed_availability(assessor):

    evidence = make_evidence()

    result = assessor.assess(evidence)

    assert (
        result.available_beds
        == evidence.bed_result.snapshot.available_beds
    )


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

    evidence.agent_input.context.resource_requirements = (
        None
    )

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


def test_stale_equipment_evidence_rejected(assessor):

    evidence = make_evidence()

    evidence.equipment_snapshot.captured_at = (
        utc_now() - timedelta(seconds=1000)
    )

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ):

        assessor.assess(evidence)


def test_future_equipment_evidence_rejected(assessor):

    evidence = make_evidence()

    evidence.equipment_snapshot.captured_at = (
        utc_now() + timedelta(seconds=1000)
    )

    with pytest.raises(
        EmergencyEvidenceNotReadyError
    ):

        assessor.assess(evidence)


def test_corrupted_bed_assessment_rejected(assessor):

    evidence = make_evidence()

    object.__setattr__(
        evidence.bed_result.assessment,
        "projected_shortage",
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


def test_internal_incremental_demand_mismatch(
    assessor,
):

    evidence = make_evidence(
        scope="additional_to_forecast",
    )

    validated, _, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    resolved.incremental_bed_demand = 100

    with pytest.raises(
        InvalidResourceDataError,
        match="incremental bed demand mismatch",
    ):

        assessor._calculate(
            validated,
            resolved,
        )


def test_internal_snapshot_reference_mismatch(
    assessor,
):

    evidence = make_evidence()

    validated, _, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    object.__setattr__(
        validated.bed_result.assessment,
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


def test_internal_availability_mismatch(assessor):

    evidence = make_evidence()

    validated, _, resolved = (
        EmergencyDemandValidator().validate(evidence)
    )

    object.__setattr__(
        validated.bed_result.assessment,
        "available_beds",
        100,
    )

    with pytest.raises(
        InvalidResourceDataError,
        match="availability mismatch",
    ):

        assessor._calculate(
            validated,
            resolved,
        )


def test_hypothetical_optimization_not_counted(
    assessor,
):

    evidence = make_evidence(
        scope="additional_to_forecast",
        beds=3,
    )

    result = assessor.assess(evidence)

    assert result.available_beds == 1

    assert result.baseline_shortage == 2

    assert result.adjusted_shortage == 5


def test_input_not_mutated(assessor):

    evidence = make_evidence()

    before = evidence.model_dump(mode="json")

    assessor.assess(evidence)

    assert (
        evidence.model_dump(mode="json")
        == before
    )


def test_repeatable_calculation(assessor):

    evidence = make_evidence(
        scope="additional_to_forecast",
    )

    first = assessor.assess(evidence)

    second = assessor.assess(evidence)

    assert first == second


def test_json_roundtrip(assessor):

    result = assessor.assess(
        make_evidence()
    )

    restored = EmergencyBedAssessment.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_result_independent_of_original_evidence(
    assessor,
):

    evidence = make_evidence(
        scope="additional_to_forecast",
        beds=3,
    )

    result = assessor.assess(evidence)

    evidence.agent_input.context.resource_requirements.required_beds = 100

    assert result.incremental_demand == 3

    assert result.adjusted_shortage == 5
