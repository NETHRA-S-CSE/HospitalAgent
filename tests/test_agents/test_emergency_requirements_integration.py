"""End-to-end emergency requirements integration audit."""

import runpy
from datetime import timedelta

import pytest

from agents.core.models import utc_now
from agents.core.emergency_models import EmergencyEvidence

from agents.core.emergency_demand_models import (
    ResolvedEmergencyDemand,
)

from agents.core.exceptions import InvalidResourceDataError

from agents.tools.emergency_evidence_gate import (
    EmergencyEvidenceNotReadyError,
)

from agents.tools.emergency_demand_validator import (
    EmergencyDemandValidator,
)


make_evidence = runpy.run_path(
    "tests/test_agents/test_emergency_demand_validator.py"
)["make_evidence"]


@pytest.fixture
def validator():

    return EmergencyDemandValidator()


@pytest.mark.parametrize(
    "scope,expected_beds,expected_staff",
    [
        ("included_in_forecast", 0, 0),
        ("additional_to_forecast", 3, 3),
    ],
)
def test_complete_pipeline(
    validator,
    scope,
    expected_beds,
    expected_staff,
):

    evidence = make_evidence(scope=scope)

    validated, readiness, resolved = (
        validator.validate(evidence)
    )

    assert readiness.ready is True

    assert readiness.issue_count == 0

    assert validated.has_all_resource_evidence

    assert resolved.incremental_bed_demand == expected_beds

    assert (
        resolved.total_incremental_staff_demand
        == expected_staff
    )


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_evidence_json_pipeline(validator, scope):

    evidence = make_evidence(scope=scope)

    restored = EmergencyEvidence.model_validate_json(
        evidence.model_dump_json()
    )

    validated, readiness, resolved = (
        validator.validate(restored)
    )

    assert readiness.ready

    assert validated.evidence_id == evidence.evidence_id

    assert resolved.demand_scope == scope


def test_forecast_timestamp_provenance(validator):

    validated, readiness, _ = validator.validate(
        make_evidence()
    )

    for result in (
        validated.bed_result,
        validated.staff_result,
    ):

        assessment = result.assessment

        assert assessment.forecast_generated_at is not None

        assert (
            result.snapshot.captured_at
            <= assessment.forecast_generated_at
            <= assessment.created_at
            <= readiness.evaluated_at
        )

        assert (
            assessment.forecast_id
            in readiness.evidence_refs
        )


def test_complete_provenance_chain(validator):

    validated, readiness, resolved = (
        validator.validate(make_evidence())
    )

    context = validated.agent_input.context

    references = readiness.evidence_refs

    assert readiness.evidence_id == validated.evidence_id

    assert resolved.context_id == context.context_id

    assert (
        resolved.requirements_id
        == context.resource_requirements.requirements_id
    )

    assert resolved.context_id in references

    assert resolved.requirements_id in references

    assert len(references) == len(set(references))

    assert set(references) == set(
        validated.collect_evidence_refs()
    )


def test_repeated_validation_consistency(validator):

    evidence = make_evidence(
        scope="additional_to_forecast"
    )

    _, first_readiness, first = validator.validate(evidence)

    _, second_readiness, second = validator.validate(evidence)

    assert first_readiness.ready

    assert second_readiness.ready

    assert first.model_dump(
        exclude={"resolution_id"}
    ) == second.model_dump(
        exclude={"resolution_id"}
    )


def test_original_evidence_unchanged(validator):

    evidence = make_evidence()

    before = evidence.model_dump(mode="json")

    validator.validate(evidence)

    assert evidence.model_dump(mode="json") == before


def test_resolution_serialization(validator):

    _, _, resolved = validator.validate(
        make_evidence(
            scope="additional_to_forecast"
        )
    )

    restored = ResolvedEmergencyDemand.model_validate_json(
        resolved.model_dump_json()
    )

    assert restored.model_dump(mode="json") == (
        resolved.model_dump(mode="json")
    )


@pytest.mark.parametrize(
    "resource",
    ["bed_result", "staff_result"],
)
def test_missing_original_forecast_timestamp(
    validator,
    resource,
):

    evidence = make_evidence()

    result = getattr(evidence, resource)

    result.assessment.forecast_generated_at = None

    with pytest.raises(EmergencyEvidenceNotReadyError):

        validator.validate(evidence)


def test_stale_equipment_snapshot_blocked(validator):

    evidence = make_evidence()

    evidence.equipment_snapshot.captured_at = (
        utc_now() - timedelta(hours=1)
    )

    with pytest.raises(EmergencyEvidenceNotReadyError):

        validator.validate(evidence)


def test_future_equipment_snapshot_blocked(validator):

    evidence = make_evidence()

    evidence.equipment_snapshot.captured_at = (
        utc_now() + timedelta(hours=1)
    )

    with pytest.raises(EmergencyEvidenceNotReadyError):

        validator.validate(evidence)


def test_unknown_scope_after_valid_evidence(validator):

    evidence = make_evidence()

    validator.validate(evidence)

    evidence.agent_input.context.demand_scope = "unknown"

    with pytest.raises(EmergencyEvidenceNotReadyError):

        validator.validate(evidence)


def test_missing_requirements_after_validation(validator):

    evidence = make_evidence()

    validator.validate(evidence)

    evidence.agent_input.context.resource_requirements = None

    with pytest.raises(InvalidResourceDataError):

        validator.validate(evidence)


def test_hypothetical_optimization_not_counted_as_capacity(
    validator,
):

    validated, _, resolved = validator.validate(
        make_evidence(
            scope="additional_to_forecast"
        )
    )

    assert validated.bed_projected_shortage == 2

    assert validated.staff_projected_shortage == 3

    assert resolved.incremental_bed_demand == 3

    assert resolved.total_incremental_staff_demand == 3


def test_equipment_demand_independent_of_scope(validator):

    _, _, included = validator.validate(
        make_evidence(
            scope="included_in_forecast"
        )
    )

    _, _, additional = validator.validate(
        make_evidence(
            scope="additional_to_forecast"
        )
    )

    assert (
        included.explicit_equipment_demand
        == additional.explicit_equipment_demand
    )


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_end_to_end_safety_flags(validator, scope):

    results = validator.validate(
        make_evidence(scope=scope)
    )

    for result in results:

        assert result.synthetic_only is True

        assert result.executable is False

        assert result.execution_performed is False

        assert result.resource_change_requires_approval is True

        assert result.backend_revalidation_required is True
