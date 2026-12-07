"""Offline validation tests for Bed Agent models."""

import pytest

from pydantic import ValidationError

from agents.core.enums import (
    AgentName,
    EventType,
    FindingStatus,
    FindingSeverity,
)

from agents.core.models import (
    HospitalEvent,
    AgentFinding,
)

from agents.core.bed_agent_models import (
    BedReasoning,
    BedAgentResult,
)

from agents.tools.mock_provider import (
    MockResourceProvider,
)

from agents.tools.mock_forecast_provider import (
    MockForecastProvider,
)

from agents.tools.mock_planning_provider import (
    MockOptimizationProvider,
    MockSimulationProvider,
)

from agents.tools.resource_adapter import (
    ResourceAdapter,
)

from agents.tools.forecasting_adapter import (
    ForecastingAdapter,
)

from agents.tools.optimization_adapter import (
    OptimizationAdapter,
)

from agents.tools.simulation_adapter import (
    SimulationAdapter,
)


def make_result(department="ICU"):

    event = HospitalEvent(
        event_type=EventType.RESOURCE_CHECK,
        department_code=department,
        description="Synthetic bed capacity assessment.",
        forecast_hours=6,
    )

    snapshot = ResourceAdapter(
        MockResourceProvider()
    ).get_bed_snapshot(department)

    assessment = ForecastingAdapter(
        MockForecastProvider()
    ).assess_bed_demand(snapshot, 6)

    evidence_refs = [
        snapshot.snapshot_id,
        assessment.assessment_id,
        assessment.forecast_id,
    ]

    shortage = assessment.projected_shortage

    outcome = (
        "shortage_detected"
        if shortage > 0
        else "no_shortage"
    )

    recommendation = (
        "request_optimization"
        if shortage > 0
        else "continue_monitoring"
    )

    reasoning = BedReasoning(
        department_code=department,
        outcome=outcome,
        projected_shortage=shortage,
        recommendation=recommendation,
        evidence_refs=evidence_refs,
    )

    finding = AgentFinding(
        agent_name=AgentName.BED,
        department_code=department,
        status=FindingStatus.SUCCESS,
        severity=(
            FindingSeverity.WARNING
            if shortage > 0
            else FindingSeverity.INFO
        ),
        summary="Synthetic capacity assessment.",
        evidence_refs=evidence_refs,
    )

    return BedAgentResult(
        event=event,
        outcome=outcome,
        snapshot=snapshot,
        assessment=assessment,
        reasoning=reasoning,
        reasoning_source="deterministic_fallback",
        finding=finding,
    )


@pytest.fixture
def result():

    return make_result()


def test_valid_shortage_result(result):

    assert result.outcome == "shortage_detected"

    assert result.assessment.projected_shortage == 2

    assert result.executable is False


def test_valid_no_shortage_result():

    result = make_result("MED")

    assert result.outcome == "no_shortage"

    assert result.assessment.projected_shortage == 0


def test_approval_controls(result):

    assert result.resource_change_requires_approval

    assert result.backend_revalidation_required

    assert result.execution_performed is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("executable", True),
        ("execution_performed", True),
        ("resource_change_requires_approval", False),
        ("backend_revalidation_required", False),
    ],
)
def test_safety_controls_cannot_be_overridden(
    result,
    field,
    value,
):

    data = result.model_dump()

    data[field] = value

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_wrong_reasoning_shortage(result):

    data = result.model_dump()

    data["reasoning"]["projected_shortage"] = 99

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_wrong_reasoning_department(result):

    data = result.model_dump()

    data["reasoning"]["department_code"] = "ER"

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_hallucinated_evidence_reference(result):

    data = result.model_dump()

    data["reasoning"]["evidence_refs"].append(
        "invented-resource"
    )

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_missing_evidence_reference(result):

    data = result.model_dump()

    data["reasoning"]["evidence_refs"].pop()

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_wrong_recommendation(result):

    data = result.model_dump()

    data["reasoning"]["recommendation"] = (
        "continue_monitoring"
    )

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_unsupported_recommendation(result):

    data = result.model_dump()

    data["reasoning"]["recommendation"] = (
        "transfer_patient"
    )

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_wrong_finding_agent(result):

    data = result.model_dump()

    data["finding"]["agent_name"] = "staff_agent"

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_wrong_snapshot_reference(result):

    data = result.model_dump()

    data["assessment"]["snapshot_id"] = "wrong"

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_wrong_forecast_horizon(result):

    data = result.model_dump()

    data["assessment"]["forecast_hours"] = 12

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_missing_snapshot(result):

    data = result.model_dump()

    data["snapshot"] = None

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_wrong_capacity(result):

    data = result.model_dump()

    data["assessment"]["available_beds"] = 2

    data["assessment"]["projected_shortage"] = 1

    data["reasoning"]["projected_shortage"] = 1

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_false_no_shortage_outcome(result):

    data = result.model_dump()

    data["outcome"] = "no_shortage"

    data["reasoning"]["outcome"] = "no_shortage"

    data["reasoning"]["recommendation"] = (
        "continue_monitoring"
    )

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_failed_outcome_requires_error(result):

    data = result.model_dump()

    data["outcome"] = "failed"

    data["reasoning"]["outcome"] = "failed"

    data["reasoning"]["recommendation"] = (
        "retry_analysis"
    )

    data["finding"]["status"] = "failed"

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_unknown_result_field(result):

    data = result.model_dump()

    data["execute_now"] = True

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_unique_run_ids():

    first = make_result()

    second = make_result()

    assert first.run_id != second.run_id


def make_planning_result(result):

    optimization = OptimizationAdapter(
        MockOptimizationProvider("feasible")
    ).optimize(result.assessment)

    simulation = SimulationAdapter(
        MockSimulationProvider()
    ).simulate(
        result.assessment,
        optimization,
    )

    data = result.model_dump()

    data["optimization"] = optimization.model_dump()

    data["simulation"] = simulation.model_dump()

    data["outcome"] = "synthetic_plan_review"

    data["reasoning"]["outcome"] = (
        "synthetic_plan_review"
    )

    data["reasoning"]["recommendation"] = (
        "review_hypothetical_plan"
    )

    references = [
        optimization.optimization_id,
        simulation.simulation_id,
    ]

    data["reasoning"]["evidence_refs"].extend(
        references
    )

    data["finding"]["evidence_refs"].extend(
        references
    )

    return data


def test_valid_planning_result(result):

    data = make_planning_result(result)

    validated = BedAgentResult.model_validate(data)

    assert validated.optimization.status == "feasible"

    assert validated.simulation.simulated_shortage == 0

    assert validated.executable is False


def test_wrong_optimization_reference(result):

    data = make_planning_result(result)

    data["optimization"]["assessment_id"] = "wrong"

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_wrong_simulation_reference(result):

    data = make_planning_result(result)

    data["simulation"]["optimization_id"] = "wrong"

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_simulation_without_optimization(result):

    data = make_planning_result(result)

    data["optimization"] = None

    with pytest.raises(ValidationError):

        BedAgentResult.model_validate(data)


def test_simulation_is_optional(result):

    data = make_planning_result(result)

    simulation_id = data["simulation"]["simulation_id"]

    data["simulation"] = None

    data["reasoning"]["evidence_refs"].remove(
        simulation_id
    )

    data["finding"]["evidence_refs"].remove(
        simulation_id
    )

    validated = BedAgentResult.model_validate(data)

    assert validated.simulation is None

    assert validated.outcome == "synthetic_plan_review"
