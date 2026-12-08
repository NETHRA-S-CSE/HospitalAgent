"""Verify specialized agent outcome eligibility for emergency readiness."""

import pytest

from agents.core.models import HospitalEvent

from agents.core.emergency_models import (
    EmergencyAgentInput,
    EmergencyContext,
    EmergencyEvidence,
)

from agents.core.staff_agent_models import StaffAgentInput

from agents.bed_agent import BedAgent

from agents.staff_agent import StaffAgent

from agents.tools.mock_provider import MockResourceProvider

from agents.tools.resource_adapter import ResourceAdapter

from agents.tools.mock_forecast_provider import (
    MockForecastProvider,
)

from agents.tools.forecasting_adapter import (
    ForecastingAdapter,
)

from agents.tools.mock_planning_provider import (
    MockOptimizationProvider,
)

from agents.tools.optimization_adapter import (
    OptimizationAdapter,
)

from agents.tools.mock_staff_provider import (
    MockStaffProvider,
)

from agents.tools.staff_resource_adapter import (
    StaffResourceAdapter,
)

from agents.tools.mock_staff_forecast_provider import (
    MockStaffForecastProvider,
)

from agents.tools.staff_forecasting_adapter import (
    StaffForecastingAdapter,
)

from agents.tools.mock_staff_optimization_provider import (
    MockStaffOptimizationProvider,
)

from agents.tools.staff_optimization_adapter import (
    StaffOptimizationAdapter,
)

from agents.tools.mock_equipment_provider import (
    MockEquipmentProvider,
)

from agents.tools.equipment_resource_adapter import (
    EquipmentResourceAdapter,
)

from agents.tools.emergency_readiness_validator import (
    EmergencyReadinessValidator,
)

from agents.demo_staff_node import (
    build_demo_bed_agent,
    build_demo_staff_agent,
)


class FailingBedProvider(MockResourceProvider):

    def list_beds(self, department_code):

        raise RuntimeError(
            "Synthetic bed provider failure."
        )


class FailingStaffProvider(MockStaffProvider):

    def list_staff(self, department_code, shift):

        raise RuntimeError(
            "Synthetic staff provider failure."
        )


@pytest.fixture
def agent_input():

    return EmergencyAgentInput(
        event=HospitalEvent(
            event_type="emergency_surge",
            department_code="ICU",
            description="Synthetic agent outcome verification.",
            forecast_hours=6,
        ),
        shift="day",
        context=EmergencyContext(
            expected_arrivals=3,
            demand_scope="included_in_forecast",
        ),
    )


def make_bed_agent(scenario):

    if scenario == "feasible":

        return build_demo_bed_agent()

    provider = (
        FailingBedProvider()
        if scenario == "failure"
        else MockResourceProvider()
    )

    optimizer = (
        None
        if scenario in ("failure", "no_optimizer")
        else OptimizationAdapter(
            MockOptimizationProvider(scenario)
        )
    )

    return BedAgent(
        resources=ResourceAdapter(provider),
        forecasts=ForecastingAdapter(
            MockForecastProvider()
        ),
        optimizer=optimizer,
    )


def make_staff_agent(scenario):

    if scenario == "feasible":

        return build_demo_staff_agent()

    provider = (
        FailingStaffProvider()
        if scenario == "failure"
        else MockStaffProvider()
    )

    optimizer = (
        None
        if scenario in ("failure", "no_optimizer")
        else StaffOptimizationAdapter(
            MockStaffOptimizationProvider(
                status=scenario
            )
        )
    )

    return StaffAgent(
        resources=StaffResourceAdapter(provider),
        forecasts=StaffForecastingAdapter(
            MockStaffForecastProvider()
        ),
        optimizer=optimizer,
    )


def make_evidence(
    agent_input,
    bed_scenario="feasible",
    staff_scenario="feasible",
):

    bed_result = make_bed_agent(
        bed_scenario
    ).run(
        agent_input.event
    )

    staff_result = make_staff_agent(
        staff_scenario
    ).run(
        StaffAgentInput(
            event=agent_input.event,
            shift=agent_input.shift,
        )
    )

    equipment = EquipmentResourceAdapter(
        MockEquipmentProvider()
    ).get_equipment_snapshot("ICU")

    return EmergencyEvidence(
        agent_input=agent_input,
        bed_result=bed_result,
        staff_result=staff_result,
        equipment_snapshot=equipment,
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
@pytest.mark.parametrize(
    "scenario,expected_outcome,expected_ready",
    [
        (
            "feasible",
            "synthetic_plan_review",
            True,
        ),
        (
            "infeasible",
            "optimization_infeasible",
            True,
        ),
        (
            "no_optimizer",
            "shortage_detected",
            True,
        ),
        (
            "insufficient_data",
            "insufficient_data",
            False,
        ),
        (
            "failure",
            "failed",
            False,
        ),
    ],
)
def test_agent_outcome_eligibility(
    agent_input,
    resource,
    scenario,
    expected_outcome,
    expected_ready,
):

    evidence = make_evidence(
        agent_input,
        bed_scenario=(
            scenario
            if resource == "bed"
            else "feasible"
        ),
        staff_scenario=(
            scenario
            if resource == "staff"
            else "feasible"
        ),
    )

    agent_result = getattr(
        evidence,
        f"{resource}_result",
    )

    assert agent_result.outcome == expected_outcome

    readiness = EmergencyReadinessValidator().evaluate(
        evidence
    )

    assert readiness.ready is expected_ready

    unusable_issues = [
        issue
        for issue in readiness.issues
        if issue.code == f"unusable_{resource}_result"
    ]

    assert bool(
        unusable_issues
    ) is not expected_ready

    for issue in unusable_issues:

        assert agent_result.run_id in issue.evidence_refs


def test_both_agents_infeasible(
    agent_input,
):

    evidence = make_evidence(
        agent_input,
        bed_scenario="infeasible",
        staff_scenario="infeasible",
    )

    readiness = EmergencyReadinessValidator().evaluate(
        evidence
    )

    assert readiness.ready is True

    assert evidence.bed_projected_shortage > 0

    assert evidence.staff_projected_shortage > 0

    assert readiness.executable is False


def test_both_agents_fail(
    agent_input,
):

    evidence = make_evidence(
        agent_input,
        bed_scenario="failure",
        staff_scenario="failure",
    )

    readiness = EmergencyReadinessValidator().evaluate(
        evidence
    )

    codes = {
        issue.code
        for issue in readiness.issues
    }

    assert readiness.ready is False

    assert "unusable_bed_result" in codes

    assert "unusable_staff_result" in codes

    assert "missing_bed_assessment" in codes

    assert "missing_staff_assessment" in codes


def test_both_agents_insufficient_data(
    agent_input,
):

    evidence = make_evidence(
        agent_input,
        bed_scenario="insufficient_data",
        staff_scenario="insufficient_data",
    )

    readiness = EmergencyReadinessValidator().evaluate(
        evidence
    )

    codes = {
        issue.code
        for issue in readiness.issues
    }

    assert readiness.ready is False

    assert "unusable_bed_result" in codes

    assert "unusable_staff_result" in codes


def test_hypothetical_optimization_does_not_remove_shortage(
    agent_input,
):

    evidence = make_evidence(agent_input)

    readiness = EmergencyReadinessValidator().evaluate(
        evidence
    )

    assert readiness.ready is True

    assert evidence.bed_projected_shortage == 2

    assert evidence.staff_projected_shortage == 3

    assert readiness.execution_performed is False


@pytest.mark.parametrize(
    "scenario",
    [
        "feasible",
        "infeasible",
        "no_optimizer",
        "insufficient_data",
        "failure",
    ],
)
def test_safety_flags_for_all_scenarios(
    agent_input,
    scenario,
):

    evidence = make_evidence(
        agent_input,
        bed_scenario=scenario,
        staff_scenario=scenario,
    )

    readiness = EmergencyReadinessValidator().evaluate(
        evidence
    )

    assert readiness.synthetic_only is True

    assert readiness.executable is False

    assert readiness.execution_performed is False

    assert readiness.resource_change_requires_approval is True

    assert readiness.backend_revalidation_required is True


def test_outcome_validation_preserves_input(
    agent_input,
):

    evidence = make_evidence(
        agent_input,
        bed_scenario="infeasible",
        staff_scenario="insufficient_data",
    )

    before = evidence.model_dump(mode="json")

    EmergencyReadinessValidator().evaluate(evidence)

    assert evidence.model_dump(mode="json") == before
