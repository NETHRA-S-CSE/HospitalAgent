"""Offline tests for the Bed Management Agent workflow."""

import pytest

from pydantic import ValidationError

from agents.bed_agent import BedAgent

from agents.core.enums import DataSource

from agents.core.models import HospitalEvent

from agents.tools.mock_provider import MockResourceProvider

from agents.tools.mock_forecast_provider import (
    MockForecastProvider,
)

from agents.tools.mock_planning_provider import (
    MockOptimizationProvider,
    MockSimulationProvider,
)

from agents.tools.resource_adapter import ResourceAdapter
from agents.tools.forecasting_adapter import ForecastingAdapter
from agents.tools.optimization_adapter import OptimizationAdapter
from agents.tools.simulation_adapter import SimulationAdapter


def make_event(
    department="ICU",
    hours=6,
    event_type="resource_check",
):

    return HospitalEvent(
        event_type=event_type,
        department_code=department,
        description="Synthetic bed assessment.",
        forecast_hours=hours,
    )


def make_agent(
    scenario="insufficient_data",
    optimization=True,
    simulation=True,
):

    return BedAgent(
        resources=ResourceAdapter(
            MockResourceProvider()
        ),

        forecasts=ForecastingAdapter(
            MockForecastProvider()
        ),

        optimizer=(
            OptimizationAdapter(
                MockOptimizationProvider(scenario)
            )
            if optimization
            else None
        ),

        simulator=(
            SimulationAdapter(
                MockSimulationProvider()
            )
            if simulation
            else None
        ),
    )


class FailingResourceProvider:

    data_source = DataSource.SYNTHETIC_MOCK

    def list_beds(self, department_code):

        raise TimeoutError("Synthetic timeout.")


class FailingForecastProvider:

    data_source = DataSource.SYNTHETIC_MOCK

    def predict_bed_demand(self, request):

        raise TimeoutError("Synthetic timeout.")


class FailingOptimizationProvider:

    data_source = DataSource.SYNTHETIC_MOCK

    def optimize_beds(self, request):

        raise TimeoutError("Synthetic timeout.")


class FailingSimulationProvider:

    data_source = DataSource.SYNTHETIC_MOCK

    def simulate_bed_plan(self, request):

        raise TimeoutError("Synthetic timeout.")


def test_feasible_workflow():

    result = make_agent("feasible").run(
        make_event()
    )

    assert result.outcome == "synthetic_plan_review"

    assert result.snapshot.available_beds == 1

    assert result.assessment.projected_shortage == 2

    assert result.optimization.status == "feasible"

    assert result.simulation.simulated_shortage == 0


def test_no_shortage():

    result = make_agent("feasible").run(
        make_event("MED")
    )

    assert result.outcome == "no_shortage"

    assert result.assessment.projected_shortage == 0

    assert result.optimization is None

    assert result.simulation is None


def test_infeasible_optimization():

    result = make_agent("infeasible").run(
        make_event()
    )

    assert result.outcome == "optimization_infeasible"

    assert result.simulation is None

    assert result.reasoning.recommendation == (
        "escalate_shortage"
    )


def test_insufficient_data():

    result = make_agent().run(make_event())

    assert result.outcome == "insufficient_data"

    assert result.optimization.status == (
        "insufficient_data"
    )

    assert result.simulation is None


def test_optimizer_not_configured():

    result = make_agent(
        optimization=False
    ).run(make_event())

    assert result.outcome == "shortage_detected"

    assert result.optimization is None

    assert result.reasoning.recommendation == (
        "request_optimization"
    )


def test_simulation_optional():

    result = make_agent(
        "feasible",
        simulation=False,
    ).run(make_event())

    assert result.outcome == "synthetic_plan_review"

    assert result.simulation is None


def test_unknown_department():

    result = make_agent().run(
        make_event("UNKNOWN")
    )

    assert result.outcome == "insufficient_data"

    assert result.snapshot is None

    assert result.errors[0].error_code == (
        "invalid_resource_data"
    )


def test_unsupported_forecast_horizon():

    result = make_agent().run(
        make_event(hours=8)
    )

    assert result.outcome == "insufficient_data"

    assert result.snapshot is not None

    assert result.assessment is None

    assert result.errors[0].error_code == (
        "invalid_forecast"
    )


def test_department_normalization():

    result = make_agent().run(
        make_event("  icu  ")
    )

    assert result.event.department_code == "ICU"

    assert result.snapshot.department_code == "ICU"


def test_original_event_reference_preserved():

    event = make_event()

    result = make_agent().run(event)

    assert result.event.event_id == event.event_id


def test_invalid_event_type():

    with pytest.raises(ValueError):

        make_agent().run(
            make_event(event_type="inventory_alert")
        )


def test_invalid_event_payload():

    with pytest.raises(ValidationError):

        make_agent().run({
            "department_code": "ICU"
        })


def test_internal_state_injection_rejected():

    event = make_event().model_dump()

    event["outcome"] = "synthetic_plan_review"

    with pytest.raises(ValidationError):

        make_agent().run(event)


def test_resource_provider_failure():

    agent = BedAgent(
        resources=ResourceAdapter(
            FailingResourceProvider()
        ),

        forecasts=ForecastingAdapter(
            MockForecastProvider()
        ),
    )

    result = agent.run(make_event())

    assert result.outcome == "failed"

    assert result.snapshot is None

    assert result.errors[0].retryable is True


def test_forecast_provider_failure():

    agent = BedAgent(
        resources=ResourceAdapter(
            MockResourceProvider()
        ),

        forecasts=ForecastingAdapter(
            FailingForecastProvider()
        ),
    )

    result = agent.run(make_event())

    assert result.outcome == "failed"

    assert result.snapshot is not None

    assert result.assessment is None


def test_optimization_provider_failure():

    agent = make_agent()

    agent.optimizer = OptimizationAdapter(
        FailingOptimizationProvider()
    )

    result = agent.run(make_event())

    assert result.outcome == "failed"

    assert result.assessment.projected_shortage == 2

    assert result.optimization is None

    assert result.errors


def test_simulation_failure_preserves_evidence():

    agent = make_agent("feasible")

    agent.simulator = SimulationAdapter(
        FailingSimulationProvider()
    )

    result = agent.run(make_event())

    assert result.outcome == "synthetic_plan_review"

    assert result.optimization.status == "feasible"

    assert result.simulation is None

    assert result.errors


def test_evidence_references():

    result = make_agent("feasible").run(
        make_event()
    )

    expected = {
        result.snapshot.snapshot_id,
        result.assessment.assessment_id,
        result.assessment.forecast_id,
        result.optimization.optimization_id,
        result.simulation.simulation_id,
    }

    assert set(
        result.reasoning.evidence_refs
    ) == expected

    assert set(
        result.finding.evidence_refs
    ) == expected


def test_safety_controls():

    result = make_agent("feasible").run(
        make_event()
    )

    assert result.executable is False

    assert result.execution_performed is False

    assert result.resource_change_requires_approval

    assert result.backend_revalidation_required


def test_trace_sequence():

    result = make_agent("feasible").run(
        make_event()
    )

    activities = [
        trace.activity
        for trace in result.traces
    ]

    assert activities == [
        "resources_retrieved",
        "demand_assessed",
        "optimization_completed",
        "simulation_completed",
        "reasoning_generated",
        "result_finalized",
    ]


def test_no_shortage_skips_planning_nodes():

    result = make_agent("feasible").run(
        make_event("MED")
    )

    activities = {
        trace.activity
        for trace in result.traces
    }

    assert "optimization_completed" not in activities

    assert "simulation_completed" not in activities


def test_independent_agent_runs():

    agent = make_agent("feasible")

    first = agent.run(make_event("ICU"))

    second = agent.run(make_event("MED"))

    assert first.run_id != second.run_id

    assert first.outcome == "synthetic_plan_review"

    assert second.outcome == "no_shortage"

    assert second.optimization is None

    assert second.simulation is None


def test_emergency_event_supported():

    result = make_agent(
        optimization=False
    ).run(
        make_event(
            "ER",
            hours=12,
            event_type="emergency_surge",
        )
    )

    assert result.assessment.projected_shortage == 5


def test_dictionary_input():

    event = make_event().model_dump(mode="json")

    result = make_agent().run(event)

    assert result.event.event_id == event["event_id"]


def test_deterministic_reasoning_source():

    result = make_agent().run(make_event())

    assert result.reasoning_source == (
        "deterministic_fallback"
    )
