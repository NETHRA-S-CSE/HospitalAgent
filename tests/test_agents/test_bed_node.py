"""Tests for Bed Agent shared-state integration."""

import json

from copy import deepcopy

import pytest

from langgraph.graph import StateGraph, START, END

from agents.bed_agent import BedAgent

from agents.core.models import HospitalEvent

from agents.core.hospital_state import (
    HospitalState,
    create_initial_state,
)

from agents.core.bed_agent_models import BedAgentResult

from agents.integration.bed_node import (
    build_bed_agent_node,
)

from agents.demo_bed_node import build_demo_graph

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


def make_state(
    department="ICU",
    hours=6,
):

    event = HospitalEvent(
        event_type="resource_check",
        department_code=department,
        description="Synthetic integration test.",
        forecast_hours=hours,
    )

    state = create_initial_state(event)

    state["selected_agents"] = ["bed_agent"]

    return state


def make_agent():

    return BedAgent(
        resources=ResourceAdapter(
            MockResourceProvider()
        ),

        forecasts=ForecastingAdapter(
            MockForecastProvider()
        ),

        optimizer=OptimizationAdapter(
            MockOptimizationProvider("feasible")
        ),

        simulator=SimulationAdapter(
            MockSimulationProvider()
        ),
    )


def test_initial_agent_results_empty():

    state = make_state()

    assert state["agent_results"] == []


def test_node_records_completed_agent():

    node = build_bed_agent_node(make_agent())

    update = node(make_state())

    assert update["completed_agents"] == [
        "bed_agent"
    ]


def test_node_preserves_complete_result():

    node = build_bed_agent_node(make_agent())

    update = node(make_state())

    result = BedAgentResult.model_validate(
        update["agent_results"][0]
    )

    assert result.snapshot is not None

    assert result.assessment is not None

    assert result.optimization is not None

    assert result.simulation is not None


def test_node_preserves_event_reference():

    state = make_state()

    node = build_bed_agent_node(make_agent())

    update = node(state)

    assert (
        update["agent_results"][0]["event"]["event_id"]
        == state["event"]["event_id"]
    )


def test_node_normalizes_department():

    node = build_bed_agent_node(make_agent())

    update = node(make_state("icu"))

    assert (
        update["agent_results"][0]["event"]["department_code"]
        == "ICU"
    )


def test_node_returns_only_partial_update():

    node = build_bed_agent_node(make_agent())

    update = node(make_state())

    assert set(update) == {
        "completed_agents",
        "agent_results",
        "bed_snapshots",
        "findings",
        "errors",
        "traces",
    }


def test_node_does_not_mutate_input():

    state = make_state()

    original = deepcopy(state)

    node = build_bed_agent_node(make_agent())

    node(state)

    assert state == original


def test_node_requires_event():

    node = build_bed_agent_node(make_agent())

    with pytest.raises(
        ValueError,
        match="requires an event",
    ):

        node({
            "selected_agents": ["bed_agent"]
        })


def test_node_requires_selection():

    state = make_state()

    state["selected_agents"] = []

    node = build_bed_agent_node(make_agent())

    with pytest.raises(
        ValueError,
        match="was not selected",
    ):

        node(state)


def test_graph_integration():

    graph = build_demo_graph()

    final = graph.invoke(make_state())

    assert final["completed_agents"] == [
        "bed_agent"
    ]

    assert len(final["agent_results"]) == 1

    assert len(final["bed_snapshots"]) == 1

    assert len(final["findings"]) == 1

    assert final["errors"] == []


def test_global_state_preserved():

    initial = make_state()

    final = build_demo_graph().invoke(initial)

    for key in [
        "workflow_id",
        "event",
        "status",
        "approval_status",
        "selected_agents",
        "iteration_count",
    ]:

        assert final[key] == initial[key]


def test_no_action_proposals_created():

    final = build_demo_graph().invoke(make_state())

    assert final["proposals"] == []

    assert final["approval_status"] == "not_requested"

    result = final["agent_results"][0]

    assert result["executable"] is False

    assert result["execution_performed"] is False

    assert result["resource_change_requires_approval"]

    assert result["backend_revalidation_required"]


@pytest.mark.parametrize(
    "department,scenario,expected",
    [
        ("ICU", "feasible", "synthetic_plan_review"),

        ("MED", "feasible", "no_shortage"),

        ("ICU", "infeasible", "optimization_infeasible"),

        ("ICU", "insufficient_data", "insufficient_data"),

        ("UNKNOWN", "feasible", "insufficient_data"),
    ],
)
def test_outcome_preserved(
    department,
    scenario,
    expected,
):

    final = build_demo_graph(
        scenario
    ).invoke(make_state(department))

    assert final["agent_results"][0]["outcome"] == expected

    assert final["completed_agents"] == [
        "bed_agent"
    ]


def test_error_evidence_preserved():

    final = build_demo_graph().invoke(
        make_state("UNKNOWN")
    )

    assert final["bed_snapshots"] == []

    assert final["errors"]

    assert final["errors"] == (
        final["agent_results"][0]["errors"]
    )

    assert len(final["findings"]) == 1


def test_trace_evidence_preserved():

    final = build_demo_graph().invoke(make_state())

    assert final["traces"]

    assert final["traces"] == (
        final["agent_results"][0]["traces"]
    )


def test_finding_evidence_preserved():

    final = build_demo_graph().invoke(make_state())

    result = BedAgentResult.model_validate(
        final["agent_results"][0]
    )

    assert final["findings"][0] == (
        result.finding.model_dump(mode="json")
    )

    assert set(result.finding.evidence_refs) == set(
        result.reasoning.evidence_refs
    )


def test_json_serializable():

    final = build_demo_graph().invoke(make_state())

    encoded = json.dumps(final)

    decoded = json.loads(encoded)

    assert decoded == final


def test_independent_graph_runs():

    graph = build_demo_graph()

    first = graph.invoke(make_state("ICU"))

    second = graph.invoke(make_state("MED"))

    assert first["workflow_id"] != second["workflow_id"]

    assert len(first["agent_results"]) == 1

    assert len(second["agent_results"]) == 1

    assert (
        first["agent_results"][0]["run_id"]
        != second["agent_results"][0]["run_id"]
    )


def test_reducer_preserves_existing_records():

    graph = build_demo_graph()

    previous = graph.invoke(make_state())

    state = make_state()

    state["agent_results"] = previous["agent_results"]

    state["findings"] = previous["findings"]

    state["bed_snapshots"] = previous["bed_snapshots"]

    final = graph.invoke(state)

    assert len(final["agent_results"]) == 2

    assert len(final["findings"]) == 2

    assert len(final["bed_snapshots"]) == 2

    assert final["agent_results"][0] == (
        previous["agent_results"][0]
    )


def test_parallel_reducer_compatibility():

    graph = StateGraph(HospitalState)

    graph.add_node(
        "bed_agent",
        build_bed_agent_node(make_agent()),
    )

    def synthetic_parallel_node(state):

        return {
            "completed_agents": ["staff_agent"]
        }

    graph.add_node(
        "parallel_test",
        synthetic_parallel_node,
    )

    graph.add_edge(START, "bed_agent")

    graph.add_edge(START, "parallel_test")

    graph.add_edge("bed_agent", END)

    graph.add_edge("parallel_test", END)

    initial = make_state()

    initial["selected_agents"] = [
        "bed_agent",
        "staff_agent",
    ]

    final = graph.compile().invoke(initial)

    assert set(final["completed_agents"]) == {
        "bed_agent",
        "staff_agent",
    }

    assert len(final["agent_results"]) == 1
