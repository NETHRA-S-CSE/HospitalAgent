"""Demonstrate Bed Agent integration with shared LangGraph state."""

import argparse
import json

from langgraph.graph import StateGraph, START, END

from agents.bed_agent import BedAgent

from agents.core.enums import AgentName

from agents.core.models import HospitalEvent

from agents.core.hospital_state import (
    HospitalState,
    create_initial_state,
)

from agents.integration.bed_node import (
    build_bed_agent_node,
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

from agents.tools.resource_adapter import ResourceAdapter

from agents.tools.forecasting_adapter import ForecastingAdapter

from agents.tools.optimization_adapter import OptimizationAdapter

from agents.tools.simulation_adapter import SimulationAdapter


def build_demo_graph(
    scenario: str = "feasible",
):

    agent = BedAgent(
        resources=ResourceAdapter(
            MockResourceProvider()
        ),

        forecasts=ForecastingAdapter(
            MockForecastProvider()
        ),

        optimizer=OptimizationAdapter(
            MockOptimizationProvider(scenario)
        ),

        simulator=SimulationAdapter(
            MockSimulationProvider()
        ),
    )

    graph = StateGraph(HospitalState)

    graph.add_node(
        "bed_agent",
        build_bed_agent_node(agent),
    )

    graph.add_edge(START, "bed_agent")

    graph.add_edge("bed_agent", END)

    return graph.compile()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--department",
        default="ICU",
    )

    parser.add_argument(
        "--hours",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--scenario",
        choices=[
            "feasible",
            "infeasible",
            "insufficient_data",
        ],
        default="feasible",
    )

    parser.add_argument(
        "--full",
        action="store_true",
    )

    args = parser.parse_args()

    event = HospitalEvent(
        event_type="resource_check",

        department_code=args.department,

        description="Synthetic shared-state demonstration.",

        forecast_hours=args.hours,
    )

    initial_state = create_initial_state(event)

    initial_state["selected_agents"] = [
        AgentName.BED.value
    ]

    graph = build_demo_graph(args.scenario)

    final_state = graph.invoke(initial_state)

    result = final_state["agent_results"][0]

    print("\nHOSPITALAGENT - BED NODE DEMO")

    print("-" * 45)

    print("Workflow ID:", final_state["workflow_id"])

    print("Selected agents:", final_state["selected_agents"])

    print("Completed agents:", final_state["completed_agents"])

    print("Outcome:", result["outcome"])

    print(
        "Projected shortage:",
        result["reasoning"]["projected_shortage"],
    )

    print(
        "Recommendation:",
        result["reasoning"]["recommendation"],
    )

    print("Agent results:", len(final_state["agent_results"]))

    print("Snapshots:", len(final_state["bed_snapshots"]))

    print("Findings:", len(final_state["findings"]))

    print("Proposals:", len(final_state["proposals"]))

    print("Errors:", len(final_state["errors"]))

    print("Traces:", len(final_state["traces"]))

    print("Approval status:", final_state["approval_status"])

    print("Workflow status:", final_state["status"])

    print("Executable:", result["executable"])

    print("Execution performed:", result["execution_performed"])

    if args.full:

        print("\nCOMPLETE SHARED STATE")

        print(
            json.dumps(
                final_state,
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":

    main()
