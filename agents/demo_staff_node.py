"""Demonstrate Staff Agent shared-state integration."""

import argparse
import json

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from agents.core.enums import StaffShift

from agents.core.models import HospitalEvent

from agents.core.hospital_state import (
    HospitalState,
    create_initial_state,
)

from agents.staff_agent import StaffAgent

from agents.bed_agent import BedAgent

from agents.integration.staff_node import (
    build_staff_agent_node,
)

from agents.integration.bed_node import (
    build_bed_agent_node,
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

from agents.tools.staff_reasoning_provider import (
    GroqStaffReasoningProvider,
)

from agents.tools.mock_provider import (
    MockResourceProvider,
)

from agents.tools.resource_adapter import (
    ResourceAdapter,
)

from agents.tools.mock_forecast_provider import (
    MockForecastProvider,
)

from agents.tools.forecasting_adapter import (
    ForecastingAdapter,
)

from agents.tools.mock_planning_provider import (
    MockOptimizationProvider,
    MockSimulationProvider,
)

from agents.tools.optimization_adapter import (
    OptimizationAdapter,
)

from agents.tools.simulation_adapter import (
    SimulationAdapter,
)


def build_demo_staff_agent(
    scenario="feasible",
    use_groq=False,
):

    return StaffAgent(
        resources=StaffResourceAdapter(
            MockStaffProvider()
        ),

        forecasts=StaffForecastingAdapter(
            MockStaffForecastProvider()
        ),

        optimizer=StaffOptimizationAdapter(
            MockStaffOptimizationProvider(
                status=scenario
            )
        ),

        reasoning_provider=(
            GroqStaffReasoningProvider()
            if use_groq
            else None
        ),
    )


def build_demo_bed_agent():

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


def build_demo_graph(
    shift: StaffShift | str,
    scenario="feasible",
    parallel=False,
    use_groq=False,
):

    builder = StateGraph(HospitalState)

    staff_agent = build_demo_staff_agent(
        scenario=scenario,
        use_groq=use_groq,
    )

    builder.add_node(
        "staff_agent",
        build_staff_agent_node(
            agent=staff_agent,
            shift=shift,
        ),
    )

    builder.add_edge(
        START,
        "staff_agent",
    )

    builder.add_edge(
        "staff_agent",
        END,
    )

    if parallel:

        builder.add_node(
            "bed_agent",
            build_bed_agent_node(
                build_demo_bed_agent()
            ),
        )

        builder.add_edge(
            START,
            "bed_agent",
        )

        builder.add_edge(
            "bed_agent",
            END,
        )

    return builder.compile()


def build_demo_state(
    department="ICU",
    hours=6,
    parallel=False,
):

    event = HospitalEvent(
        event_type="resource_check",
        department_code=department,
        description=(
            "Synthetic shared-state resource analysis."
        ),
        forecast_hours=hours,
    )

    state = create_initial_state(event)

    state["selected_agents"] = (
        ["bed_agent", "staff_agent"]
        if parallel
        else ["staff_agent"]
    )

    return state


def print_summary(state):

    print("\n" + "=" * 65)

    print("HOSPITALAGENT - SHARED STATE DEMO")

    print("=" * 65)

    print(
        "Workflow ID:",
        state["workflow_id"],
    )

    print(
        "Department:",
        state["event"]["department_code"],
    )

    print(
        "Forecast hours:",
        state["event"]["forecast_hours"],
    )

    print(
        "Selected agents:",
        state["selected_agents"],
    )

    print(
        "Completed agents:",
        state["completed_agents"],
    )

    print(
        "Global workflow status:",
        state["status"],
    )

    print(
        "Approval status:",
        state["approval_status"],
    )

    for result in state["agent_results"]:

        print("\n" + "-" * 65)

        print(
            "Agent:",
            result["agent_name"],
        )

        print(
            "Outcome:",
            result["outcome"],
        )

        if result["agent_name"] == "staff_agent":

            print(
                "Shift:",
                result["shift"],
            )

        print(
            "Projected shortage:",
            result["reasoning"]["projected_shortage"],
        )

        print(
            "Recommendation:",
            result["reasoning"]["recommendation"],
        )

        print(
            "Reasoning source:",
            result["reasoning_source"],
        )

        print(
            "Executable:",
            result["executable"],
        )

        print(
            "Execution performed:",
            result["execution_performed"],
        )

        print(
            "Approval required for resource changes:",
            result["resource_change_requires_approval"],
        )

        print(
            "Backend revalidation required:",
            result["backend_revalidation_required"],
        )

    print("\n" + "=" * 65)

    print("AGGREGATED WORKFLOW RECORDS")

    print("=" * 65)

    for field in (
        "completed_agents",
        "agent_results",
        "bed_snapshots",
        "findings",
        "errors",
        "traces",
        "proposals",
    ):

        print(
            f"{field}:",
            len(state[field]),
        )

    if state["errors"]:

        print("\nRecorded errors:")

        for error in state["errors"]:

            print(
                error["error_code"],
                "-",
                error["message"],
            )

    print("\nNo resource changes were executed.")


def main():

    parser = argparse.ArgumentParser(
        description=(
            "HospitalAgent shared-state integration demo."
        ),
    )

    parser.add_argument(
        "--department",
        default="ICU",
    )

    parser.add_argument(
        "--shift",
        required=True,
        choices=[
            shift.value
            for shift in StaffShift
        ],
    )

    parser.add_argument(
        "--hours",
        type=int,
        choices=[6, 12, 24],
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
        "--parallel",
        action="store_true",
        help="Run Bed and Staff Agents in parallel.",
    )

    parser.add_argument(
        "--groq",
        action="store_true",
        help="Enable optional Staff Agent Groq reasoning.",
    )

    parser.add_argument(
        "--full",
        action="store_true",
        help="Print the complete shared state as JSON.",
    )

    args = parser.parse_args()

    graph = build_demo_graph(
        shift=args.shift,
        scenario=args.scenario,
        parallel=args.parallel,
        use_groq=args.groq,
    )

    initial_state = build_demo_state(
        department=args.department,
        hours=args.hours,
        parallel=args.parallel,
    )

    final_state = graph.invoke(initial_state)

    print_summary(final_state)

    if args.full:

        print("\nCOMPLETE SHARED STATE\n")

        print(
            json.dumps(
                final_state,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        )


if __name__ == "__main__":

    main()
